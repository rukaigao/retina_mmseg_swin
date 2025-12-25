import io
import os
import uuid
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

import torch
import torch.nn.functional as F

from mmengine.config import Config
from mmseg.apis import init_model
from mmseg.registry import MODELS

# -----------------------
# Paths / settings
# -----------------------
REPO_ROOT = Path(__file__).resolve().parents[2]  # mmsegmentation/
RUNS_DIR = Path(__file__).resolve().parent / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)

CONFIG_PATH = os.environ.get(
    "MMSEG_CONFIG",
    str(REPO_ROOT / "configs" / "retina" / "retina_swin_tiny_upernet_1024.py"),
)
CKPT_PATH = os.environ.get(
    "MMSEG_CKPT",
    str(REPO_ROOT / "work_dirs" / "retina_swin_tiny_upernet_1024" / "best.pth"),
)
DEVICE = os.environ.get("DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")

RESIZE_HW = (5120, 5120)  # (H,W) as you required

# Your class ids (from dataset script)
CLS = {"background": 0, "other_retina": 1, "AVA": 2, "PNV": 3, "ONH": 4, "edges": 5}
TARGETS = ["AVA", "PNV", "ONH", "edges", "retina"]

app = FastAPI(title="Retina Segmentation Web API")

# allow frontend dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten later
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None
cfg = None

# -----------------------
# Utilities
# -----------------------
def pil_rgb_from_bytes(b: bytes) -> Image.Image:
    return Image.open(io.BytesIO(b)).convert("RGB")

def pil_L_from_bytes(b: bytes) -> Image.Image:
    return Image.open(io.BytesIO(b)).convert("L")

def resize_pil(img: Image.Image, size_hw, resample) -> Image.Image:
    H, W = size_hw
    return img.resize((W, H), resample=resample)

def binarize_gt(mask_L: Image.Image) -> np.ndarray:
    arr = np.array(mask_L, dtype=np.uint16)
    return (arr == 255).astype(np.uint8)

def resize_mask_nearest(mask01: np.ndarray, out_hw) -> np.ndarray:
    H, W = out_hw
    return cv2.resize(mask01.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)

def dice(pred01: np.ndarray, gt01: np.ndarray, eps=1e-6) -> float:
    pred01 = pred01.astype(np.uint8)
    gt01 = gt01.astype(np.uint8)
    inter = (pred01 & gt01).sum()
    denom = pred01.sum() + gt01.sum()
    return float((2 * inter + eps) / (denom + eps))

def overlay_masks(raw_rgb: np.ndarray, masks: Dict[str, np.ndarray]) -> np.ndarray:
    """
    raw_rgb: HxWx3 uint8
    masks: each HxW {0,1} at original size
    """
    out = raw_rgb.copy()
    out_bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

    colors = {
        "AVA": (0, 0, 255),        # red
        "PNV": (0, 255, 0),        # green
        "ONH": (255, 0, 0),        # blue
        "edges": (0, 255, 255),    # yellow
        "retina": (128, 128, 128), # gray
    }

    alpha = 0.45
    for name, m in masks.items():
        if m is None:
            continue
        m = (m > 0).astype(np.uint8)
        if m.sum() == 0:
            continue
        color = np.array(colors.get(name, (255, 255, 255)), dtype=np.uint8)
        layer = out_bgr.copy()
        layer[m == 1] = (layer[m == 1] * (1 - alpha) + color * alpha).astype(np.uint8)
        out_bgr = layer

    return cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)

def group_uploads_by_folder(files: List[UploadFile]) -> Dict[str, Dict[str, bytes]]:
    """
    Expect UploadFile.filename like: CaseA/raw.png, CaseA/AVA.png ...
    """
    cases: Dict[str, Dict[str, bytes]] = {}
    for f in files:
        rel = f.filename.replace("\\", "/")
        parts = rel.split("/")
        if len(parts) >= 2:
            case_name = parts[0]
            inner_name = "/".join(parts[1:])
        else:
            case_name = "case"
            inner_name = parts[0]
        cases.setdefault(case_name, {})[inner_name] = f.file.read()
    return cases

def find_by_stem(files_map: Dict[str, bytes], stem: str) -> Optional[str]:
    for k in files_map.keys():
        if Path(k).stem == stem:
            return k
    return None

# -----------------------
# Model startup
# -----------------------
@app.on_event("startup")
def startup():
    global model, cfg
    cfg = Config.fromfile(CONFIG_PATH)
    model = init_model(cfg, CKPT_PATH, device=DEVICE)
    model.eval()

@torch.no_grad()
def infer_probs_5120(raw_5120_rgb: np.ndarray) -> np.ndarray:
    """
    Returns softmax probs (C,H,W) float16 on CPU.
    Uses model.data_preprocessor so normalization matches training.
    """
    x = torch.from_numpy(raw_5120_rgb).to(DEVICE).permute(2, 0, 1).unsqueeze(0).float()
    data = {"inputs": x, "data_samples": None}
    data = model.data_preprocessor(data, training=False)
    logits = model.encode_decode(data["inputs"], data["data_samples"])  # (1,C,H,W)
    probs = F.softmax(logits, dim=1)[0].detach().float().cpu().numpy()  # (C,H,W)
    return probs.astype(np.float16)

def masks_from_probs(
    probs: np.ndarray, thresh: float, orig_hw: tuple[int, int]
) -> Dict[str, np.ndarray]:
    H0, W0 = orig_hw

    m_ava_5120 = (probs[CLS["AVA"]] >= thresh).astype(np.uint8)
    m_pnv_5120 = (probs[CLS["PNV"]] >= thresh).astype(np.uint8)
    m_onh_5120 = (probs[CLS["ONH"]] >= thresh).astype(np.uint8)
    m_edges_5120 = (probs[CLS["edges"]] >= thresh).astype(np.uint8)

    retina_prob = probs[1:].sum(axis=0)
    m_retina_5120 = (retina_prob >= thresh).astype(np.uint8)

    out = {
        "AVA": resize_mask_nearest(m_ava_5120, (H0, W0)),
        "PNV": resize_mask_nearest(m_pnv_5120, (H0, W0)),
        "ONH": resize_mask_nearest(m_onh_5120, (H0, W0)),
        "edges": resize_mask_nearest(m_edges_5120, (H0, W0)),
        "retina": resize_mask_nearest(m_retina_5120, (H0, W0)),
    }
    return out

def save_mask_png(mask01: np.ndarray, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), (mask01.astype(np.uint8) * 255))

def write_zip(out_dir: Path, names: List[str]) -> Path:
    zip_path = out_dir / "pred_masks.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for n in names:
            z.write(out_dir / f"{n}.png", arcname=f"{n}.png")
        z.write(out_dir / "overlay.png", arcname="overlay.png")
    return zip_path

# -----------------------
# Routes
# -----------------------
@app.post("/upload")
async def upload(
    files: List[UploadFile] = File(...),
    threshold: float = Form(0.5),
):
    threshold = float(np.clip(threshold, 0.1, 1.0))
    cases = group_uploads_by_folder(files)

    results = []
    for case_name, files_map in cases.items():
        raw_key = find_by_stem(files_map, "raw")
        if raw_key is None:
            return JSONResponse(
                status_code=400,
                content={"error": f"Case '{case_name}' missing raw.* (stem must be 'raw')."},
            )

        case_id = uuid.uuid4().hex[:12]
        case_dir = RUNS_DIR / case_id
        case_dir.mkdir(parents=True, exist_ok=True)

        raw_img = pil_rgb_from_bytes(files_map[raw_key])
        W0, H0 = raw_img.size
        raw_np = np.array(raw_img, dtype=np.uint8)

        # resize to 5120x5120 for model
        raw_5120 = resize_pil(raw_img, RESIZE_HW, Image.BICUBIC)
        raw_5120_np = np.array(raw_5120, dtype=np.uint8)

        Image.fromarray(raw_np).save(case_dir / "raw_orig.png")
        Image.fromarray(raw_5120_np).save(case_dir / "raw_5120.png")

        # store GT masks (optional) in canonical names gt_{name}.png
        gt_available = {}
        for stem in ["AVA", "PNV", "ONH", "edges", "retina"]:
            k = find_by_stem(files_map, stem)
            if k is None:
                continue
            gt_mask = binarize_gt(pil_L_from_bytes(files_map[k]))
            if gt_mask.shape != (H0, W0):
                gt_mask = resize_mask_nearest(gt_mask, (H0, W0))
            gt_available[stem] = True
            save_mask_png(gt_mask, case_dir / f"gt_{stem}.png")

        # inference + cache probs
        probs = infer_probs_5120(raw_5120_np)
        np.save(case_dir / "probs_fp16.npy", probs)

        # build outputs for threshold
        out_dir = case_dir / f"pred_t{threshold:.2f}"
        out_dir.mkdir(exist_ok=True)

        pred = masks_from_probs(probs, threshold, (H0, W0))
        for name, m in pred.items():
            save_mask_png(m, out_dir / f"{name}.png")

        overlay = overlay_masks(raw_np, pred)
        Image.fromarray(overlay).save(out_dir / "overlay.png")

        dice_scores = {}
        for name in pred.keys():
            gt_path = case_dir / f"gt_{name}.png"
            if gt_path.exists():
                gt = binarize_gt(Image.open(gt_path))
                dice_scores[name] = dice(pred[name], gt)

        zip_path = write_zip(out_dir, list(pred.keys()))

        results.append(
            {
                "case_name": case_name,
                "case_id": case_id,
                "orig_hw": [H0, W0],
                "threshold": threshold,
                "dice": dice_scores,
                "overlay_url": f"/case/{case_id}/t/{threshold:.2f}/overlay",
                "zip_url": f"/case/{case_id}/t/{threshold:.2f}/zip",
                "mask_urls": {k: f"/case/{case_id}/t/{threshold:.2f}/mask/{k}" for k in pred.keys()},
                "gt_available": gt_available,
            }
        )

    return {"results": results}

@app.post("/threshold")
async def update_threshold(case_id: str = Form(...), threshold: float = Form(...)):
    threshold = float(np.clip(threshold, 0.1, 1.0))
    case_dir = RUNS_DIR / case_id
    if not case_dir.exists():
        return JSONResponse(status_code=404, content={"error": "case_id not found"})

    probs = np.load(case_dir / "probs_fp16.npy")  # (C,5120,5120)
    raw_orig = np.array(Image.open(case_dir / "raw_orig.png").convert("RGB"))
    H0, W0 = raw_orig.shape[0], raw_orig.shape[1]

    out_dir = case_dir / f"pred_t{threshold:.2f}"
    out_dir.mkdir(exist_ok=True)

    pred = masks_from_probs(probs, threshold, (H0, W0))
    for name, m in pred.items():
        save_mask_png(m, out_dir / f"{name}.png")

    overlay = overlay_masks(raw_orig, pred)
    Image.fromarray(overlay).save(out_dir / "overlay.png")

    dice_scores = {}
    for name in pred.keys():
        gt_path = case_dir / f"gt_{name}.png"
        if gt_path.exists():
            gt = binarize_gt(Image.open(gt_path))
            if gt.shape != (H0, W0):
                gt = resize_mask_nearest(gt, (H0, W0))
            dice_scores[name] = dice(pred[name], gt)

    zip_path = write_zip(out_dir, list(pred.keys()))

    return {
        "case_id": case_id,
        "threshold": threshold,
        "dice": dice_scores,
        "overlay_url": f"/case/{case_id}/t/{threshold:.2f}/overlay",
        "zip_url": f"/case/{case_id}/t/{threshold:.2f}/zip",
        "mask_urls": {k: f"/case/{case_id}/t/{threshold:.2f}/mask/{k}" for k in pred.keys()},
    }

@app.get("/case/{case_id}/t/{t}/overlay")
def get_overlay(case_id: str, t: str):
    path = RUNS_DIR / case_id / f"pred_t{t}" / "overlay.png"
    return FileResponse(path)

@app.get("/case/{case_id}/t/{t}/zip")
def get_zip(case_id: str, t: str):
    path = RUNS_DIR / case_id / f"pred_t{t}" / "pred_masks.zip"
    return FileResponse(path, filename=f"{case_id}_pred_masks_t{t}.zip")

@app.get("/case/{case_id}/t/{t}/mask/{name}")
def get_mask(case_id: str, t: str, name: str):
    path = RUNS_DIR / case_id / f"pred_t{t}" / f"{name}.png"
    return FileResponse(path)
