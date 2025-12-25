#!/usr/bin/env python3
"""
viz_ann_save.py

Visualize a MMSeg-style sample:
- raw image
- colorized label map (0..5)
- overlay (label on image)

Saves to:
  {data_root}/vis/{split}/{uid}_overlay.png
(and optionally {uid}_label.png)

Usage:
  python viz_ann_save.py --data-root ./mmseg_retina_6cls --split val
  python viz_ann_save.py --data-root ./mmseg_retina_6cls --split val --uid cohort_1_A_000001
  python viz_ann_save.py --data-root ./mmseg_retina_6cls --split val --num 20 --seed 0
"""

import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt


CLASSES = ('background', 'other-retina', 'AVA', 'PNV', 'ONH', 'Edge')
PALETTE = np.array([
    [0,   0,   0],     # 0 background
    [128, 128, 128],   # 1 other-retina
    [255, 0,   0],     # 2 AVA
    [0,   255, 0],     # 3 PNV
    [0,   0,   255],   # 4 ONH
    [255, 255, 0],     # 5 Edge
], dtype=np.uint8)


def colorize_label(label: np.ndarray) -> np.ndarray:
    """Map {0..5} -> RGB using PALETTE. Unknown -> magenta."""
    out = np.zeros((label.shape[0], label.shape[1], 3), dtype=np.uint8)
    out[:] = (255, 0, 255)  # magenta for unexpected values
    for k in range(len(PALETTE)):
        out[label == k] = PALETTE[k]
    return out


def read_image_rgb(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"), dtype=np.uint8)


def read_label(path: Path) -> np.ndarray:
    lab = Image.open(path)
    arr = np.array(lab)
    if arr.ndim != 2:
        raise ValueError(f"Label is not single-channel. Got shape {arr.shape} for {path}")
    return arr.astype(np.uint8)


def overlay(img_rgb: np.ndarray, label_rgb: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    img = img_rgb.astype(np.float32)
    lab = label_rgb.astype(np.float32)
    out = img * (1.0 - alpha) + lab * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def pick_uids(uids, uid=None, num=1, seed=0):
    if uid is not None:
        return [uid]
    random.seed(seed)
    if num >= len(uids):
        return list(uids)
    return random.sample(uids, num)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="./mmseg_retina_6cls", help="Your OUT_ROOT")
    ap.add_argument("--split", type=str, default="train", choices=["train", "val", "test"])
    ap.add_argument("--uid", type=str, default=None, help="Specific uid (filename stem) to visualize")
    ap.add_argument("--num", type=int, default=1, help="How many random samples to save if --uid not provided")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=0.45, help="Overlay alpha")
    ap.add_argument("--save-label", action="store_true", help="Also save colorized label PNG")
    ap.add_argument("--dpi", type=int, default=150)
    args = ap.parse_args()

    root = Path(args.data_root)
    img_dir = root / args.split / "images"
    ann_dir = root / args.split / "ann"
    split_file = root / "splits" / f"{args.split}.txt"

    if not split_file.exists():
        raise FileNotFoundError(f"Missing split file: {split_file}")

    uids = [line.strip() for line in split_file.read_text().splitlines() if line.strip()]
    if not uids:
        raise RuntimeError(f"No uids found in {split_file}")

    # Output folder
    out_dir = root / "vis" / args.split
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = pick_uids(uids, uid=args.uid, num=args.num, seed=args.seed)

    for uid in targets:
        img_path = img_dir / f"{uid}.jpg"
        ann_path = ann_dir / f"{uid}.png"

        if not img_path.exists():
            raise FileNotFoundError(f"Missing image: {img_path}")
        if not ann_path.exists():
            raise FileNotFoundError(f"Missing annotation: {ann_path}")

        img_rgb = read_image_rgb(img_path)
        label = read_label(ann_path)

        if img_rgb.shape[:2] != label.shape:
            raise ValueError(
                f"Shape mismatch: image={img_rgb.shape[:2]} label={label.shape} for uid={uid}"
            )

        label_rgb = colorize_label(label)
        over = overlay(img_rgb, label_rgb, alpha=args.alpha)

        # Save overlay figure (side-by-side: Image / Label / Overlay)
        fig = plt.figure(figsize=(16, 5))
        ax1 = fig.add_subplot(1, 3, 1)
        ax1.set_title("Image")
        ax1.imshow(img_rgb)
        ax1.axis("off")

        ax2 = fig.add_subplot(1, 3, 2)
        ax2.set_title("Label (colorized)")
        ax2.imshow(label_rgb)
        ax2.axis("off")

        ax3 = fig.add_subplot(1, 3, 3)
        ax3.set_title("Overlay")
        ax3.imshow(over)
        ax3.axis("off")

        fig.tight_layout()
        out_path = out_dir / f"{uid}_overlay.png"
        fig.savefig(out_path, dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)

        print(f"[OK] Saved: {out_path}")

        if args.save_label:
            label_path = out_dir / f"{uid}_label.png"
            Image.fromarray(label_rgb).save(label_path)
            print(f"[OK] Saved: {label_path}")

    print(f"\nDone. Output folder: {out_dir}")


if __name__ == "__main__":
    main()

