# configs/retina/retina_swin_tiny_upernet_1024.py

_base_ = [
    '../swin/swin-tiny-patch4-window7-in1k-pre_upernet_8xb2-160k_ade20k-512x512.py'
]

# -----------------------
# Basics / labels
# -----------------------
num_classes = 6
classes = ('background', 'other-retina', 'AVA', 'PNV', 'ONH', 'Edge')
class_weight = [0.01, 0.06, 1.0, 8.0, 20.0, 2.0]
palette = [
    [0, 0, 0],        # background
    [128, 128, 128],  # other-retina
    [255, 0, 0],      # AVA
    [0, 255, 0],      # PNV
    [0, 0, 255],      # ONH
    [255, 255, 0],    # Edge
]

# -----------------------
# Dataset
# -----------------------
dataset_type = 'BaseSegDataset'
data_root = './mmseg_retina_6cls'   # set to your OUT_ROOT on RunPod

img_suffix = '.jpg'
seg_map_suffix = '.png'

# -----------------------
# Patch size / preprocessing
# -----------------------
crop_size = (1024, 1024)
data_preprocessor = dict(size=crop_size)

# -----------------------
# Norm: use BN (better for single-GPU debug)
# -----------------------
norm_cfg = dict(type='BN', requires_grad=True)

# -----------------------
# Model overrides (PATCH base model, don't replace it)
# -----------------------
# Swin backbone MUST use LN (LayerNorm), heads usually BN
backbone_norm_cfg = dict(type='LN', requires_grad=True)
head_norm_cfg = dict(type='BN', requires_grad=True)

model = dict(
    data_preprocessor=data_preprocessor,
    backbone=dict(norm_cfg=backbone_norm_cfg),

    decode_head=dict(
        num_classes=num_classes,
        norm_cfg=head_norm_cfg,
        loss_decode=[
            dict(
                type='CrossEntropyLoss',
                use_sigmoid=False,
                loss_weight=1.0,
                class_weight=class_weight,   # <-- add
            ),
            dict(
                type='TverskyLoss',
                loss_weight=0.75,             # tune later (often 0.5~1.0)
                alpha=0.7,
                beta=0.3,
                class_weight=class_weight,   # <-- add (supported in mmseg’s TverskyLoss)
                ignore_index=255,
            ),
        ],
    ),

    auxiliary_head=dict(
        num_classes=num_classes,
        norm_cfg=head_norm_cfg,
        loss_decode=dict(
            type='CrossEntropyLoss',
            use_sigmoid=False,
            loss_weight=0.4,
            class_weight=class_weight,      # <-- add
        ),
    ),

    test_cfg=dict(mode='slide', crop_size=crop_size, stride=(768, 768)),
)

# -----------------------
# Pipelines
# -----------------------
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    # NOTE: for dense anatomy, avoid RandomResize at first
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.9),
    dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='RandomFlip', prob=0.5, direction='vertical'),
    # dict(type='PhotoMetricDistortion'),
    dict(type='PackSegInputs'),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='PackSegInputs'),
]

# -----------------------
# Dataloaders
# -----------------------
train_dataloader = dict(
    batch_size=4,              # per GPU
    num_workers=4,
    persistent_workers=True,
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(img_path='train/images', seg_map_path='train/ann'),
        ann_file='splits/train.txt',
        img_suffix=img_suffix,
        seg_map_suffix=seg_map_suffix,
        reduce_zero_label=False,
        metainfo=dict(classes=classes, palette=palette),
        pipeline=train_pipeline,
    ),
)

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(img_path='val/images', seg_map_path='val/ann'),
        ann_file='splits/val.txt',
        img_suffix=img_suffix,
        seg_map_suffix=seg_map_suffix,
        reduce_zero_label=False,
        metainfo=dict(classes=classes, palette=palette),
        pipeline=test_pipeline,
    ),
)

test_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(img_path='test/images', seg_map_path='test/ann'),
        ann_file='splits/test.txt',
        img_suffix=img_suffix,
        seg_map_suffix=seg_map_suffix,
        reduce_zero_label=False,
        metainfo=dict(classes=classes, palette=palette),
        pipeline=test_pipeline,
    ),
)

# -----------------------
# Evaluators
# -----------------------
val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU', 'mDice', 'mFscore'], classwise=True)
test_evaluator = val_evaluator

# -----------------------
# LR scaling (base assumes 8 GPUs * 2 imgs = 16 total)
# Here: 1 GPU * 2 imgs = 2 total => 2/16 = 0.125
# -----------------------
optim_wrapper = dict(
    optimizer=dict(lr=0.00006 * 0.25)  # 1.5e-05
)

# -----------------------
# Hooks / logging
# -----------------------
default_hooks = dict(
    logger=dict(type='LoggerHook', interval=50, log_metric_by_epoch=False),
    checkpoint=dict(type='CheckpointHook', interval=1000, max_keep_ckpts=2, save_best='mDice'),
)

# (Optional) to validate more frequently early on:
train_cfg = dict(type='IterBasedTrainLoop', max_iters=50000, val_interval=1000)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

max_iters = 50000
warmup_iters = 1000  # or int(0.02 * max_iters)

param_scheduler = [
    dict(type='LinearLR', start_factor=1e-6, by_epoch=False, begin=0, end=warmup_iters),
    dict(type='PolyLR', eta_min=0.0, power=1.0, begin=warmup_iters, end=max_iters, by_epoch=False),
]
train_cfg = dict(type='IterBasedTrainLoop', max_iters=max_iters, val_interval=1000)

