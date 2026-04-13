# Project Structure

## Top Level

```
multitask-perception/
├── train.py                # Training entry point (distributed support)
├── test.py                 # Evaluation entry point (FLOPs/speed benchmarks)
├── infer.py                # Single image/directory inference
├── configs/                # 32 experiment YAML configs
├── src/multitask_perception/  # Main package
├── pyproject.toml          # Poetry project config
├── Dockerfile              # Container support
└── CLAUDE.md               # AI assistant context
```

## Package Layout

```
src/multitask_perception/
├── config/
│   ├── __init__.py         # Exports get_cfg_defaults, sub_cfg_dict
│   ├── defaults.py         # All default config values (YACS CfgNode)
│   └── head_configs.py     # Per-head sub-configs (NanoDet PAN/strides, CenterNet empty)
│
├── modeling/
│   ├── __init__.py
│   ├── build.py            # build_model(cfg) entry point
│   ├── model.py            # MultitaskPerceptionModel — the core model class
│   ├── registry.py         # Registry pattern for component lookup
│   ├── backbones/
│   │   ├── __init__.py     # build_backbone(cfg)
│   │   ├── hardnet.py      # HarDNet-68/85
│   │   ├── vovnet.py       # VoVNet-27/39
│   │   └── mobilenetv3.py  # MobileNetV3 Small/Large
│   ├── heads/
│   │   ├── __init__.py     # build_head(cfg, task)
│   │   ├── detection/
│   │   │   ├── __init__.py # build_detection_head(cfg)
│   │   │   ├── centernet/  # CenterNet: head, predictor, loss, decode, inference
│   │   │   └── nanodet/    # NanoDet: head, predictor, loss, postprocess, PAN, utils
│   │   ├── segmentation/
│   │   │   ├── __init__.py # build_segmentation_head(cfg)
│   │   │   ├── deeplabv3.py    # Placeholder stub
│   │   │   ├── espnetv2.py     # Placeholder stub
│   │   │   └── segformer.py    # Placeholder stub
│   │   └── depth/
│   │       └── __init__.py # build_depth_head(cfg) — not implemented
│   ├── losses/
│   │   ├── focal_loss.py
│   │   └── segmentation_loss.py
│   └── layers/
│       ├── espnetv2_utils.py
│       ├── separable_conv.py
│       └── efficient_pyr_pool.py
│
├── engine/
│   ├── trainer.py          # do_train() — training loop
│   └── inference.py        # do_evaluation(), inference() — eval/inference loop
│
├── data/
│   ├── build.py            # make_data_loader(cfg) — DataLoader factory
│   ├── datasets/           # Dataset classes, class names, evaluation
│   ├── transforms/
│   │   ├── __init__.py     # build_transforms(), build_target_transform()
│   │   ├── target_transform.py  # CenterNetHeadTransform, NanoDetTargetTransform
│   │   └── transforms.py       # Image augmentations (flip, crop, distort, affine, etc.)
│   └── samplers/           # DistributedSampler, IterationBasedBatchSampler
│
├── solver/
│   ├── __init__.py         # make_optimizer(cfg, model)
│   ├── registry.py         # SOLVERS, SCHEDULERS registries
│   ├── sgd_optimizer.py    # SGD with momentum
│   ├── adam_optimizer.py   # Adam optimizer
│   ├── lr_scheduler.py     # make_lr_scheduler(cfg, optimizer)
│   ├── multi_step_scheduler.py  # WarmupMultiStepLR
│   ├── cosine_scheduler.py      # CosineLR, WarmupCosineLR
│   └── polynomial_scheduler.py  # PolynomialLR
│
├── structures/
│   └── container.py        # Container — dict-like output wrapper for detections
│
└── utils/
    ├── checkpoint.py       # CheckPointer — save/load model checkpoints
    ├── dist_util.py        # Distributed training utilities
    ├── metric_logger.py    # Training metrics logging
    ├── energy_meter.py     # Energy consumption measurement
    ├── flops_counter.py    # Model complexity (FLOPs/params)
    ├── confusion_matrix.py # Segmentation evaluation
    ├── registry.py         # Generic Registry class
    └── nms.py              # Non-maximum suppression
```

## Config Files

```
configs/
├── detection/
│   ├── centernet/
│   │   ├── espnetv2_cnet512_voc0712.yaml
│   │   ├── hardnet68_cnet512_voc0712.yaml
│   │   ├── mobilenetv2_cnet512_voc0712.yaml
│   │   ├── resnet18_cnet512_voc0712.yaml
│   │   └── vovnet39_cnet512_voc0712.yaml
│   └── nanodet/
│       ├── hardnet68_nanodet512_lpdet.yaml
│       ├── hardnet68_nanodet768_dd.yaml
│       ├── mobilenet-nanodet512-ocr.yaml
│       ├── vovnet39_nanodet{384,512,768,1024}*.yaml  (7 files)
│       └── vovnet57_nanodet1024_dd.yaml
├── multitask/
│   ├── deeplabv3/     (4 files — NanoDet + DeepLabV3)
│   └── espnetv2/      (1 file — NanoDet + ESPNetV2)
└── segmentation/
    ├── deeplabv3/     (6 files)
    └── espnetv2/      (6 files)
```
