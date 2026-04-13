# Architecture

## Overview

`MultitaskPerceptionModel` is the core model class (`src/multitask_perception/modeling/model.py`). It composes a shared backbone with task-specific heads selected at runtime via config.

```
MultitaskPerceptionModel
├── backbone: build_backbone(cfg)          # shared feature extractor
├── neck: None (optional, disabled)        # FPN/PAN (future)
├── heads: nn.ModuleDict
│   ├── "detection": build_head(cfg, "detection")
│   ├── "segmentation": build_head(cfg, "segmentation")
│   └── "depth": build_head(cfg, "depth")
└── forward(images, targets) → (outputs, losses, temporal_state)
```

## Backbones

All backbones are interchangeable via `cfg.MODEL.BACKBONE.NAME`. They output multi-scale feature maps as a tuple of tensors.

| Backbone | Params | Output Channels (typical) | Notes |
|----------|--------|--------------------------|-------|
| HarDNet-68 | ~17M | (320, 640, 1024) | Good speed/accuracy tradeoff |
| HarDNet-85 | ~36M | (320, 720, 1280) | Higher accuracy |
| VoVNet-27-slim | ~3.1M | (256, 512, 768) | Lightweight |
| VoVNet-39 | ~11M | (512, 768, 1024) | Best general-purpose |
| MobileNetV3-Small | ~2.5M | varies | Ultra-lightweight |
| MobileNetV3-Large | ~5.4M | varies | Mobile-optimized |

> **Note:** Pretrained weights are NOT yet implemented. All backbones initialize with random weights.

## Detection Heads

Selected via `cfg.MODEL.HEADS.DETECTION.NAME`.

### NanoDet
Anchor-free, GFL-based detector with PAN neck. Lightweight and fast.

- **Key config:** `STRIDES`, `REG_MAX`, `FEAT_CHANNELS`, `SHARE_CLS_REG`
- **Sub-modules:** `NanoDetPredictor` → `NanoDetLoss` → `NanoDetPostProcess` + `PAN`
- **PAN config:** `MODEL.HEADS.DETECTION.PAN.OUT_CHANNELS`
- **Loss config:** `MODEL.HEADS.DETECTION.LOSS.OCTAVE_BASE_SCALE`, `SCALES_PER_OCTAVE`
- **Output:** `Container(boxes, labels, scores)`

### CenterNet
Keypoint-based detector. Predicts heatmaps, width/height, and offset.

- **Key config:** `BACKBONE_FEATURE`, `NUM_DECONV_LAYERS`, `DECONV_LAYER_CONFIG`, `HEAD_CONFIG`, `LOSS_WEIGHTS`
- **Sub-modules:** `CenterNetHeadPredictor` → `CtdetLoss` → `centernet_post_process`
- **Head config dict:** `{"hm": num_classes, "wh": 2, "reg": 2}`
- **Output:** Post-processed detections

### Head-Specific Config

Detection heads use `new_allowed=True` on `MODEL.HEADS.DETECTION`, so head-specific keys (CenterNet deconv params, NanoDet strides) are added dynamically via `head_configs.py` sub-configs and YAML files.

## Segmentation Heads

Selected via `cfg.MODEL.HEADS.SEGMENTATION.NAME`. All are currently **placeholder stubs**.

| Head | Params | Notes |
|------|--------|-------|
| SegFormer-B0 | ~3.7M | Modern transformer-based |
| DeepLabV3 | ~40M+ | Classic, high accuracy |
| ESPNetV2 | ~0.8M | Ultra-efficient |

## Depth Head

Not yet implemented. Planned as `SimpleDecoder` under `MODEL.HEADS.DEPTH`.

## Data Flow

### Training
```python
images, targets = batch
outputs, losses, _ = model(images, targets)
# outputs = {"detection": det_out, "segmentation": seg_out}
# losses = {"loss": ..., "hm_loss": ..., "seg_loss": ...}
total_loss = sum(losses.values())
total_loss.backward()
```

### Inference
```python
model.eval()
with torch.no_grad():
    outputs, _, _ = model(images)
    detections = outputs["detection"]  # Container or list
    seg_mask = outputs["segmentation"]  # tensor
```

## Registry Pattern

Backbones, heads, optimizers, and schedulers are registered via a `Registry` class:

```python
@registry.HEADS.register("CenterNetHead")
class CenterNetHead(nn.Module): ...

@registry.HEADS.register("NanoDetHead")
class NanoDetHead(nn.Module): ...
```

The config-driven builder (`build_head`, `build_backbone`) uses the registry to instantiate components by name.

## Container Class

Detection outputs are wrapped in `Container` (`structures/container.py`), a dict-like class that supports `.to(device)` and field access:

```python
container = Container(boxes=det_bboxes, labels=det_labels, scores=det_scores)
container.img_width = 640
container.img_height = 480
```

> **Note:** Container is NOT ONNX-compatible due to dict-based structure.
