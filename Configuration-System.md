# Configuration System

The project uses [YACS](https://github.com/rbgirshick/yacs) (Yet Another Configuration System) for all configuration management.

## How It Works

1. **Defaults** defined in `src/multitask_perception/config/defaults.py`
2. **Head sub-configs** defined in `src/multitask_perception/config/head_configs.py` (NanoDet PAN, strides, etc.)
3. **Experiment YAML** overrides defaults (32 configs under `configs/`)
4. **CLI overrides** via `--opts KEY VALUE` at runtime
5. **Config frozen** before training/inference — no further mutations

```python
cfg = get_cfg_defaults()                    # Step 1: load defaults
cfg.merge_from_other_cfg(sub_cfg_dict[det]) # Step 2: merge head sub-config
cfg.merge_from_file("configs/xxx.yaml")     # Step 3: merge experiment YAML
cfg.merge_from_list(args.opts)              # Step 4: CLI overrides
cfg.freeze()                                # Step 5: freeze
```

## Config Schema Reference

### Task
```yaml
TASK:
  ENABLED: ["detection", "segmentation"]  # List of enabled tasks
```

### Model
```yaml
MODEL:
  DEVICE: "cuda"
  META_ARCHITECTURE: "MultitaskPerceptionModel"
  BACKBONE:
    NAME: "vovnet39"           # hardnet68, hardnet85, vovnet27_slim, vovnet39, mobilenet_v3_small/large
    PRETRAINED: False
    FREEZE: False
    OUT_CHANNELS: [512, 768, 1024]  # Per-backbone feature channel sizes
  HEADS:
    DETECTION:
      NAME: "NanoDet"          # NanoDet or CenterNet
      NUM_CLASSES: 80
      USE_DCN: False
      # NanoDet-specific (added via head_configs.py):
      STRIDES: [8, 16, 32]
      REG_MAX: 7
      FEAT_CHANNELS: 96
      PAN:
        OUT_CHANNELS: 96
      LOSS:
        OCTAVE_BASE_SCALE: 5
        SCALES_PER_OCTAVE: 1
    SEGMENTATION:
      NAME: "DeepLabV3"        # SegFormer, DeepLabV3, ESPNetV2
      NUM_CLASSES: 19
    DEPTH:
      NAME: "SimpleDecoder"
      OUTPUT_CHANNELS: 1
  LOSS_WEIGHTS:
    DETECTION: 1.0
    SEGMENTATION: 2.0
    DEPTH: 1.5
```

### Input
```yaml
INPUT:
  IMAGE_SIZE: 512
  PIXEL_MEAN: [0.485, 0.456, 0.406]
  PIXEL_STD: [0.229, 0.224, 0.225]
  FORMAT: "RGB"
```

### DataLoader
```yaml
DATALOADER:                    # Note: no underscore
  BATCH_SIZE: 8
  NUM_WORKERS: 8
  SHUFFLE: True
  PIN_MEMORY: True
  DROP_LAST: True
  INCLUDE_BACKGROUND: False    # Segmentation background class
  MULTISCALE: False
  LOCAL_MASKS: False
```

### Solver
```yaml
SOLVER:
  OPTIMIZER: "SGD_optimizer"   # SGD_optimizer, Adam_optimizer, AdamW
  BASE_LR: 1e-3               # Note: BASE_LR, not LR
  WEIGHT_DECAY: 1e-4
  MOMENTUM: 0.9
  LR_SCHEDULER: "CosineAnnealing"  # CosineAnnealing, MultiStep, Polynomial
  WARMUP_ITERS: 1000
  WARMUP_FACTOR: 0.001
  MAX_ITER: 100000
  MIN_LR: 0.0
  LR_STEPS: [60000, 80000]    # For MultiStep scheduler
  GAMMA: 0.1
  CLIP_GRAD:
    ENABLED: False
    MAX_NORM: 1.0
```

### Training
```yaml
TRAINING:
  CHECKPOINT_PERIOD: 5000
  EVAL_PERIOD: 5000
  LOG_PERIOD: 50
  MIXED_PRECISION: True
  RESUME: ""
```

### Output
```yaml
OUTPUT_DIR: "./outputs"
LOGGER:
  NAME: "multitask_perception"
  DEBUG_MODE: False
SEED: 42
EXPORT: ""                     # "" or "onnx"
```

## Head Sub-Configs

`head_configs.py` provides defaults for detection-head-specific keys that don't belong in the global defaults. The entry points (`train.py`, `test.py`, `infer.py`) read the detection head name from the YAML and merge the corresponding sub-config before merging the YAML itself.

```python
sub_cfg_dict = {
    "CenterNet": centernet_cfg,  # Empty — all keys from YAML
    "NanoDet": nanodet_cfg,      # PAN, strides, loss defaults
}
```

## `new_allowed=True` Nodes

These config nodes accept arbitrary keys from YAMLs/sub-configs without pre-definition in defaults:

- `MODEL.BACKBONE` — backbone-specific keys (SCALE, WEIGHTS_PATH, etc.)
- `MODEL.HEADS.DETECTION` — head-specific keys (deconv params, strides, etc.)
- `MODEL.HEADS.SEGMENTATION` — seg head-specific keys (ASPP_INDEX, OUTPUT_STRIDE, etc.)

## Available YAML Configs

```
configs/
├── detection/
│   ├── centernet/     # 5 configs (HarDNet68, VoVNet39, MobileNetV2, ResNet18, ESPNetV2)
│   └── nanodet/       # 10 configs (various backbones, datasets)
├── multitask/
│   ├── deeplabv3/     # 4 configs (NanoDet + DeepLabV3)
│   └── espnetv2/      # 1 config (NanoDet + ESPNetV2)
└── segmentation/
    ├── deeplabv3/     # 6 configs
    └── espnetv2/      # 6 configs
```

Total: **32 verified configs** (all load successfully).
