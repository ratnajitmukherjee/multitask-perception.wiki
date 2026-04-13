# Training Guide

## Training Pipeline

```
Config Loading → Model Build → Data Loading → Training Loop → Evaluation
```

### 1. Config Loading (`train.py`)

The entry point reads the YAML, determines the detection head, merges the head sub-config, then merges the YAML and CLI overrides:

```python
raw_cfg = yaml.load(open(config_file))
tasks = raw_cfg.get("TASK", {}).get("ENABLED", ["detection"])
if "detection" in tasks:
    det_head = raw_cfg["MODEL"]["HEADS"]["DETECTION"]["NAME"]
    cfg.merge_from_other_cfg(sub_cfg_dict[det_head])
cfg.merge_from_file(config_file)
cfg.merge_from_list(cli_opts)
cfg.freeze()
```

### 2. Model Build

`build_model(cfg)` creates the `MultitaskPerceptionModel` with the configured backbone and heads.

### 3. Data Loading

`make_data_loader(cfg)` builds the data pipeline:
- **Transforms:** Per-head image transforms (CenterNet, NanoDet, or Segmentation)
- **Target transforms:** Per-head ground truth processing (heatmaps for CenterNet, raw boxes for NanoDet)
- **Collation:** `BatchCollator` handles head-specific batching (NanoDet uses list collation, CenterNet uses default)

### 4. Training Loop (`trainer.py`)

```python
for images, targets, _ in data_loader:
    loss_dict = model(images, targets)

    # CenterNet: extract 'loss' key from dict
    if det_name == 'centernet':
        loss = loss_dict['loss']
    # NanoDet: sum all loss values
    else:
        loss = sum(loss_dict.values())

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    scheduler.step()
```

### 5. Evaluation

`do_evaluation(cfg, model)` runs inference on test datasets and computes detection mAP + segmentation mIoU.

## Optimizer Options

| Name | Registry Key | Config |
|------|-------------|--------|
| SGD | `SGD_optimizer` | `SOLVER.MOMENTUM`, `SOLVER.WEIGHT_DECAY` |
| Adam | `Adam_optimizer` | `SOLVER.WEIGHT_DECAY` |

Set via `SOLVER.OPTIMIZER` in the YAML.

## LR Scheduler Options

| Name | Registry Key | Config |
|------|-------------|--------|
| Cosine Annealing | `CosineLR` | `SOLVER.MAX_ITER` |
| Warmup Cosine | `WarmupCosineLR` | `SOLVER.WARMUP_ITERS`, `SOLVER.MIN_LR` |
| MultiStep | `WarmupMultiStepLR` | `SOLVER.LR_STEPS`, `SOLVER.GAMMA` |
| Polynomial | `PolynomialLR` | `SOLVER.MAX_ITER` |

Set via `SOLVER.LR_SCHEDULER` in the YAML.

## Multitask Training

To train detection + segmentation simultaneously:

```yaml
TASK:
  ENABLED: ["detection", "segmentation"]
MODEL:
  HEADS:
    DETECTION:
      NAME: "NanoDet"
      NUM_CLASSES: 80
    SEGMENTATION:
      NAME: "DeepLabV3"
      NUM_CLASSES: 19
  LOSS_WEIGHTS:
    DETECTION: 1.0
    SEGMENTATION: 2.0
```

Loss weights control the relative importance of each task in the total loss.

## Distributed Training

```bash
# 2 GPUs
python -m torch.distributed.launch --nproc_per_node=2 \
    train.py --config-file configs/xxx.yaml

# 4 GPUs
python -m torch.distributed.launch --nproc_per_node=4 \
    train.py --config-file configs/xxx.yaml
```

The learning rate and max iterations are automatically scaled by `num_gpus`.

## Checkpointing

- Checkpoints saved every `--save_step` iterations (default: 2500)
- Final model saved as `model_final.pth`
- Resume training: `--pretrained_path /path/to/checkpoint.pth`
- Checkpoint contains: model state, optimizer state, scheduler state, iteration count

## VRAM Considerations

With 11GB VRAM (GTX 1080 Ti):

| Config | Typical VRAM | Notes |
|--------|-------------|-------|
| NanoDet + VoVNet39 @ 512 | ~4-6GB | Safe with batch_size=8 |
| NanoDet + VoVNet39 @ 1024 | ~8-10GB | Reduce batch_size to 4 |
| CenterNet + HarDNet68 @ 512 | ~5-7GB | Safe with batch_size=8 |
| Multitask (det+seg) @ 512 | ~7-9GB | Reduce batch_size to 4 |
| Multitask @ 1024 | ~10-11GB | batch_size=2, use mixed precision |

Enable mixed precision with `TRAINING.MIXED_PRECISION: True` to reduce VRAM usage.
