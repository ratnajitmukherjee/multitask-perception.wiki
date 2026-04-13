# Getting Started

## Prerequisites

- Python 3.12+
- CUDA 11.8
- Poetry 2.3+
- GPU with 11GB+ VRAM (GTX 1080 Ti or better)

## Installation

```bash
git clone https://github.com/ratnajitmukherjee/multitask-perception.git
cd multitask-perception
poetry install
```

## Training

```bash
# Single GPU
poetry run python train.py --config-file configs/detection/nanodet/vovnet39_nanodet512_coco128.yaml

# Multi-GPU (distributed)
poetry run python -m torch.distributed.launch --nproc_per_node=2 \
    train.py --config-file configs/detection/nanodet/vovnet39_nanodet512_coco128.yaml

# With CLI overrides
poetry run python train.py --config-file configs/detection/nanodet/vovnet39_nanodet512_coco128.yaml \
    SOLVER.BASE_LR 0.0005 DATALOADER.BATCH_SIZE 4
```

### Training Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--config-file` | required | Path to experiment YAML |
| `--log_step` | 10 | Print logs every N iterations |
| `--save_step` | 2500 | Save checkpoint every N iterations |
| `--eval_step` | 2500 | Evaluate every N iterations |
| `--pretrained_path` | "" | Path to pretrained model |
| `--use_tensorboard` | True | Enable TensorBoard logging |
| `--calc_energy` | False | Measure energy consumption |
| `opts` | None | CLI config overrides (KEY VALUE pairs) |

## Evaluation

```bash
# Evaluate latest checkpoint
poetry run python test.py --config-file configs/detection/nanodet/vovnet39_nanodet512_coco128.yaml

# Evaluate specific checkpoint
poetry run python test.py --config-file configs/detection/nanodet/vovnet39_nanodet512_coco128.yaml \
    --ckpt /path/to/model_final.pth

# With FLOPs/speed benchmarking (omit --eval_only)
poetry run python test.py --config-file configs/detection/nanodet/vovnet39_nanodet512_coco128.yaml
```

## Inference

```bash
# Single image
poetry run python infer.py --config-file configs/detection/nanodet/vovnet39_nanodet512_coco128.yaml \
    --ckpt /path/to/model.pth \
    --input /path/to/image.jpg \
    --output_dir ./output

# Directory of images
poetry run python infer.py --config-file configs/detection/nanodet/vovnet39_nanodet512_coco128.yaml \
    --ckpt /path/to/model.pth \
    --input /path/to/images/ \
    --output_dir ./output

# JSON output format
poetry run python infer.py --config-file configs/detection/nanodet/vovnet39_nanodet512_coco128.yaml \
    --ckpt /path/to/model.pth \
    --input /path/to/image.jpg \
    --output_format json
```

## Creating a New Experiment

1. Copy an existing YAML config that's closest to your setup
2. Modify the keys you need (backbone, head, dataset, solver)
3. Run training with the new config

Example — NanoDet with VoVNet39 on a custom dataset:

```yaml
TASK:
  ENABLED: ["detection"]
MODEL:
  BACKBONE:
    NAME: "vovnet39"
    OUT_CHANNELS: [512, 768, 1024]
  HEADS:
    DETECTION:
      NAME: "NanoDet"
      NUM_CLASSES: 5  # your number of classes
INPUT:
  IMAGE_SIZE: 512
DATASETS:
  TRAIN: ["my_dataset_train"]
  TEST: ["my_dataset_val"]
DATALOADER:
  BATCH_SIZE: 8
  NUM_WORKERS: 4
SOLVER:
  OPTIMIZER: "SGD_optimizer"
  BASE_LR: 1e-3
  MAX_ITER: 50000
OUTPUT_DIR: "./outputs/my_experiment"
```
