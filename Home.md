# Multitask Perception

A unified multitask perception system for autonomous driving that performs **object detection**, **semantic segmentation**, and **monocular depth estimation** through a single shared backbone network.

## Why Multitask?

Running separate models for each perception task is expensive. A shared backbone extracts features once and feeds them to lightweight task-specific heads, reducing compute, memory, and latency — critical for deployment on resource-constrained hardware like a GTX 1080 Ti (11GB VRAM).

## Architecture

```
Input Image → Backbone (shared) → [Optional Neck/FPN] → [Optional Temporal] →
  ├── Detection Head (NanoDet or CenterNet)
  ├── Segmentation Head (SegFormer, DeepLabV3, or ESPNetV2)
  └── Depth Head (SimpleDecoder — not yet implemented)
```

## Quick Links

| Page | Description |
|------|-------------|
| [[Architecture]] | Model architecture, backbone/head details, data flow |
| [[Configuration-System]] | YACS config schema, YAML structure, key reference |
| [[Getting-Started]] | Installation, training, evaluation, inference |
| [[Project-Structure]] | Package layout, file organization |
| [[Training-Guide]] | Training pipeline, config examples, distributed training |
| [[Development-Roadmap]] | Phases, current status, known issues |

## Tech Stack

| Component | Version |
|-----------|---------|
| Python | 3.12.12 |
| PyTorch | 2.2.0 |
| CUDA | 11.8 |
| Package Manager | Poetry 2.3.2 |
| Config System | YACS |
| Logging | TensorBoard, WandB |

## Current Status

**Phase 2 (Migration) complete** as of 2026-04-14. Config schema unified across all 32 YAML configs and ~55 Python source files. SSD dead code removed. Next: pretrained backbone weights, dataset preparation, then training.
