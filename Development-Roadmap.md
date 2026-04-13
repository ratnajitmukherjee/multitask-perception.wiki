# Development Roadmap

## Phase Overview

| Phase | Status | Description |
|-------|--------|-------------|
| 1. Infrastructure | COMPLETE | Project structure, backbone, config, Docker |
| 2. Migration | COMPLETE | Port heads from old codebase, unify config schema |
| 3. Datasets | NEXT | KITTI, nuScenes, BDD100K loaders + pseudo-labeling |
| 4. Training | PENDING | Detection → Segmentation → Multitask training |
| 5. Depth | PENDING | Monocular depth estimation head |
| 6. Optimization | PENDING | Hyperparams, compression, ONNX export |
| 7. Video | FUTURE | Temporal module, tracking (2-3 months out) |

## Phase 1: Infrastructure (COMPLETE)

- Project structure with Poetry, Docker
- Core `MultitaskPerceptionModel` architecture
- 3 backbone families (HarDNet, VoVNet, MobileNetV3)
- YACS configuration system
- Placeholder heads for segmentation and depth

## Phase 2: Migration (COMPLETE — 2026-04-14)

- Ported NanoDet and CenterNet detection heads from old codebase
- Ported DeepLabV3, ESPNetV2, SegFormer segmentation heads (stubs)
- Ported solver (SGD, Adam, 4 LR schedulers)
- **Config schema migration (Option A — forward):**
  - 58 files changed, 644 insertions, 960 deletions
  - Unified to NEW schema: `TASK.ENABLED`, `MODEL.HEADS.*`, `DATALOADER.*`, `SOLVER.OPTIMIZER/BASE_LR`
  - All 32 YAML configs verified loading
- **SSD dead code removed:** 3 configs, box_utils.py, SSDTargetTransform

## Phase 3: Datasets (NEXT)

- Unified multitask dataset from KITTI + nuScenes + BDD100K + Cityscapes + Mapillary Vistas (~130K images)
- Pseudo-labeling for missing depth annotations using ZoeDepth-NK
- Common format: detection boxes + segmentation masks + depth maps per image

## Phase 4: Training (PENDING)

1. Detection-only training (NanoDet on COCO/VOC)
2. Segmentation-only training (DeepLabV3 on Cityscapes)
3. Multitask joint training (detection + segmentation)
4. Loss weight tuning and task balancing

## Phase 5: Depth Integration (PENDING)

- Implement SimpleDecoder depth head
- Self-supervised or pseudo-supervised depth training
- Joint 3-task training (detection + segmentation + depth)

## Phase 6: Optimization (PENDING)

- Hyperparameter search
- Model compression (pruning, quantization)
- ONNX export and TensorRT optimization
- Benchmarking on target hardware

## Phase 7: Video Support (FUTURE — 2-3 months)

- Temporal module (LSTM/GRU/Transformer)
- Video-based inference with temporal consistency
- Object tracking integration

## Known Issues

| # | Issue | Severity | Notes |
|---|-------|----------|-------|
| 1 | Pretrained backbone weights not implemented | HIGH | Random init only — first priority fix |
| 2 | Hard `.cuda()` calls in CenterNet/NanoDet losses | MEDIUM | Not device-agnostic, blocks CPU/MPS |
| 3 | Undefined `CenternetHelper` ONNX references | LOW | CenterNet ONNX export path broken |
| 4 | Segmentation heads are placeholder stubs | HIGH | Need actual implementations |
| 5 | Depth head not implemented | MEDIUM | Phase 5 work |

## Budget

| Resource | Cost |
|----------|------|
| Claude Pro | ~$60 |
| Lambda Labs RTX 4090 (cloud) | ~$125 |
| **Total** | **~$185** |
