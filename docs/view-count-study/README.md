# Archived View-Count Study

This directory is the compact scientific record for the completed UROP study,
"Evaluating View Sparsity in Dynamic Volumetric Video Reconstruction." It is
frozen on the `archive/view-count-study` branch and tagged
`view-count-study-2026-08-03`.

## Scope

- **Baseline:** official SIGGRAPH Asia 2026 VVC FTGSPP baseline.
- **Scene:** `001_1_seq0`, public `siga/sparse/val` split.
- **Frames:** 0–299 at scale 0.5.
- **Training:** 30,000 iterations, seed 0, 1,999,996 initialized Gaussians.
- **Held-out evaluation cameras:** `02, 10, 17, 18, 19, 33, 38, 46`.
- **Metric grain:** 2,400 images per setting (300 frames × 8 cameras).

The only intended independent variable is the count of calibrated training
views. Camera subsets are defined in `configs/experiments/001_1_seq0/`.

## Final results

| Training views | Training camera IDs | PSNR (dB) ↑ | SSIM ↑ | LPIPS-Alex ↓ |
| ---: | --- | ---: | ---: | ---: |
| 6 | 12, 15, 28, 29, 47, 51 | 22.276 | 0.874 | 0.158 |
| 4 | 12, 28, 29, 51 | 18.850 | 0.818 | 0.244 |
| 3 | 12, 29, 47 | 17.343 | 0.780 | 0.326 |
| 2 | 12, 29 | 13.507 | 0.654 | 0.458 |

The result supports a cautious conclusion only for this sequence, baseline,
frame range, subset policy, and held-out camera set: reducing input views
decreased PSNR/SSIM and increased LPIPS monotonically.

## Reproduction

Use the manifests and project-owned orchestrator; the official baseline code
and restricted dataset remain under `data/` and are ignored by Git.

```bash
CUDA_VISIBLE_DEVICES=0 scripts/run_experiment.sh \
  configs/experiments/001_1_seq0/views_6.json full \
  --frame-interval 1 --num-workers 0
```

The orchestrator safely skips training when a completed checkpoint is already
present, then renders and evaluates the run. See `artifact_manifest.json` for
the local artifact locations and completion evidence.

## Known provenance caveat

The 6-view run's `run_metadata.json` was overwritten by a later rejected
rerun, so its recorded status/runtime must not be used as the original training
runtime. Completion is verified by `gaussians.pt`, `gaussians_4dgs.ply`, 2,400
renders, the metric CSV, and the baseline export log. Runtime metadata for the
2-, 3-, and 4-view runs is retained in their output directories.
