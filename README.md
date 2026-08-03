# SIGGRAPH Asia 2026 Volumetric Video Challenge

This branch focuses on improving the official evaluation metrics for the
SIGGRAPH Asia 2026 Volumetric Video Challenge sparse-view track. It is an
engineering and empirical optimization workspace, not a claim of a new method
unless and until a method is explicitly documented and evaluated.

The completed UROP view-count study is preserved separately on
`archive/view-count-study` and pinned by the annotated tag
`view-count-study-2026-08-03`. Its compact metric record and artifact manifest
are available on that branch under `docs/view-count-study/`.

## Current challenge baseline

The official FTGSPP baseline has been completed on public validation scene
`001_1_seq0` using 300 frames, scale 0.5, seed 0, and 30,000 iterations.
The six-view reference uses cameras `12,15,28,29,47,51` and is evaluated on
the fixed cameras `02,10,17,18,19,33,38,46`.

| Reference setting | PSNR (dB) ↑ | SSIM ↑ | LPIPS-Alex ↓ |
| --- | ---: | ---: | ---: |
| Official 6-view FTGSPP baseline | 22.276 | 0.874 | 0.158 |

This is the current local validation reference, not a challenge leaderboard
score. Public test images are unavailable by design; do not infer official
test performance from public validation results.

## Layout

```text
configs/
  challenge/                 # future score-optimization manifests and notes
  experiments/               # retained baseline/view-study manifests
docs/
  challenge/                 # validation protocol and experiment discipline
scripts/
  run_baseline.sh            # official FTGSPP launcher
  run_experiment.sh          # resumable train → render → evaluate workflow
  evaluate.py                # per-frame PSNR / SSIM / LPIPS evaluator
data/                         # restricted release and official baseline, ignored
outputs/                      # checkpoints and renders, ignored
results/                      # local metrics and figures, ignored
```

## Environment

### Shared project tooling

The root environment is intentionally lightweight and is used for
visualisation, artifact handling, and tests. It does not contain a
reconstruction method or CUDA stack.

```bash
UV_CACHE_DIR=/tmp/siga2026-vvc-uv-cache uv sync
MPLCONFIGDIR=/tmp/siga2026-vvc-matplotlib \
  uv run python -m unittest discover -s tests -v
```

There is no repository-root `.python-version`: individual methods may require
different Python versions. See `methods/README.md`.

### FTGSPP baseline

The official FTGSPP baseline requires Linux, Python 3.12, CUDA Toolkit 12.1,
PyTorch 2.5.1+cu121, `gsplat==1.5.3`, an NVIDIA driver, and CUDA access.

```bash
cd data/SiggraphAsia2026VVC/baseline_code
UV_CACHE_DIR=/tmp/ftgspp-uv-cache bash scripts/install_env.sh
```

Keep restricted data and the official external baseline under `data/`; neither
belongs in Git.

Future reconstruction methods must own isolated environments under `methods/`.
They may use `uv`, Conda, or Docker as required; their CUDA/PyTorch stack must
not be added to the shared root environment.

## Reproduce the local reference

Run the six-view reference workflow from the project root. The worker
arguments avoid the observed DataLoader fork/segmentation-fault issue.

```bash
CUDA_VISIBLE_DEVICES=0 scripts/run_experiment.sh \
  configs/experiments/001_1_seq0/views_6.json full \
  --frame-interval 1 --num-workers 0
```

The orchestrator skips reconstruction if `gaussians.pt` already exists, renders
missing held-out PNGs, and overwrites the per-experiment metric CSV/JSON.
Use `--overwrite-render` only when intentionally regenerating rendered images.

## Challenge optimization protocol

Use the public validation sequence for rapid, controlled iteration. Each
candidate must record:

- source commit and baseline checkpoint/configuration;
- target scene, frame range, input cameras, test cameras, and seed;
- all changed parameters or code paths;
- per-frame and mean PSNR, SSIM, LPIPS-Alex; and
- training/render runtime, output path, and qualitative failure examples.

Compare a candidate only with a reference using the same validation scene,
frame range, held-out cameras, and metric implementation. Do not use public
test data for tuning. See `docs/challenge/README.md` and
`configs/challenge/README.md` before adding a score-improvement experiment.

## Status

- Local public-validation reference: complete.
- Full 2/3/4/6-view ablation and poster assets: archived.
- Active task: select, implement, and validate challenge-permitted changes
  that improve local validation metrics before any test submission.
- No challenge test score or leaderboard claim is currently made.
