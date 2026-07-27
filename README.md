# Evaluating View Sparsity in Dynamic Volumetric Video Reconstruction

This UROP project is an empirical evaluation of the official SIGGRAPH Asia
2026 Volumetric Video Challenge FTGSPP baseline, not a newly proposed
reconstruction method. It studies how calibrated training-view count (6, 4,
3, and 2 views) changes novel-view reconstruction quality on a fixed public
validation sequence.

The current protocol preserves the same sequence, frame range, scale,
optimization iterations, seed, and eight held-out evaluation cameras for all
view counts. It records PSNR, SSIM, LPIPS-Alex, runtime, camera IDs, rendered
PNG files, error maps, and figures.

## Local data layout

The restricted challenge release must stay under `data/` (ignored by Git):

```text
data/SiggraphAsia2026VVC/
  baseline_code/                       # official FTGSPP checkout
  siga/sparse/val/001_1_seq0.tar       # public validation archive
  siga/sparse/val/001_1_seq0/           # extracted locally, ignored
```

The official sparse validation split for `001_1_seq0` has these fixed camera
sets:

```text
official train: 12, 15, 28, 29, 47, 51
held-out test:  02, 10, 17, 18, 19, 33, 38, 46
```

## Environment and first baseline check

The official baseline requires Linux, Python 3.12, CUDA Toolkit 12.1,
PyTorch 2.5.1+cu121, `gsplat==1.5.3`, and a functioning NVIDIA driver. From
the project root, extract the first scene and create the baseline environment:

```bash
tar -xf data/SiggraphAsia2026VVC/siga/sparse/val/001_1_seq0.tar \
  -C data/SiggraphAsia2026VVC/siga/sparse/val
cd data/SiggraphAsia2026VVC/baseline_code
UV_CACHE_DIR=/tmp/ftgspp-uv-cache bash scripts/install_env.sh
```

Generate the checked-in full-study manifests (already generated for the first
scene) and run the first official six-view preflight on GPU 0:

```bash
cd /data/luoyizhang/projects/siga2026-vvc
CUDA_VISIBLE_DEVICES=0 scripts/run_baseline.sh \
  configs/experiments/001_1_seq0/views_6.json check
```

That command writes `outputs/001_1_seq0/views_6/config.resolved.yaml` after
confirming images, calibrations, the official six training cameras, and the
fixed held-out cameras. It does not train.

If a PyTorch image-decoding DataLoader worker segfaults, keep the experiment
manifest unchanged and append these narrowly scoped Hydra overrides. The
launcher records them in its command log:

```bash
CUDA_VISIBLE_DEVICES=0 scripts/run_baseline.sh \
  configs/experiments/001_1_seq0/views_6.json full \
  train.num_workers=0 train.persistent_workers=false eval.num_workers=0
```

For a reduced debugging run (clearly separate from final 30k experiments):

```bash
.venv/bin/python scripts/select_views.py \
  --scene-root data/SiggraphAsia2026VVC/siga/sparse/val/001_1_seq0 \
  --output-dir configs/debug/001_1_seq0 --frames-stop 10 --iterations 10 \
  --init-num-gaussians 100000
CUDA_VISIBLE_DEVICES=0 scripts/run_baseline.sh \
  configs/debug/001_1_seq0/views_6.json full
```

To run reconstruction, held-out rendering, and metrics as one resumable
workflow—with CUDA-safe DataLoader settings—use the orchestrator instead:

```bash
CUDA_VISIBLE_DEVICES=0 scripts/run_experiment.sh \
  configs/debug/001_1_seq0/views_6.json full \
  --frame-interval 1 --num-workers 0
```

It forwards zero-worker Hydra overrides to reconstruction, renders missing
files to `run_<iterations>/test_render/`, and overwrites the per-experiment
metric CSV and JSON summary. Use `--overwrite-render` to regenerate existing
PNG files. `check` mode runs only the reconstruction preflight.

## Full 6/4/3/2-view study

`scripts/select_views.py` reads the official train/test YAMLs, computes
camera centers from `extri.yml`, and selects subsets with a deterministic
maximin spacing rule. It writes JSON manifests to
`configs/experiments/<scene>/`; manifests explicitly keep `eval_cameras`
equal to the original held-out list.

```bash
# Regenerate a final 300-frame / 30k-iteration set if necessary.
.venv/bin/python scripts/select_views.py \
  --scene-root data/SiggraphAsia2026VVC/siga/sparse/val/001_1_seq0 \
  --output-dir configs/experiments/001_1_seq0

CUDA_VISIBLE_DEVICES=0 scripts/run_experiment.sh configs/experiments/001_1_seq0/views_6.json full --num-workers 0
CUDA_VISIBLE_DEVICES=1 scripts/run_experiment.sh configs/experiments/001_1_seq0/views_4.json full --num-workers 0
CUDA_VISIBLE_DEVICES=2 scripts/run_experiment.sh configs/experiments/001_1_seq0/views_3.json full --num-workers 0
CUDA_VISIBLE_DEVICES=3 scripts/run_experiment.sh configs/experiments/001_1_seq0/views_2.json full --num-workers 0
```

Each run is isolated under `outputs/<scene>/views_<N>/run_30000/`, with the
manifest, baseline log, resolved configuration, checkpoints, and runtime
metadata. `outputs/` is ignored.

## Rendering, evaluation, and figures

`run_experiment.sh` is the standard way to render and evaluate. To run those
stages manually from the official baseline environment, keep workers at zero:

```bash
RUN=outputs/001_1_seq0/views_6/run_30000
data/SiggraphAsia2026VVC/baseline_code/.venv/bin/python \
  data/SiggraphAsia2026VVC/baseline_code/scripts/render_test_views.py \
  "$RUN" "$RUN/test_render" --frame-interval 1 --num-workers 0

data/SiggraphAsia2026VVC/baseline_code/.venv/bin/python scripts/evaluate.py \
  --experiment configs/experiments/001_1_seq0/views_6.json --run-path "$RUN" \
  --frame-interval 1 --num-workers 0
```

`results/metrics.csv` accumulates per-frame rows; per-experiment CSV and JSON
summaries are saved alongside it. The evaluator uses the official FTGSPP data
loader, renderer, and TorchMetrics PSNR/SSIM/LPIPS implementations. It fails
when the trained/evaluated camera lists differ from the manifest.

For poster figures, provide one rendered directory per view count:

```bash
data/SiggraphAsia2026VVC/baseline_code/.venv/bin/python scripts/visualize_results.py \
  --ground-truth-root data/SiggraphAsia2026VVC/siga/sparse/val/001_1_seq0/images \
  --camera 02 --frame 000100 --render 6=outputs/001_1_seq0/views_6/run_30000/test_render \
  --render 4=outputs/001_1_seq0/views_4/run_30000/test_render \
  --render 3=outputs/001_1_seq0/views_3/run_30000/test_render \
  --render 2=outputs/001_1_seq0/views_2/run_30000/test_render \
  --summary results/summary_001_1_seq0_views_6.json \
  --summary results/summary_001_1_seq0_views_4.json \
  --summary results/summary_001_1_seq0_views_3.json \
  --summary results/summary_001_1_seq0_views_2.json
```

This creates qualitative strips, absolute-error maps, optional zoomed crops,
and a PSNR/SSIM/LPIPS-versus-view-count plot in `results/figures/`.

## Current status and limitations

The public validation archive and reproducible manifests are prepared. No
quality numbers are claimed until the official environment runs successfully.
The pipeline currently covers one validation sequence and deliberately does
not change the reconstruction model or introduce distributed training.
