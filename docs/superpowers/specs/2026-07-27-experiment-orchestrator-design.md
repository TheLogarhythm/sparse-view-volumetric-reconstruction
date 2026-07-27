# Experiment Orchestrator Design

## Goal

Provide one resumable command that reconstructs an experiment from its JSON
manifest, renders its held-out views, and computes its metrics.  All three
stages must be able to run with zero DataLoader workers to avoid forking after
CUDA initialization.

## Components

### `scripts/run_baseline.sh`

Keep this launcher responsible for deriving the FTGSPP Hydra invocation from
an experiment manifest.  It accepts the manifest and mode as its first two
arguments and forwards every remaining argument as a Hydra override.  This
makes documented invocations such as `train.num_workers=0` effective and
records them in the existing command log and metadata.

### `scripts/run_experiment.sh`

Add a shell orchestrator with this interface:

```
scripts/run_experiment.sh MANIFEST [full|check] [--frame-interval N]
    [--num-workers N] [--overwrite-render]
```

For `full`, it invokes `run_baseline.sh` with safe training and evaluation
worker overrides, derives the run directory from the manifest, verifies that
the trained checkpoint exists, renders held-out views, then invokes the
evaluator.  `check` runs only baseline preflight and stops.

The script passes its GPU environment through unchanged.  It uses the official
baseline virtual environment for rendering and metric evaluation.

### `scripts/evaluate.py`

Add an optional `--num-workers` argument.  When present, it overrides the
worker count used by its held-out view loader; otherwise its current behavior
of using `config.eval.num_workers` remains unchanged.

## Resume and output rules

Reconstruction is delegated to the existing launcher.  Rendering uses the
renderer's existing per-file skip behavior; `--overwrite-render` requests a
fresh render.  Before metrics run, the orchestrator verifies
`run_<iterations>/gaussians.pt` exists and is non-empty.

The evaluator overwrites its per-experiment CSV and JSON summary.  Its shared
`results/metrics.csv` remains append-only for backward compatibility; the
orchestrator does not treat that file as its resume marker.

Metrics intentionally re-render float model outputs from `gaussians.pt` rather
than reading encoded PNGs.  The PNG render stage is retained as a qualitative
artifact.

## Validation

Shell tests cover forwarding overrides, orchestrator argument validation, and
the command sequence with stub executables.  Python tests cover the evaluator
worker-count override without requiring CUDA.
