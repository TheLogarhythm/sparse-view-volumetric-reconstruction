#!/usr/bin/env bash
# Reconstruct one manifest, render its held-out views, and compute metrics.
set -Eeuo pipefail

usage() {
  cat <<'EOF'
usage: scripts/run_experiment.sh MANIFEST [full|check] [options]

Options:
  --frame-interval N  Render and evaluate every Nth frame (default: 1).
  --num-workers N     DataLoader workers for every stage (default: 0).
  --overwrite-render  Re-render PNG files that already exist.
EOF
}

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BASELINE_ROOT="$PROJECT_ROOT/data/SiggraphAsia2026VVC/baseline_code"
BASELINE_PYTHON="$BASELINE_ROOT/.venv/bin/python"
BASELINE_LAUNCHER="$PROJECT_ROOT/scripts/run_baseline.sh"
RENDERER="$BASELINE_ROOT/scripts/render_test_views.py"
EVALUATOR="$PROJECT_ROOT/scripts/evaluate.py"

MANIFEST=${1:-}
[[ -n "$MANIFEST" ]] || { usage >&2; exit 2; }
shift

MODE=full
if (($#)) && [[ "$1" != --* ]]; then
  MODE=$1
  shift
fi
[[ "$MODE" == check || "$MODE" == full ]] || {
  echo "mode must be check or full" >&2
  exit 2
}

FRAME_INTERVAL=1
NUM_WORKERS=0
OVERWRITE_RENDER=false
while (($#)); do
  case "$1" in
    --frame-interval)
      (($# >= 2)) || { echo "--frame-interval requires a value" >&2; exit 2; }
      FRAME_INTERVAL=$2
      shift 2
      ;;
    --num-workers)
      (($# >= 2)) || { echo "--num-workers requires a value" >&2; exit 2; }
      NUM_WORKERS=$2
      shift 2
      ;;
    --overwrite-render)
      OVERWRITE_RENDER=true
      shift
      ;;
    *)
      echo "unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

[[ -f "$MANIFEST" ]] || { echo "missing experiment config: $MANIFEST" >&2; exit 2; }
[[ -x "$BASELINE_PYTHON" ]] || { echo "missing baseline environment: $BASELINE_PYTHON" >&2; exit 2; }
[[ "$FRAME_INTERVAL" =~ ^[1-9][0-9]*$ ]] || { echo "frame interval must be a positive integer" >&2; exit 2; }
[[ "$NUM_WORKERS" =~ ^[0-9]+$ ]] || { echo "num workers must be a non-negative integer" >&2; exit 2; }

read_config() {
  "$BASELINE_PYTHON" - "$MANIFEST" "$1" <<'PY'
import json
import sys

value = json.load(open(sys.argv[1]))
for key in sys.argv[2].split('.'):
    value = value[key]
print(value)
PY
}

SCENE=$(read_config scene)
VIEW_COUNT=$(read_config view_count)
ITERATIONS=$(read_config train_iterations)
RUN_PATH="$PROJECT_ROOT/outputs/$SCENE/views_$VIEW_COUNT/run_$ITERATIONS"
CHECKPOINT="$RUN_PATH/gaussians.pt"

print_command() {
  printf 'command:'
  printf ' %q' "$@"
  printf '\n'
}

if [[ "$MODE" == full && -s "$CHECKPOINT" ]]; then
  echo "reconstruction already complete; skipping: $CHECKPOINT"
else
  "$BASELINE_LAUNCHER" "$MANIFEST" "$MODE" \
    "train.num_workers=$NUM_WORKERS" \
    "train.persistent_workers=false" \
    "eval.num_workers=$NUM_WORKERS"
fi

if [[ "$MODE" == check ]]; then
  exit 0
fi

RENDER_COMMAND=(
  "$BASELINE_PYTHON" "$RENDERER" "$RUN_PATH" "$RUN_PATH/test_render"
  --frame-interval "$FRAME_INTERVAL"
  --num-workers "$NUM_WORKERS"
)
if [[ "$OVERWRITE_RENDER" == true ]]; then
  RENDER_COMMAND+=(--overwrite)
fi
EVALUATE_COMMAND=(
  "$BASELINE_PYTHON" "$EVALUATOR"
  --experiment "$MANIFEST"
  --run-path "$RUN_PATH"
  --frame-interval "$FRAME_INTERVAL"
  --num-workers "$NUM_WORKERS"
)

if [[ "${FTGSPP_DRY_RUN:-0}" == 1 ]]; then
  print_command "${RENDER_COMMAND[@]}"
  print_command "${EVALUATE_COMMAND[@]}"
  exit 0
fi

[[ -s "$CHECKPOINT" ]] || {
  echo "missing trained checkpoint: $CHECKPOINT" >&2
  exit 1
}

"${RENDER_COMMAND[@]}"
"${EVALUATE_COMMAND[@]}"
