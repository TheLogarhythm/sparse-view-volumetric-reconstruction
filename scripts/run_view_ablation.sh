#!/usr/bin/env bash
# Run independent configurations serially on the currently visible GPU.
set -Eeuo pipefail
PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MODE=${1:-full}
SCENE=${2:-001_1_seq0}
for count in 6 4 3 2; do
  "$PROJECT_ROOT/scripts/run_baseline.sh" "$PROJECT_ROOT/configs/experiments/$SCENE/views_$count.json" "$MODE"
done
