#!/usr/bin/env bash
# Run evaluate.py for several seeds, then aggregate the results.
#
#   SEEDS="0 1 2 3 4" OUT=outputs/cifar10 scripts/run_seeds.sh --data data --device cuda --cola --controls
#
# All arguments go to evaluate.py. Run the same command again after an interruption:
# finished seeds are skipped and unfinished Original/Retrain training is resumed.
# Use a new OUT folder when you change the arguments.
set -euo pipefail

SEEDS=${SEEDS:-"0 1 2 3 4"}
OUT=${OUT:-outputs/seeds}
PYTHON=${PYTHON:-python}
ROOT=$(cd "$(dirname "$0")/.." && pwd)

files=()
for seed in $SEEDS; do
  dir="$OUT/seed$seed"
  if [ -f "$dir/metrics.json" ]; then
    echo "seed $seed: already finished, skipping"
  else
    echo "seed $seed: running"
    "$PYTHON" "$ROOT/evaluate.py" "$@" --seed "$seed" --output "$dir" --resume
  fi
  files+=("$dir/metrics.json")
done
"$PYTHON" "$ROOT/aggregate.py" "${files[@]}" --output "$OUT"
