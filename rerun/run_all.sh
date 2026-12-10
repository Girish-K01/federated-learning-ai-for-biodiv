#!/usr/bin/env bash
# Stage 1 grid, run sequentially with the Mac kept awake:
#   source-grouped split: centralized, fedavg, local   (the honest comparison)
#   clip-level split:     centralized                  (measures sibling-recording leakage)
# x 3 seeds. Seeds are the outer loop, so a full first seed finishes early.
# Skips any run whose results file already exists, so it can be restarted.
#
#   ./run_all.sh
#   ROUNDS=10 SEEDS="0" ./run_all.sh
set -euo pipefail
cd "$(dirname "$0")"

# Ray (used by Flower's simulation) cannot start workers from a path with spaces,
# so the virtualenv lives outside this folder.
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/.venvs/fl-biodiv-rerun}"
ROUNDS="${ROUNDS:-20}"
SEEDS="${SEEDS:-0 1 2}"
RUNS="${RUNS:-source:centralized source:fedavg source:local clip:centralized}"
mkdir -p results logs

for seed in $SEEDS; do
  for run in $RUNS; do
    split="${run%%:*}"; setup="${run##*:}"
    name="${split}_${setup}_seed${seed}"
    out="results/${name}.json"
    if [[ -f "$out" ]]; then echo "skip $out"; continue; fi
    echo "=== $name rounds=$ROUNDS ($(date +%H:%M)) ==="
    caffeinate -i uv run python run.py --setup "$setup" --split "$split" --seed "$seed" --rounds "$ROUNDS" \
      --out "$out" > "logs/${name}.log" 2>&1 || { echo "FAILED: $name (see logs/${name}.log)"; continue; }
    grep -E "done in" "logs/${name}.log" | cut -c1-160
  done
done
uv run python summarize.py | tee results/summary.md
