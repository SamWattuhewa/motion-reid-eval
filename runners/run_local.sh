#!/usr/bin/env sh
# Rerun the 5-seed confirmation grid on one machine (same commands the Kaggle kernels ran).
# Usage: sh runners/run_local.sh <processed_dir>
# CPU-heavy: on Kaggle the WISDM grid took about 5 hours per seed. Prefer running seeds in parallel elsewhere.
set -e
P="$1"; OUT=results/rerun; mkdir -p "$OUT"
python -u code/run_grid.py "$P" "$OUT/grid_confirm_hapt-ms.csv" hapt 0,1,2,3,4 --preds "$OUT/preds_hapt-ms"
python -u code/run_grid.py "$P" "$OUT/grid_confirm_hapt-ms.csv" motionsense 0,1,2,3,4 --preds "$OUT/preds_hapt-ms"
for s in 0 1 2 3 4; do
  python -u code/run_grid.py "$P" "$OUT/grid_confirm_wisdm-s$s.csv" wisdm_watch "$s," --preds "$OUT/preds_wisdm-s$s"
done
# reduce the window-level predictions to the per-participant tables the analyses read
python code/export_summaries.py "$OUT" "$OUT/summaries"
