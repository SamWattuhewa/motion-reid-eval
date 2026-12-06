#!/usr/bin/env sh
# Rerun every analysis reported in the paper from the committed grid CSVs and per-participant summary tables.
# No training; a few minutes on a laptop. Each step rewrites its output in results/confirm/.
# Usage: sh reproduce_analyses.sh        (then: git status results/  -> no changes expected)
set -e
G=$(ls results/confirm/motion-reid-confirm-*/grid_confirm_*.csv)
python tests/test_rank_stability.py
python tests/test_splits.py
python code/rank_stability.py $G > results/confirm/rank_stability_all.txt
python code/decision_cost.py $G --out results/confirm/decision_cost > results/confirm/decision_cost_all.txt
python code/participant_uncertainty.py > results/confirm/participant_uncertainty.txt
python code/selection_procedure_split.py > results/confirm/selection_procedure_split.txt
echo "Done. 'git status results/' should report no modified files."
