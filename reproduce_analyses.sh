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
python code/participant_uncertainty.py --metric top5 > results/confirm/participant_uncertainty_top5.txt
python code/participant_uncertainty.py --metric recording > results/confirm/participant_uncertainty_recording.txt
python code/absolute_risk.py > results/confirm/absolute_risk.txt
python code/selection_feasibility.py > results/confirm/selection_feasibility.txt
python code/exclusions_participants.py > results/confirm/exclusions_participants.txt
python code/metric_sensitivity.py > results/confirm/metric_sensitivity.txt
python code/figure_privacy_utility.py
# Phase 2 preparation: frozen H1 code tests, Step B controls, exploratory Phase 1 value of the H1 statistic
python tests/test_h1_crossfit.py
python tests/test_step_b.py
python tests/test_h1_phase2.py
python tests/test_phase2_descriptive.py
python tests/test_rf_extra.py
python code/step_b_report.py > /dev/null
python code/h1_phase1_exploratory.py > /dev/null
# Phase 2 results (present once the SCIAMA runs are merged into results/phase2/)
if [ -d results/phase2/cnn-merged ]; then
  python code/extra_eligible.py results/phase2/rf-extra results/phase2/rf-extra/grids/*/grid_s*.csv \
    --checks results/phase2/cnn-checks/*.json > /dev/null
  python code/h1_phase2.py results/phase2/cnn-merged results/phase2/h1_phase2.txt > /dev/null
  python code/phase2_descriptive.py results/phase2/cnn-merged --rf-extra results/phase2/rf-extra \
    --out results/phase2/phase2_descriptive.txt > /dev/null
fi
# The CNN tests need PyTorch (not in requirements.txt): python tests/test_cnn.py; python tests/test_merge_cnn.py
echo "Done. 'git status results/' should report no modified files."
