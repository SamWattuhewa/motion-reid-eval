#!/bin/bash
#SBATCH --job-name=paperc-rf-extra
#SBATCH --partition=gpu.q
#SBATCH --gres=gpu:2g.10gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-9%4
#SBATCH --output=slurm-paperc-rf-extra-%A_%a.out
# Sanitised public copy: the run used a fixed personal Lustre path; here it is $SCIAMA_ROOT (export it, or
# pass it with sbatch --export=ALL,SCIAMA_ROOT=...). The directory layout below it is unchanged.
SCIAMA_ROOT=${SCIAMA_ROOT:?export SCIAMA_ROOT=<your personal Lustre directory>}

# Paper C Phase 2: PAMAP2 / MHEALTH random-forest grid (PHASE2_PROTOCOL.md s2, s2.1, s3; descriptive breadth only).
# The protocol planned this on Kaggle CPU; it runs on SCIAMA instead (platform only, recorded in
# PHASE2_EXECUTION_NOTES.md). 10 tasks: index i -> dataset (pamap2, mhealth)[i // 5], seed i % 5. Each task runs raw +
# the 11 candidates with A1 and A2 on random, random-purged and heldout-temporal (4-window guard) and the activity
# utility; outputs the grid CSV, the participant-pool record and window-level predictions (kept on Lustre; only the
# per-participant summaries are pushed, by job_rf_report.slurm).
# CPU-only RF (n_jobs = the 8 allocated cores); gpu.q with a small slice because it is the partition known to accept
# our jobs. %4 keeps us within MaxJobs=10 next to the CNN array (%5) and its report job. A timed-out task is resubmitted
# with the same index: finished rows are skipped. Run time not measured in advance; 8 h limit.
# Runs from its OWN code clone ($ROOT/code-rf, see RUNBOOK) so the pinned CNN checkout is never touched:
#   cd $ROOT/code-rf/projects/research-publications/C-motion-reidentification/sciama
#   EXPECTED_COMMIT=<hash> sbatch job_rf_extra.slurm
#   sbatch --dependency=afterany:<this array id> --export=ALL,ARRAY_JOB=<this array id> job_rf_report.slurm
set -euo pipefail

ROOT=$SCIAMA_ROOT/paperc
PROC=$ROOT/processed
ENV=$SCIAMA_ROOT/envs/paperc
HERE=${SLURM_SUBMIT_DIR:?run sbatch from the sciama/ folder}
[ -f "$HERE/job_rf_extra.slurm" ] || { echo "sbatch must be run from C-motion-reidentification/sciama"; exit 1; }
REL=$(cd "$HERE/../release/motion-reid-eval" && pwd)
: "${EXPECTED_COMMIT:?set EXPECTED_COMMIT to the commit holding the PAMAP2/MHEALTH grid code}"

DATASETS=(pamap2 mhealth)
i=$SLURM_ARRAY_TASK_ID
DS=${DATASETS[$((i / 5))]}
SEED=$((i % 5))
OUT=$ROOT/results/rf-extra/$DS
mkdir -p "$OUT" "$ROOT/results/rf-extra/preds"

module load git/2.48.0 miniconda/25.7.0
HEAD=$(git -C "$REL" rev-parse HEAD)
[ "$HEAD" = "$EXPECTED_COMMIT" ] || { echo "checkout is $HEAD, expected $EXPECTED_COMMIT"; exit 1; }
[ -z "$(git -C "$REL" status --porcelain -- code)" ] || { echo "code/ has uncommitted changes"; exit 1; }
source activate "$ENV"

declare -A SHA=(
 [pamap2]=fd70dcd24d1d338ed6f0d9ae501954194ac34284c43a509fa2fcf2a0ea2c529f
 [mhealth]=0b26efeb2d99f61e916ee979566fdc99bf7ca24af56fc27ea450aa7251419ae1
)
echo "${SHA[$DS]}  $PROC/$DS.npz" | sha256sum -c -

J=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
{ echo "job $J node $(hostname) commit $HEAD dataset $DS seed $SEED cpus ${SLURM_CPUS_PER_TASK}"; date -Is; } \
  >> "$OUT/provenance_s$SEED.txt"
pip freeze > "$OUT/pip-freeze-$J.txt"
SECONDS=0
python -u "$REL/code/run_grid.py" "$PROC" "$OUT/grid_s$SEED.csv" "$DS" "$SEED," \
  --preds "$ROOT/results/rf-extra/preds" 2>&1 | tee -a "$OUT/runner_s$SEED.log"
echo "done in ${SECONDS}s" | tee -a "$OUT/provenance_s$SEED.txt"
