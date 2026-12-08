#!/bin/bash
#SBATCH --job-name=paperc-cnn
#SBATCH --partition=gpu.q
#SBATCH --gres=gpu:2g.10gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-49%5
#SBATCH --output=slurm-paperc-cnn-%A_%a.out
# Sanitised public copy: the run used a fixed personal Lustre path; here it is $SCIAMA_ROOT (export it, or
# pass it with sbatch --export=ALL,SCIAMA_ROOT=...). The directory layout below it is unchanged.
SCIAMA_ROOT=${SCIAMA_ROOT:?export SCIAMA_ROOT=<your personal Lustre directory>}

# Paper C Step C full CNN run (PHASE2_PROTOCOL.md s4) as 50 shards: 5 datasets x 5 seeds x 2 regimes. Each shard
# trains A1 (raw, evaluated on every condition) + A2 for every non-no-op candidate of its (dataset, seed, regime):
# 12 trainings (WISDM 11; downsample 25 is a no-op there), 590 in all.
# APPROVED by Sam 2026-12-07: 590 trainings, these 50 shards, at most 5 concurrent, 3 h per shard; frozen model and
# analysis settings unchanged. Production test outcomes stay uninspected until the merge completeness check and the
# planned analysis.
#
# Sizing, a PLANNING ESTIMATE, not an upper bound (one timing fit, job 3613132, WISDM, MIG 2g.10gb: 2.13 s/epoch for
# 74,001 fit windows of length 51; length-128 datasets scaled linearly, every training at the 100-epoch cap): worst
# shard WISDM random ~39 min, MotionSense 20, PAMAP2 15, HAPT 9, MHEALTH 5; ~13.5 GPU-h in all. Contention on the
# shared GPU, other node types and A1 scoring of every condition are not in the estimate. The 3 h limit is ~4.6x the
# worst shard. Memory: the timing job's 1.85 GB was PEAK HOST RAM (max RSS of a single-condition A2 shard), not GPU
# memory; a full shard also holds every condition's native-grid windows (WISDM ~11 x 150 MB) and the A1 scoring
# arrays, so --mem=32G leaves wide headroom. GPU memory (HAPT smoke: 213 MB peak) is not a constraint.
# Restarts: a timed-out or interrupted shard is resubmitted with the same index. Every recorded fit, ok OR terminal
# failure, is skipped, so the frozen retry budget (1 + 2 retries) is never reset; an interrupted, unrecorded fit
# restarts from epoch 1. Never run two jobs on one shard directory. %5 keeps us at half the MaxJobs=10 limit.
# Shard 20 (wisdm_watch seed 0 random) must first be seeded with the retained timing fit (code/import_cnn_fit.py,
# RUNBOOK.md); the job refuses to start without its provenance record.
#
# Usage (from this sciama/ folder, after git pull at the approved commit):
#   EXPECTED_COMMIT=<full hash> sbatch job_cnn_array.slurm            # all 50
#   EXPECTED_COMMIT=<full hash> sbatch --array=17 job_cnn_array.slurm # resubmit one shard
set -euo pipefail

ROOT=$SCIAMA_ROOT/paperc
PROC=$ROOT/processed
ENV=$SCIAMA_ROOT/envs/paperc
HERE=${SLURM_SUBMIT_DIR:?run sbatch from the sciama/ folder}
[ -f "$HERE/job_cnn_array.slurm" ] || { echo "sbatch must be run from C-motion-reidentification/sciama"; exit 1; }
REL=$(cd "$HERE/../release/motion-reid-eval" && pwd)
: "${EXPECTED_COMMIT:?set EXPECTED_COMMIT to the approved Barin commit}"

DATASETS=(hapt motionsense wisdm_watch pamap2 mhealth)
REGIMES=(random heldout)
i=$SLURM_ARRAY_TASK_ID
DS=${DATASETS[$((i / 10))]}
SEED=$(((i % 10) / 2))
REGIME=${REGIMES[$((i % 2))]}
OUT=$ROOT/results/cnn-full/$DS/seed${SEED}_$REGIME
mkdir -p "$OUT"
if [ "$DS/$SEED/$REGIME" = "wisdm_watch/0/random" ] && [ ! -f "$OUT/imported_fit_provenance.json" ]; then
  echo "shard 20: import the retained timing fit first (RUNBOOK.md)"; exit 1
fi

module load git/2.48.0 miniconda/25.7.0
HEAD=$(git -C "$REL" rev-parse HEAD)
[ "$HEAD" = "$EXPECTED_COMMIT" ] || { echo "checkout is $HEAD, expected $EXPECTED_COMMIT"; exit 1; }
[ -z "$(git -C "$REL" status --porcelain -- code)" ] || { echo "code/ has uncommitted changes"; exit 1; }
source activate "$ENV"

declare -A SHA=(
 [hapt]=e994155aa500e56ec36d4a36148e364011b34a5fbf6d109540df8786cbca92ca
 [motionsense]=664bb9f857de3d6c01ce6be88c968b8d400dc5f415360b4097fadb974838aea8
 [wisdm_watch]=cd8364fba524b05d09caf0d38d6cafdc8e5cab190e56ad26b2536d532297409e
 [pamap2]=fd70dcd24d1d338ed6f0d9ae501954194ac34284c43a509fa2fcf2a0ea2c529f
 [mhealth]=0b26efeb2d99f61e916ee979566fdc99bf7ca24af56fc27ea450aa7251419ae1
)
echo "${SHA[$DS]}  $PROC/$DS.npz" | sha256sum -c -

J=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
{ echo "job $J node $(hostname) commit $HEAD dataset $DS seed $SEED regime $REGIME"; date -Is; } >> "$OUT/provenance.txt"
nvidia-smi > "$OUT/gpu-$J.txt"
pip freeze > "$OUT/pip-freeze-$J.txt"
SECONDS=0
python -u "$REL/code/run_cnn.py" "$PROC" "$OUT" "$DS" "$SEED" --regimes "$REGIME" > "$OUT/runner-$J.log" 2>&1
echo "wall seconds $SECONDS" >> "$OUT/provenance.txt"
