#!/bin/bash
#SBATCH --job-name=paperc-wisdm-time
#SBATCH --partition=gpu.q
#SBATCH --gres=gpu:2g.10gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-wisdm-timing-%j.out
# Sanitised public copy: the run used a fixed personal Lustre path; here it is $SCIAMA_ROOT (export it, or
# pass it with sbatch --export=ALL,SCIAMA_ROOT=...). The directory layout below it is unchanged.
SCIAMA_ROOT=${SCIAMA_ROOT:?export SCIAMA_ROOT=<your personal Lustre directory>}
set -euo pipefail
ROOT=$SCIAMA_ROOT/paperc
SRC=$ROOT/staging/wisdm-timing-20261207
OUT=$ROOT/results/wisdm-timing-20261207
module load miniconda/25.7.0
source activate $SCIAMA_ROOT/envs/paperc
mkdir -p "$OUT"
cd "$SRC"
sha256sum -c SHA256SUMS > "$OUT/source-checks-${SLURM_JOB_ID}.txt"
sha256sum "$ROOT/processed/wisdm_watch.npz" > "$OUT/data-sha-${SLURM_JOB_ID}.txt"
pip freeze > "$OUT/pip-freeze-${SLURM_JOB_ID}.txt"
nvidia-smi > "$OUT/gpu-${SLURM_JOB_ID}.txt"
# Production outputs are retained but not inspected during timing assessment.
# An interrupted fit restarts from epoch 1; completed/terminal failed fits are skipped.
/usr/bin/time -v -o "$OUT/resources-${SLURM_JOB_ID}.txt" python -u code/run_cnn.py \
 "$ROOT/processed" "$OUT" wisdm_watch 0 --regimes random \
 --attackers A2 --conditions P3_quantise_16 > "$OUT/runner-${SLURM_JOB_ID}.log" 2>&1
