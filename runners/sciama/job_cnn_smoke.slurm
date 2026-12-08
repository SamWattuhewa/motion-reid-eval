#!/bin/bash
#SBATCH --job-name=paperc-cnn-smoke
#SBATCH --partition=gpu.q
#SBATCH --gres=gpu:2g.10gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-paperc-cnn-smoke-%j.out
# Sanitised public copy: the run used a fixed personal Lustre path; here it is $SCIAMA_ROOT (export it, or
# pass it with sbatch --export=ALL,SCIAMA_ROOT=...). The directory layout below it is unchanged.
SCIAMA_ROOT=${SCIAMA_ROOT:?export SCIAMA_ROOT=<your personal Lustre directory>}

# Paper C Step C engineering smoke test on SCIAMA (PHASE2_PROTOCOL.md s4), the same check as the Kaggle kernel
# samindawatt/paper-c-cnn-smoke: HAPT raw, seed 0, A2-random, 3 epochs; shapes, loss decrease, runtime, peak GPU
# memory. NO test evaluation and no test outputs. Approved by Sam for the smoke test only; the full 600-training
# run is NOT approved and is not in this script.
#
# Code travels in via git (Barin v1, run_cnn.py from commit fc418577). Data: the portable hapt.npz, the same file
# as the Kaggle input (SHA-256 checked below). Outputs go to the release results folder; push them from the
# login node (RUNBOOK.md). Nothing on SCIAMA is backed up.
set -euo pipefail

DATA_ROOT=$SCIAMA_ROOT
# Paths come from the submit directory (sbatch must be run from this sciama/ folder), so the Barin clone can live
# anywhere (e.g. $SCIAMA_ROOT/Barin).
HERE=${SLURM_SUBMIT_DIR:?run sbatch from the sciama/ folder}
[ -f "$HERE/job_cnn_smoke.slurm" ] || { echo "sbatch must be run from C-motion-reidentification/sciama"; exit 1; }
REL=$(cd "$HERE/../release/motion-reid-eval" && pwd)
PROC=$DATA_ROOT/paperc/processed
ENV=$DATA_ROOT/envs/paperc
OUT=$REL/results/cnn_smoke_sciama/job_$SLURM_JOB_ID
HAPT_SHA=e994155aa500e56ec36d4a36148e364011b34a5fbf6d109540df8786cbca92ca

module load miniconda/25.7.0
source activate "$ENV"
mkdir -p "$OUT"

echo "$HAPT_SHA  $PROC/hapt.npz" | sha256sum -c -
(module load git/2.48.0 && git -C "$REL" rev-parse HEAD) > "$OUT/git_commit.txt"
hostname > "$OUT/node.txt"
nvidia-smi > "$OUT/nvidia_smi.txt"
pip freeze > "$OUT/pip_freeze.txt"
python -c "import sys,torch;print('python',sys.version.split()[0],'| torch',torch.__version__,'| cuda',torch.version.cuda,'|',torch.cuda.get_device_name(0))" | tee "$OUT/env.txt"

SECONDS=0
python -u "$REL/code/run_cnn.py" "$PROC" "$OUT" hapt --smoke
echo "wall seconds incl. data load: $SECONDS" | tee "$OUT/wall_seconds.txt"
cat "$OUT/cnn_smoke.json"
echo "=== DONE: outputs in $OUT ==="
