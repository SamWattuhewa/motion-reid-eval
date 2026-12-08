#!/bin/bash
#SBATCH --job-name=paperc-report
#SBATCH --partition=gpu.q
#SBATCH --gres=gpu:2g.10gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-paperc-report-%j.out
# Sanitised public copy: the run used a fixed personal Lustre path; here it is $SCIAMA_ROOT (export it, or
# pass it with sbatch --export=ALL,SCIAMA_ROOT=...). The directory layout below it is unchanged.
SCIAMA_ROOT=${SCIAMA_ROOT:?export SCIAMA_ROOT=<your personal Lustre directory>}

# Paper C: push the state of a CNN array to GitHub so Claude can check it with `git fetch`, without anyone
# connecting to SCIAMA. Submit it once, chained to the array; it runs when every shard has ended (any state):
#
#   sbatch --dependency=afterany:<ARRAY_ID> --export=ALL,ARRAY_JOB=<ARRAY_ID> job_report.slurm
#
# It can also be submitted on its own at any time (no dependency) for a progress snapshot.
# What it pushes (to results/cnn_sciama_reports/job_<ARRAY_ID>/<UTC stamp>/):
#   - sacct.txt: state, elapsed time, exit code and node of every shard;
#   - merge_report.txt, merge_exit.txt: the completeness check (identifiers, statuses and counts only);
#   - per shard: provenance, gpu, pip freeze, runner log, shard scope, fits table (validation accuracy only),
#     checks and any imported-fit provenance;
#   - merged/: the merged fits, participant and missing tables ONLY if the merge reports COMPLETE or COMPLETE WITH
#     MISSING OUTCOMES (exit 0). Claude does not open the participant tables before running code/h1_phase2.py.
# The pinned production checkout is never pulled or modified (shard resubmissions check its commit); pushing uses a
# separate shallow, sparse clone that rebases before every push. The GPU slice is only used because gpu.q is the
# partition known to accept these jobs; the job is CPU-only and takes minutes.
set -uo pipefail

ARRAY=${ARRAY_JOB:?pass --export=ALL,ARRAY_JOB=<array id>}
ROOT=$SCIAMA_ROOT/paperc
BARIN=$SCIAMA_ROOT/Barin
REL=$BARIN/projects/research-publications/C-motion-reidentification/release/motion-reid-eval
SUB=projects/research-publications/C-motion-reidentification/release/motion-reid-eval/results/cnn_sciama_reports
STAMP=$(date -u +%Y%m%dT%H%MZ)
REP=$ROOT/reports/job_$ARRAY/$STAMP
mkdir -p "$REP/shards"

module load git/2.48.0 miniconda/25.7.0
source activate $SCIAMA_ROOT/envs/paperc

{ echo "report job ${SLURM_JOB_ID:-manual} for array $ARRAY at $STAMP"
  echo "pinned checkout $(git -C "$BARIN" rev-parse HEAD)"; } > "$REP/README.txt"
sacct -j "$ARRAY" --format=JobID%22,State,Elapsed,ExitCode,NodeList -P > "$REP/sacct.txt" 2>&1
sacct -j "$ARRAY" -X --format=State -n -P 2>/dev/null | sort | uniq -c > "$REP/sacct_summary.txt"

python "$REL/code/merge_cnn_shards.py" "$ROOT/results/cnn-full" "$ROOT/results/cnn-merged" > "$REP/merge_stdout.txt" 2>&1
echo $? > "$REP/merge_exit.txt"
cp "$ROOT/results/cnn-merged/merge_report.txt" "$REP/" 2>/dev/null

for d in "$ROOT"/results/cnn-full/*/seed*_*; do
  [ -d "$d" ] || continue
  t="$REP/shards/$(basename "$(dirname "$d")")/$(basename "$d")"
  mkdir -p "$t"
  cp "$d"/provenance.txt "$d"/gpu-*.txt "$d"/pip-freeze-*.txt "$d"/runner-*.log "$d"/shard_scope.json \
     "$d"/cnn_*_fits.csv "$d"/cnn_*_checks.json "$d"/imported_fit_provenance.json "$t"/ 2>/dev/null
done
if [ "$(cat "$REP/merge_exit.txt")" = "0" ]; then
  mkdir -p "$REP/merged" && cp "$ROOT"/results/cnn-merged/* "$REP/merged/"
fi

PUB=$ROOT/report-clone
if [ ! -d "$PUB/.git" ]; then
  git clone -q --depth 1 --filter=blob:none --sparse --branch v1 "$(git -C "$BARIN" remote get-url origin)" "$PUB" \
    && git -C "$PUB" sparse-checkout set "$SUB"
fi
git -C "$PUB" pull -q --rebase origin v1
DEST="$PUB/$SUB/job_$ARRAY/$STAMP"
mkdir -p "$DEST" && cp -r "$REP"/. "$DEST"/
git -C "$PUB" add "$SUB/job_$ARRAY/$STAMP"
git -C "$PUB" -c user.name="SCIAMA" -c user.email="report-job@localhost" commit -q \
  -m "research-publications: Paper C CNN array $ARRAY report $STAMP (merge exit $(cat "$REP/merge_exit.txt"))"
for i in 1 2 3; do
  git -C "$PUB" pull -q --rebase origin v1 && git -C "$PUB" push -q origin HEAD:v1 && { echo "pushed"; exit 0; }
  sleep 30
done
echo "PUSH FAILED: report kept at $REP; from the login node: cd $PUB && git pull --rebase origin v1 && git push origin HEAD:v1"
exit 1
