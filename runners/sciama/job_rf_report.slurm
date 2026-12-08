#!/bin/bash
#SBATCH --job-name=paperc-rf-report
#SBATCH --partition=gpu.q
#SBATCH --gres=gpu:2g.10gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-paperc-rf-report-%j.out
# Sanitised public copy: the run used a fixed personal Lustre path; here it is $SCIAMA_ROOT (export it, or
# pass it with sbatch --export=ALL,SCIAMA_ROOT=...). The directory layout below it is unchanged.
SCIAMA_ROOT=${SCIAMA_ROOT:?export SCIAMA_ROOT=<your personal Lustre directory>}

# Paper C: push the state of the PAMAP2/MHEALTH RF grid array to GitHub (standing rule: every SCIAMA job reports
# itself). Chained to the array with --dependency=afterany:<id>; can also be submitted alone for a snapshot.
# Pushes to release/motion-reid-eval/results/rf_extra_sciama_reports/job_<id>/<UTC stamp>/:
#   sacct.txt, sacct_summary.txt, completeness.txt (rows per dataset and seed; 84 expected = 12 conditions x 7),
#   grids/ (grid CSVs, participant-pool records, provenance, pip freeze, runner logs) and summaries/
#   (<ds>_reid.csv and <ds>_activity.csv per-participant counts from export_summaries.py). Window-level predictions stay
#   on Lustre. Uses the RF code clone ($ROOT/code-rf) and a separate sparse push clone; the pinned CNN checkout is
#   never touched.
set -uo pipefail

ARRAY=${ARRAY_JOB:?pass --export=ALL,ARRAY_JOB=<array id>}
ROOT=$SCIAMA_ROOT/paperc
RF=$ROOT/results/rf-extra
REL=$ROOT/code-rf/projects/research-publications/C-motion-reidentification/release/motion-reid-eval
SUB=projects/research-publications/C-motion-reidentification/release/motion-reid-eval/results/rf_extra_sciama_reports
STAMP=$(date -u +%Y%m%dT%H%MZ)
REP=$ROOT/reports/rf_job_$ARRAY/$STAMP
mkdir -p "$REP/grids" "$REP/summaries"

module load git/2.48.0 miniconda/25.7.0
source activate $SCIAMA_ROOT/envs/paperc

{ echo "report job ${SLURM_JOB_ID:-manual} for RF array $ARRAY at $STAMP"
  echo "RF code clone $(git -C "$REL" rev-parse HEAD)"; } > "$REP/README.txt"
sacct -j "$ARRAY" --format=JobID%22,State,Elapsed,ExitCode,NodeList,MaxRSS -P > "$REP/sacct.txt" 2>&1
sacct -j "$ARRAY" -X --format=State -n -P 2>/dev/null | sort | uniq -c > "$REP/sacct_summary.txt"

python - "$RF" > "$REP/completeness.txt" 2>&1 <<'EOF'
import sys, glob, pandas as pd
from pathlib import Path
rf = Path(sys.argv[1]); ok = True
for ds in ("pamap2", "mhealth"):
    for s in range(5):
        f = rf / ds / f"grid_s{s}.csv"
        n = len(pd.read_csv(f).drop_duplicates(["condition", "seed", "split", "who"])) if f.exists() else 0
        ok &= n == 84
        print(f"{ds} seed {s}: {n}/84 rows {'COMPLETE' if n == 84 else 'INCOMPLETE'}")
print("ALL COMPLETE" if ok else "INCOMPLETE")
EOF
for ds in pamap2 mhealth; do
  [ -d "$RF/$ds" ] && mkdir -p "$REP/grids/$ds" && cp "$RF/$ds"/*.csv "$RF/$ds"/*.json "$RF/$ds"/*.txt "$RF/$ds"/*.log \
    "$REP/grids/$ds/" 2>/dev/null
done
python "$REL/code/export_summaries.py" "$RF/preds" "$REP/summaries" pamap2,mhealth > "$REP/summaries/export.log" 2>&1

PUB=$ROOT/report-clone-rf   # not the CNN report's clone: that job's sparse set was fixed when it was submitted
BARIN=$SCIAMA_ROOT/Barin
if [ ! -d "$PUB/.git" ]; then
  git clone -q --depth 1 --filter=blob:none --sparse --branch v1 "$(git -C "$BARIN" remote get-url origin)" "$PUB" \
    && git -C "$PUB" sparse-checkout set "$SUB"
fi
git -C "$PUB" pull -q --rebase origin v1
DEST="$PUB/$SUB/job_$ARRAY/$STAMP"
mkdir -p "$DEST" && cp -r "$REP"/. "$DEST"/
git -C "$PUB" add "$SUB/job_$ARRAY/$STAMP"
git -C "$PUB" -c user.name="SCIAMA" -c user.email="report-job@localhost" commit -q \
  -m "research-publications: Paper C PAMAP2/MHEALTH RF array $ARRAY report $STAMP ($(tail -1 "$REP/completeness.txt"))"
for i in 1 2 3; do
  git -C "$PUB" pull -q --rebase origin v1 && git -C "$PUB" push -q origin HEAD:v1 && { echo "pushed"; exit 0; }
  sleep 30
done
echo "PUSH FAILED: report kept at $REP; from the login node: cd $PUB && git pull --rebase origin v1 && git push origin HEAD:v1"
exit 1
