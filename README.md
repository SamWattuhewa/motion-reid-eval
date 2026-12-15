# motion-reid-eval

Code, run scripts, per-participant prediction summaries and analysis outputs for the paper

> **How Evaluation Splits Affect Re-identification Risk Estimates for Protected Wearable Motion Data**
> (manuscript; working title until 2026-12-08: "Choosing a protection versus estimating its risk: evaluation-regime
> effects in motion-sensor re-identification").

The study asks whether two common evaluation shortcuts change two decisions about releasing smartphone and
smartwatch motion data: which release-time protection to choose, and how much identification risk to report.
It has three parts:

- **Phase 1 (exploratory).** A random-forest attacker on three core datasets, five seeds.
- **Step B (descriptive controls).** Training-set size, purging and split construction.
- **Phase 2 (prespecified).** A CNN attacker, run under a protocol frozen before any CNN outcome existed.
  PAMAP2 and MHEALTH were added for descriptive breadth.

## What is here

### Phase 1

| Path | Contents |
|---|---|
| `code/fetch_data.py` | Downloads the five public datasets, checks them against the study's archives (SHA-256) and unpacks them |
| `code/loaders.py` | Reads the datasets into one format (6-channel accelerometer + gyroscope segments) |
| `code/protections.py` | The release-time protection settings (downsampling, magnitude only, quantisation, noise, channel subsets, summary features) |
| `code/pipeline.py` | 2.56 s windows (50% overlap), 123 handcrafted features, splits, random-forest re-identification and activity classifiers |
| `code/run_grid.py` | Main grid: every protection x attacker (raw-trained A1, retrained A2) x split (random, random-purged, held-out) + activity utility; optional per-window predictions (`--preds`). For PAMAP2/MHEALTH it runs raw + the 11 Phase 2 candidates with the protocol's resampling, 4-window guard and participant pool |
| `code/run_baseline.py`, `code/run_nooverlap.py` | Raw baseline and the separate non-overlapping-window control |
| `code/rank_stability.py` | Pre-specified Phase 1 decision rule (ranking change across regimes) |
| `code/decision_cost.py` | Decision cost of choosing under each regime, relative to the held-out reference regime |
| `code/participant_uncertainty.py` | Paired participant-cluster bootstrap (selections held fixed) |
| `code/selection_procedure_split.py` | Exploratory selection-procedure comparison on 1000 participant half-splits |
| `code/absolute_risk.py` | Absolute identification risk (top-1, top-5, recording-group) and utility per protection and regime |
| `code/selection_feasibility.py` | Utility feasibility, violation magnitude, joint success and retrospective regret on the half-splits |
| `code/exclusions_participants.py` | Participant counts, and a check of the splits excluded as utility-undetermined |
| `code/metric_sensitivity.py` | Top-5 and recording-level excess of the top-1 choices; equivalent protection settings |
| `code/figure_privacy_utility.py` | Privacy-utility figure (`results/confirm/privacy_utility.pdf`) |
| `code/export_summaries.py`, `code/summaries.py` | Reduce window-level predictions to the per-participant tables, and read them |

### Step B controls

| Path | Contents |
|---|---|
| `code/run_step_b.py`, `code/step_b_report.py` | Step B controls (B1 size-matched and purged training, B2 temporal-block split, B3 training-only scaling) and their report (`results/step_b_report.txt`) |
| `protocol/STEP_B_CONTROLS.md` | Specification of the controls and their results |

### Phase 2

| Path | Contents |
|---|---|
| `protocol/PHASE2_PROTOCOL.md` | Frozen Phase 2 protocol (commit 3d25a50; SHA-256 in `protocol/FREEZE_RECORD.md`) |
| `protocol/PHASE2_EXECUTION_NOTES.md` | How the frozen protocol was executed (training count, retained timing fit, restarts, platform), recorded before outcomes were seen |
| `code/h1_crossfit.py`, `code/h1_calibration_v2.py` | Frozen H1 statistic and decision rule, and its calibration on synthetic data |
| `code/h1_phase1_exploratory.py` | The H1 statistic computed on Phase 1 random-forest outputs (exploratory, not a test) |
| `code/run_cnn.py` | CNN attacker runner (Aquino-adapted 1D CNN; A1 and A2; random and held-out regimes) |
| `code/import_cnn_fit.py`, `code/merge_cnn_shards.py` | Import of the retained timing fit, and merging of the 50 shards with a completeness check |
| `code/h1_phase2.py` | The prespecified H1 analysis on the merged CNN results |
| `code/phase2_descriptive.py` | Descriptive Phase 2 analyses (raw CNN vs RF, fixed-selection costs and misstatements, cross-fitted values without decision, metric sensitivity) |
| `code/extra_eligible.py` | PAMAP2/MHEALTH eligible sets from their RF utility |
| `runners/sciama/` | SLURM scripts used on the SCIAMA cluster (smoke, timing, CNN array, RF grid, and the report jobs that pushed each run's state) |

### Tests, runners and results

| Path | Contents |
|---|---|
| `tests/` | Synthetic tests of every decision rule and analysis; split-integrity tests (`test_splits.py`) |
| `reproduce_analyses.sh` | One command that reruns the tests and every analysis |
| `runners/` | Kaggle kernel scripts for Phase 1, `run_local.sh` with the same commands for one machine, and `sciama/` |
| `results/confirm/` | Phase 1 grid CSVs for 5 seeds, every Phase 1 output and `summaries/` (below) |
| `results/step_b/` | Step B per-participant outputs, with the code each kernel ran |
| `results/phase2/` | Phase 2 merged per-participant tables, PAMAP2/MHEALTH RF grids and summaries, and analysis outputs |
| `results/cnn_*_sciama/` | Provenance of the SCIAMA smoke and timing jobs |
| `results/cnn_sciama_reports/`, `results/rf_extra_sciama_reports/` | Reports pushed by the SCIAMA report jobs for the CNN array and the PAMAP2/MHEALTH RF array: job states, merge completeness, per-shard logs and provenance (sanitised: personal cluster paths replaced by `<lustre>/`, see `SANITISED.md`) |
| `results/overlap_control/` | Three-seed non-overlapping-window control |

## Evaluation regimes

- **Attackers.**
  - A1 is trained on raw data and applied to released data. It is defined only for format-preserving protections:
    downsampling, quantisation and noise.
  - A2 is retrained on the released data.
- **Splits.**
  - `random`: windows shuffled, 70/30 per participant, so windows from one recording fall on both sides.
  - `random-purged`: as random, with training windows that share samples with a test window removed.
  - `heldout`: a whole session held out (HAPT, MotionSense), or the last third of every recording with a guard
    buffer. The guard is one window for WISDM and four windows (10.24 s) for PAMAP2/MHEALTH, covering filter
    support.
- **Reference regime.** A2 with the held-out split. It is a reference, not ground truth.
- **Utility.** Activity macro-F1 on a leave-subjects-out fold (30% of participants per seed). A protection is
  eligible at margin *m* if its F1 is within *m* points of raw in every seed.

## Data

The datasets are public and are not redistributed here. `python code/fetch_data.py data/raw` downloads them,
checks each archive against the one used in the study and unpacks it as:

```
data/raw/motionsense/A_DeviceMotion_data/<activity>_<trial>/sub_<id>.csv
data/raw/ucihapt/RawData/acc_exp*_user*.txt, gyro_..., labels.txt
data/raw/wisdm/wisdm-dataset/raw/watch/{accel,gyro}/data_<id>_{accel,gyro}_watch.txt
data/raw/pamap2/PAMAP2_Dataset/{Protocol,Optional}/subject<id>.dat
data/raw/mhealth/MHEALTHDATASET/mHealth_subject<id>.log
```

| Dataset | Source | Licence |
|---|---|---|
| MotionSense | github.com/mmalekzadeh/motion-sense (`A_DeviceMotion_data`) | MIT |
| UCI HAPT (Smartphone-Based Recognition of Human Activities and Postural Transitions) | UCI Machine Learning Repository, dataset 341, doi 10.24432/C54G7M | CC BY 4.0 |
| WISDM Smartphone and Smartwatch Activity and Biometrics Dataset (watch subset) | UCI Machine Learning Repository, dataset 507, doi 10.24432/C5HK59 | CC BY 4.0 |
| PAMAP2 Physical Activity Monitoring (hand IMU; Phase 2, descriptive) | UCI Machine Learning Repository, dataset 231, doi 10.24432/C5NW2H | CC BY 4.0 |
| MHEALTH (right lower-arm sensor; Phase 2, descriptive) | UCI Machine Learning Repository, dataset 319, doi 10.24432/C5TW22 | CC BY 4.0 |

## Per-participant summaries

The training runs saved window-level predictions. Every analysis needs only per-participant counts, so the
repository holds those as plain CSV, written by `code/export_summaries.py` or by the CNN runner:

- **`<dataset>_reid.csv`** (CNN: `cnn_<dataset>_participants.csv`), one row per participant and run, with:
  - condition, seed, attacker (`who`: A1 raw-trained, A2 retrained), split or regime, participant;
  - number of test windows, top-1 correct, top-5 hits;
  - number of recording groups (subject x session x activity; class probabilities averaged within a group) and
    groups correct.
- **`<dataset>_activity.csv`**: activity confusion counts per test participant of each seed's leave-subjects-out
  fold.

Participant numbers are the datasets' own public pseudonymous identifiers. No sensor data are included.

## Two levels of reproducibility

1. **Analyses (minutes, no training).** Every number in the paper's results is recomputed from the committed grid
   CSVs and summaries:

   ```
   pip install -r requirements.txt
   sh reproduce_analyses.sh
   git status results/        # expected: no modified files
   ```

   With the package versions in `requirements.txt` (checked with Python 3.14 on a fresh copy of the repository), the
   text and CSV outputs are identical to the committed ones. The figure renders identically, but its PDF bytes differ
   in embedded metadata such as the creation date. Bootstrap analyses use fixed seeds. The values in the paper's
   tables were transcribed from these outputs.

2. **Models (hours).** Retraining from the raw data repeats the experiments themselves (next section). Phase 1
   random forests ran on Kaggle CPU kernels whose package versions were not logged, so retrained numbers may
   differ slightly. Every Phase 2 job recorded its commit, node, GPU and package versions (`pip freeze`).

## Rerun the models

Phase 1 (CPU):

```
python code/fetch_data.py data/raw
python code/loaders.py data/raw data/processed motionsense hapt wisdm_watch
python tests/test_splits.py data/processed
sh runners/run_local.sh data/processed      # writes results/rerun/, including results/rerun/summaries/
```

`run_grid.py` arguments are `<processed_dir> <out_csv> <dataset> <seeds> [--preds <dir>]`.

- The Phase 1 runs used Kaggle CPU kernels (`runners/kaggle_*.py`) on processed data converted with
  `code/export_portable.py`.
- **Phase 2** ran on the University of Portsmouth SCIAMA cluster with the scripts in `runners/sciama/`:
  - the CNN as a 50-shard SLURM array on MIG GPU slices (590 trainings);
  - the PAMAP2/MHEALTH random-forest grid as a 10-task array.
- The SLURM scripts assume the cluster's directory layout. The same steps on any machine (a GPU is strongly
  recommended for the CNN; the recorded environment was Python 3.11 with torch 2.15.0, and each shard's full
  `pip freeze` is in `results/cnn_sciama_reports/`):

  ```
  pip install -r requirements.txt torch
  python code/fetch_data.py data/raw
  python code/loaders.py data/raw data/processed hapt motionsense wisdm_watch pamap2 mhealth

  # CNN: one run per dataset, seed and regime (the 50 shards)
  for ds in hapt motionsense wisdm_watch pamap2 mhealth; do
    for s in 0 1 2 3 4; do
      for r in random heldout; do
        python code/run_cnn.py data/processed results/rerun/cnn-full/$ds/seed${s}_$r $ds $s --regimes $r
      done
    done
  done
  python code/merge_cnn_shards.py results/rerun/cnn-full results/rerun/cnn-merged

  # PAMAP2/MHEALTH random-forest grid, summaries and eligible sets
  for ds in pamap2 mhealth; do
    for s in 0 1 2 3 4; do
      python code/run_grid.py data/processed results/rerun/rf-extra/$ds/grid_s$s.csv $ds $s, \
        --preds results/rerun/rf-extra/preds
    done
  done
  python code/export_summaries.py results/rerun/rf-extra/preds results/rerun/rf-extra pamap2,mhealth
  python code/extra_eligible.py results/rerun/rf-extra results/rerun/rf-extra/*/grid_s*.csv \
    --checks results/rerun/cnn-full/pamap2/*/cnn_pamap2_checks.json results/rerun/cnn-full/mhealth/*/cnn_mhealth_checks.json

  # Phase 2 analyses
  python code/h1_phase2.py results/rerun/cnn-merged results/rerun/h1_phase2.txt
  python code/phase2_descriptive.py results/rerun/cnn-merged --rf-extra results/rerun/rf-extra \
    --out results/rerun/phase2_descriptive.txt
  ```

  Retrained numbers can differ slightly from the published ones (GPU nondeterminism, library versions). One
  published fit (WISDM, A2, quantise 16, random regime, seed 0) came from a separate timing job and was imported
  into its shard (`code/import_cnn_fit.py`, `protocol/PHASE2_EXECUTION_NOTES.md`); a full rerun simply trains it.

## Status

Phase 1 is exploratory. Phase 2 follows the frozen protocol; see the paper for its prespecified rule and outcome.

## Licence

Code: MIT (see `LICENSE`), copyright (c) 2026 University of Portsmouth. Datasets: their own licences, above.
