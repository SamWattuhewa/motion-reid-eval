# motion-reid-eval

Code, per-participant prediction summaries and analysis outputs for the paper

> **Choosing a protection versus estimating its risk: evaluation-regime effects in motion-sensor re-identification**
> (exploratory replication and extension; manuscript in preparation).

The study asks whether two common evaluation shortcuts change two decisions about releasing smartphone and
smartwatch motion data: which release-time protection to choose, and how much identification risk to report.

## What is here

| Path | Contents |
|---|---|
| `code/fetch_data.py` | Downloads the three public datasets, checks them against the study's archives (SHA-256) and unpacks them |
| `code/loaders.py` | Reads the three public datasets into one format (6-channel accelerometer + gyroscope segments) |
| `code/protections.py` | The 17 release-time protection settings (downsampling, magnitude only, quantisation, noise, channel subsets, summary features) |
| `code/pipeline.py` | 2.56 s windows (50% overlap), 123 handcrafted features, splits, random-forest re-identification and activity classifiers |
| `code/run_grid.py` | Main grid: every protection x attacker (raw-trained A1, retrained A2) x split (random, random-purged, held-out) + activity utility; optional per-window predictions (`--preds`) |
| `code/run_baseline.py`, `code/run_nooverlap.py` | Raw baseline and the separate non-overlapping-window control |
| `code/rank_stability.py` | Pre-specified decision rule (ranking change across regimes) |
| `code/decision_cost.py` | Decision cost of choosing under each regime, relative to the held-out reference regime |
| `code/participant_uncertainty.py` | Paired participant-cluster bootstrap (selections held fixed) |
| `code/selection_procedure_split.py` | Exploratory selection-procedure comparison on 1000 participant half-splits |
| `code/export_summaries.py`, `code/summaries.py` | Reduce window-level predictions to the per-participant tables, and read them |
| `tests/test_rank_stability.py` | Synthetic checks of the decision rule |
| `tests/test_splits.py` | Split integrity: no shared samples between training and test windows in the purged and held-out splits, every test identity enrolled, disjoint activity folds (synthetic data, and the real data when given) |
| `reproduce_analyses.sh` | One command that reruns the tests and every analysis |
| `runners/` | The exact Kaggle kernel scripts used, and `run_local.sh` with the same commands for one machine |
| `results/confirm/` | Grid CSVs for 5 seeds, every analysis output reported in the paper, and `summaries/` (below) |
| `results/overlap_control/` | Three-seed non-overlapping-window control |

## Evaluation regimes

- **Attackers.** A1: trained on raw data, applied to released data (defined only for format-preserving protections:
  downsampling, quantisation, noise). A2: retrained on the released data.
- **Splits.** `random`: windows shuffled, 70/30 per participant (windows from one recording on both sides).
  `random-purged`: as random, with training windows that share samples with a test window removed.
  `heldout`: a whole session held out (HAPT, MotionSense) or the last third of every recording with a one-window
  buffer (WISDM).
- **Reference regime:** A2 with the held-out split. It is a reference, not ground truth.
- **Utility:** activity macro-F1 on a leave-subjects-out fold (30% of participants per seed); a protection is
  eligible at limit *m* if its F1 is within *m* points of raw in every seed.

## Data

The datasets are public and are not redistributed here. `python code/fetch_data.py data/raw` downloads them,
checks each archive against the one used in the study and unpacks it as:

```
data/raw/motionsense/A_DeviceMotion_data/<activity>_<trial>/sub_<id>.csv
data/raw/ucihapt/RawData/acc_exp*_user*.txt, gyro_..., labels.txt
data/raw/wisdm/wisdm-dataset/raw/watch/{accel,gyro}/data_<id>_{accel,gyro}_watch.txt
```

| Dataset | Source | Licence |
|---|---|---|
| MotionSense | github.com/mmalekzadeh/motion-sense (`A_DeviceMotion_data`) | MIT |
| UCI HAPT (Smartphone-Based Recognition of Human Activities and Postural Transitions) | UCI Machine Learning Repository, dataset 341, doi 10.24432/C54G7M | CC BY 4.0 |
| WISDM Smartphone and Smartwatch Activity and Biometrics Dataset (watch subset) | UCI Machine Learning Repository, dataset 507, doi 10.24432/C5HK59 | CC BY 4.0 |

## Per-participant summaries

The training runs saved window-level predictions (about 671 MB uncompressed). Every analysis needs only
per-participant counts, so the repository holds those as plain CSV in `results/confirm/summaries/`
(written by `code/export_summaries.py`):

- `<dataset>_reid.csv`: condition, seed, attacker (`who`: A1 raw-trained, A2 retrained), split, participant,
  number of test windows, top-1 correct, top-5 hits, number of recording groups (subject x session x activity;
  class probabilities averaged within a group) and groups correct.
- `<dataset>_activity.csv`: activity confusion counts per test participant of each seed's leave-subjects-out fold.

Participant numbers are the datasets' own public pseudonymous identifiers. No sensor data are included.

## Two levels of reproducibility

1. **Analyses (minutes, no training).** Every number in the paper's results is recomputed from the committed grid
   CSVs and summaries:

   ```
   pip install -r requirements.txt
   sh reproduce_analyses.sh
   git status results/        # expected: no modified files
   ```

   With the package versions in `requirements.txt` the outputs are byte-identical to the committed ones (checked
   before release, from a fresh copy of the repository). `selection_procedure_split.py` and
   `participant_uncertainty.py` use the fixed seed 20261205.

2. **Models (hours, CPU).** Retraining from the raw data repeats the experiments themselves (next section). Tree
   ensembles are deterministic for fixed seeds and library versions, but the Kaggle image used for the original
   runs did not log its package versions, so retrained numbers may differ slightly from the committed grid.

## Rerun the models (hours, CPU)

```
python code/fetch_data.py data/raw
python code/loaders.py data/raw data/processed motionsense hapt wisdm_watch
python tests/test_splits.py data/processed
sh runners/run_local.sh data/processed      # writes results/rerun/, including results/rerun/summaries/
```

`run_grid.py` arguments: `<processed_dir> <out_csv> <dataset> <seeds> [--preds <dir>]`. The original runs used
Kaggle CPU kernels (`runners/kaggle_*.py`) on processed data converted with `code/export_portable.py`. Training
uses fixed seeds 0-4; the Kaggle image's package versions were not logged, so retrained numbers may differ slightly
from the committed grid.

## Status

Exploratory analysis; results are conditional on the fitted models. See the paper for the pre-specified decision
rule and its inconclusive outcome.

## Licence

Code: MIT (see `LICENSE`). Datasets: their own licences, above.
