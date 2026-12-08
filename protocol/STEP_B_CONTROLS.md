# Step B: controls (SPECIFICATION v2 for approval; no run started)

Status: DRAFT v2, 2026-12-06, revised after Sam's review and the audit
`audits/paper-c-phase2-step-b-protocol-review-2026-12-06.md`. Sam supports the questions; this revision fixes the
design and the compute count (305 RF fits) for approval before the runner is written or run. All three controls are
descriptive: no pass/fail criterion, no input to the Phase 2 test. Random forest only (`pipeline.rf`, 300 trees, the
Phase 1 123 features), core datasets (HAPT, MotionSense, WISDM watch), seeds 0-4, Kaggle CPU. B1 and B2 use raw data;
B3 retrains protected conditions. Uncertainty everywhere is a paired participant-cluster bootstrap (B = 2000),
conditional on the fitted models.

## B1. Size-matched control for the purged split (issue 8)

Question: how much of the random-to-purged drop in raw re-identification is training size, and how much remains at
matched size and stratum mix?

- Test windows: exactly the Phase 1 random-split test windows (`split_random(w, seed)`).
- Arms, all raw, RF `random_state = seed` in every arm (paired within seed):
  1. **Full**: the random-split training windows.
  2. **Purged**: `purge_overlap(w, tr, te)`.
  3. **Size-matched subsample**, draws k = 0, 1, 2 (`default_rng(10_000 * seed + k)`): in every stratum (participant x
     activity), exactly the purged count drawn without replacement from the full training windows of that stratum.
- **Participant-pool preflight (before any fit).** For each dataset, list participants with zero purged training
  windows in any seed. If there are any, they are removed from all arms and all seeds for that dataset (training and
  test), the shared pool and the new chance level are reported, and the removal is recorded before any accuracy is
  computed. The closed-set task is never changed silently between arms.
- Fits: (full + purged) 2 x 5 x 3 = 30, subsamples 3 x 5 x 3 = 45: **75**.
- Outcomes: window top-1, top-5, recording-level, per-participant counts (Phase 1 summary format); training windows
  per arm and stratum; test recording groups.
- Reporting: full minus subsample (size and subsampling effect); subsample minus purged (overlap removal plus any
  temporal-proximity and distribution difference at matched size and mix; not a pure overlap effect). Draws averaged
  within seed, between-draw range reported. Says nothing about overlap effects on protected-condition rankings.

## B2. Within-session temporal-block control (issue 6)

Question: on HAPT and MotionSense, how large is the random-versus-temporal-block drop when the split, like WISDM's,
stays within recordings?

- **Common pool, fixed before both splits:**
  - HAPT: each participant's lowest-numbered experiment only. The dataset description (Anguita et al. 2013, s 2,
    checked 2026-12-03) says the phone was on the belt in the first trial and placed by the participant in the second;
    that the lowest experiment id is the first trial is an assumption, stated as such.
  - MotionSense: all trials.
  - Loader segments are the units: HAPT segments are activity bouts within an experiment; MotionSense segments are
    whole trials (one activity each). The temporal boundary is per segment, as for WISDM.
  - Windows are made once on this pool; participants lacking a training or a test window under the temporal rule are
    listed and removed from the pool before either split is drawn (closed set).
- **Arms on the same pool, raw data:**
  - **Temporal block**: the segment-based temporal rule called directly (a new `pipeline.split_temporal`, the code of
    the current temporal branch, because `split_heldout` dispatches HAPT and MotionSense to their session rules):
    windows starting at or after two-thirds of the segment are test; training windows end at least one window before
    that point; windows crossing it are dropped. Deterministic.
  - **Random**: `split_random(w_pool, seed)`, 70/30 per participant.
- Fits: 2 datasets x 2 arms x 5 seeds = **20**.
- Checks before any accuracy is read:
  - Temporal arm only: zero shared samples between training and test windows (`check_no_overlap` = 0), and within every
    segment every training window ends before every test window starts.
  - Random arm: overlap is intended; it is measured and reported (share of test windows sharing samples with a
    training window).
  - Both arms: activity coverage per participant (activities and windows on each side); segments too short to give
    windows on both sides are counted.
- Outcomes: top-1, top-5, recording-level; random minus temporal on the same pool, paired by seed, with bootstrap
  intervals. Shown beside, not differenced against, the Phase 1 session-separated results (different data).
- Limits stated in advance: not a clean random / temporal / session decomposition (test windows, activity coverage and
  training size differ); the HAPT pool fixes one placement; a same-placement session-separated HAPT split is impossible.

## B3. Training-only versus transductive protection scaling (issue 10)

Question: does fitting the scale of the scale-dependent protections on training data only change risk under the
reference regime, or the risk-minimising candidate within the fixed Phase 1 eligible set?

- Conditions: quantise 64, 16, 4; noise 0.1, 0.25, 0.5, 1.0 (the protections that use the scale). Regime A2-held.
  Raw is unaffected and not refitted.
- **Two arms in the same environment** (isolates scaling from software or environment changes):
  1. **Transductive**: `fit_scale` on the whole release (Phase 1 setting), refitted here.
  2. **Training-only**: `fit_scale` on the samples inside the held-out split's training windows only: HAPT and
     MotionSense, the samples of the non-test sessions' windows; WISDM, the samples covered by training windows (not
     the full pre-boundary prefix, which includes the guard region).
  - Both scales are applied to the whole release; noise draws use Phase 1's generators (`default_rng([seed,
    segment])`), so the arms differ only in the scale.
- Fits: 7 conditions x 5 seeds x 3 datasets x 2 arms = **210**.
- Check: the refitted transductive arm is compared with the Phase 1 per-participant summaries; agreement (or the size
  of differences) is reported as an environment check, not used to choose an arm.
- Outcomes: A2-held top-1, top-5, recording-level per condition; training-only minus transductive, paired by seed, with
  bootstrap intervals; and the risk-minimising candidate within the fixed Phase 1 eligible set under each arm.
  Utility is not recomputed, so this is a fixed-set risk sensitivity, not a newly validated utility-constrained choice.

## Common

- **Total: 305 RF fits** (B1 75, B2 20, B3 210), Kaggle CPU; run time not measured.
- Feature caches keyed by dataset, pool, split arm, seed, condition, scaling arm and preprocessing version, never by
  dataset/seed/condition alone.
- Data fetched by `fetch_data.py` with SHA-256 checks; `pip freeze` and run dates saved with the outputs.
- Runner (after approval): `runners/run_step_b.py`. Local unit tests on synthetic data only: stratified size-matching
  (equal counts per stratum), participant-pool preflight, temporal-arm overlap and chronology checks, training-support
  scale fit, cache-key uniqueness. No training on the laptop.
- Failed fits: retried at most twice with identical settings; still failing means missing and reported, never replaced.
- Outputs: `results/step_b/` (per-participant CSV summaries) and a text report from `code/step_b_report.py`.

## Implementation (2026-12-07; no fit run)

- Runner `code/run_step_b.py`; `pipeline.split_temporal` added (the temporal branch of `split_heldout`, which now
  calls it; Phase 1 behaviour unchanged, `tests/test_splits.py` passes).
- Tests `tests/test_step_b.py` (synthetic only; the classifier is replaced by a stub, so nothing is trained):
  size-matching per stratum, participant-pool preflight, temporal overlap and chronology checks (including detection of
  a planted violation), HAPT pool by numeric experiment order, B2 closed set, training-support scale against a
  brute-force computation, cache-key uniqueness and completeness, per-participant counts, end-to-end B1/B2/B3 with
  resume, and a failing fit retried twice then recorded as failed. All pass.
- Pre-fit checks on the real data (window and participant counts only, no fit, no accuracy):
  - B1 preflight: no participant without purged training windows in any seed (pools 30, 24, 51; nothing removed).
  - B2: HAPT pool 432 segments, MotionSense 360; no participant removed; temporal arm 0 overlapping windows and 0
    chronology violations; segments without windows on both sides: HAPT 19, MotionSense 2. Temporal train/test
    windows: HAPT 2465/1128, MotionSense 13463/6646.
  - B3 training-only support: HAPT 372,224 of 748,406 samples, MotionSense 1,074,880 of 1,412,865, WISDM 2,123,761 of
    3,265,189.
- Kaggle CPU bundles (private, built, NOT pushed): `kaggle/k-stepb-hapt-ms` (B1, B2, B3 on HAPT and MotionSense, 210
  fits), `k-stepb-wisdm-b1` (25), `k-stepb-wisdm-b3a` (seeds 0-2, 42), `k-stepb-wisdm-b3b` (seeds 3-4, 28): 305 fits.
  Each records input SHA-256 and pip freeze. Running needs Sam's approval of this specification.

## Results (2026-12-07; descriptive, no pass/fail)

All 305 fits ran on Kaggle CPU (four kernels; 153 s to 13,777 s per control), status ok, no retries. Outputs in
`results/step_b/` with input SHA-256, pip freeze and run logs; report `results/step_b_report.txt` from
`code/step_b_report.py` (bootstrap B = 2000, seed 20261208). Environment checks: B1 full and purged arms and the B3
transductive arm reproduce the Phase 1 per-participant top-1 counts exactly in every row.

- **B1** (top-1, percentage points, 95% bootstrap interval): full minus size-matched / size-matched minus purged:
  HAPT +5.5 [4.6, 6.5] / +6.7 [5.8, 7.6]; MotionSense +1.6 [1.3, 1.9] / +1.8 [1.4, 2.2]; WISDM +4.9 [4.4, 5.4] /
  +3.7 [3.2, 4.1]. Roughly half the random-to-purged drop is training size; the rest remains at matched size and
  stratum mix (overlap removal plus proximity and distribution differences, not a pure overlap effect).
- **B2** (same pool, random minus temporal block, top-1): HAPT +8.0 [5.6, 10.7] (95.9 vs 87.9), MotionSense +7.6
  [4.6, 10.6] (97.4 vs 89.7). Temporal-block accuracy stays far above the Phase 1 session-separated raw accuracy
  (30.4 and 53.1, different data, not differenced): within-recording temporal separation removes a modest part of the
  random-split advantage; most of the gap to session separation is not explained by it.
- **B3** (A2-held top-1, training-only minus transductive): 21 condition-dataset differences, all within 1.7 points;
  the largest is MotionSense quantise 16, -1.7 [-4.2, +0.2]. The risk-minimising candidate in the fixed 3-point
  eligible set is unchanged on every dataset (HAPT and MotionSense noise 0.5, WISDM quantise 16). Fixed-set risk
  sensitivity only; utility not recomputed.
