# Phase 2 protocol (FROZEN v2)

Status: FROZEN v2, 2026-12-07. Scientific specification approved by Sam on 2026-12-07 after calibration v2, before any
real Phase 2 outcome or the Phase 1 cross-fitted statistic was computed. Revised from DRAFT v2 (2026-12-06; audit
`audits/paper-c-phase2-step-b-protocol-review-2026-12-06.md`). Frozen together with the analysis code and calibration
report listed in section 11 (SHA-256). The frozen text is identified by the private-repository commit that adds it;
a public timestamped record (protocol only) is pending Sam's decision and does not change repository visibility.
Thresholds and decision rules are not adjusted after real outcomes are inspected; any later change goes in the
deviations log. No Phase 2 run (CNN, PAMAP2, MHEALTH) starts before the record is made. Step B is specified separately
(`STEP_B_CONTROLS.md`), is descriptive and feeds no Phase 2 test.

Phase 1 (random-forest attacker; HAPT, MotionSense, WISDM; five seeds) stays as run and is labelled exploratory. Its
pre-specified ranking test was inconclusive; RQ2 and RQ3 were posed after its results.

## 1. Estimand and hypothesis

**What is and is not validated.** Phase 2 evaluates risk-based selection WITHIN candidate sets whose utility
eligibility is fixed in advance from Phase 1 (random-forest activity model, all Phase 1 activity participants). Risk
minimisation is repeated inside every split and bootstrap replicate; utility eligibility is not. Phase 2 therefore
answers a conditional question: how a protection chosen by minimising CNN-measured risk under one evaluation regime,
among externally utility-screened candidates, fares under the reference regime. It does not validate the full
utility-constrained selection procedure, and it gives no guarantee that a chosen protection keeps the utility limit
for other people (RQ3 is not re-tested; section 8).

**H1 (per core dataset d; utility margin 3 points; CNN attacker of section 4).** For participant halves S (selection)
and E (scoring), let c_naive(S) and c_ref(S) be the candidates with the lowest seed-mean window top-1 on S under
A1-random and A2-held respectively. Define, on E:
- selection excess  X = A2held_E(c_naive(S)) - A2held_E(c_ref(S))  (may be negative);
- misstatement      M = A2held_E(c_naive(S)) - A1random_E(c_naive(S))  (signed).

The targets are the MEANS of X and of signed M over random halvings (section 6). H1 holds for d if mean X < delta = 2
AND |mean M| > Delta = 5 points of window top-1. Signed misstatements of opposite sign can cancel in mean M; this is
intended (the target is the average reported-risk error of the naive procedure) and will not be replaced by a mean
absolute error after results are seen. The share of halvings with |M| > 5 is reported descriptively. The two
conditions are tested on the same replicates; this is not a statement that both hold for every halving or person.

Not tested (descriptive only): attacker-only (A2-random) and A1-held procedures; the 5-point margin; top-5 and
recording-level metrics; RQ3.

## 2. Datasets and data handling

| Dataset | Role | Channels (as coded in `loaders.py`) | Rate used | Held-out split |
|---|---|---|---|---|
| HAPT | core | waist phone acc + gyro | 50 Hz | each participant's last experiment (session and placement change) |
| MotionSense | core | pocket phone acc (total) + gyro | 50 Hz | trials 11-16 |
| WISDM watch | core | wrist watch acc + gyro | 20 Hz grid | temporal block per loader segment (last third, one-window guard) |
| PAMAP2 | additional, descriptive | hand IMU acc +-16 g + gyro, Protocol and Optional files | 100 -> 50 Hz (polyphase) before any protection | temporal block per segment, guard of section 2.1 |
| MHEALTH | additional, descriptive | right lower-arm acc + gyro | 50 Hz | temporal block per segment, guard of section 2.1 |

- 2.56 s windows, 50% overlap; protections applied to whole recordings before windowing (as Phase 1).
- Seeds 0-4. Random streams (fixed): the random split, activity fold and protection noise use Phase 1's existing
  generators unchanged (`split_random(w, seed)`, `split_lso(w, seed)`, `default_rng([seed, segment])`), so core
  released data and splits are identical to Phase 1. New streams come from `numpy.random.SeedSequence([20261206,
  seed])`, spawned in this order: (1) validation draw, (2) PyTorch initialisation and batch order.
- PAMAP2/MHEALTH participant pool (fixed now): a participant with no training or no test window under either split in
  any seed is removed before any outcome is computed; removals are reported and chance is 1/(remaining participants).
- Protection scaling stays transductive (fitted on the whole release), as Phase 1.

### 2.1 Filter support at temporal boundaries
Polyphase resampling (`scipy.signal.resample_poly`, default Kaiser filter) spreads each output sample over 10 x
max(up, down) samples at the upsampled rate, each side. Index separation of windows alone therefore does not
guarantee that training and test windows share no raw samples after P1 (and after resampling back to the native
rate, section 4). Largest time distance between an input sample and an output sample it influences, measured on
impulses at every phase (2026-12-06, scipy as used):

| Native rate | P1 target | After downsampling | After downsampling and resampling back |
|---|---|---|---|
| 20 Hz (WISDM) | 10 / 5 / 2 Hz | 0.95 / 1.95 / 4.95 s | 1.9 / 3.9 / 9.9 s |
| 50 Hz | 25 / 10 / 5 / 2 Hz | 0.38 / 0.98 / 1.98 / 4.98 s | 0.76 / 1.96 / 3.96 / 9.94 s |
| 100 Hz (PAMAP2 to 50 Hz) | 50 Hz | 0.19 s | n/a (50 Hz is the working rate) |

Rules:
- Core datasets keep Phase 1's one-window (2.56 s) guard, because only WISDM uses a temporal split and every WISDM
  candidate in the H1 eligible set (downsample 10, quantise 64 and 16, noise 0.1) stays within 2.56 s. WISDM conditions
  exceeding the guard (downsample 5 and 2) are not eligible and are reported with this caveat.
- PAMAP2 and MHEALTH (new, temporal split): guard of 4 windows (10.24 s), for all conditions and both attackers,
  covering the largest combined support (9.94 s, plus 0.19 s for the PAMAP2 rate change: 10.13 s). The guard is applied on the native grid; training windows end at
  least 10.24 s before the boundary.
- HAPT and MotionSense held-out splits separate whole recordings; filtering does not cross them.

## 3. Candidate sets (frozen) and the no-effective-protection rule

- Candidates: downsample 25, 10, 5, 2 Hz; quantise 64, 16, 4; noise 0.1, 0.25, 0.5, 1.0 (the 11 settings with a
  genuine A1 evaluation). Raw is a reference, never a candidate.
- **No-effective-protection rule.** A setting whose released arrays are identical to raw on a dataset (checked before
  training) is removed from that dataset's candidates. "No effective protection" is never a valid choice; if no
  candidate is eligible the outcome is reported as "no effective protection eligible", never as a raw release and
  never imputed. Phase 1 is not re-run under this rule.
- **Eligible sets (fixed from Phase 1 RF utility; all five seeds within the margin of raw).**

| Dataset | 3-point margin (primary) | 5-point margin (descriptive) |
|---|---|---|
| HAPT | downsample 25, 10, 5; quantise 64, 16; noise 0.1, 0.25, 0.5 (8) | all 11 |
| MotionSense | downsample 25, 10; quantise 64, 16; noise 0.1, 0.25, 0.5 (7) | all except downsample 2 (10) |
| WISDM | downsample 10; quantise 64, 16; noise 0.1 (4; downsample 25 removed as a no-op) | same 4 |

- PAMAP2/MHEALTH sets: same rule from their RF utility results, after the no-op check (descriptive use only).
- Ties (within 1e-9 on seed-mean top-1) are broken by the fixed order downsample 25, 10, 5, 2; quantise 64, 16, 4;
  noise 0.1, 0.25, 0.5, 1.0. Tie counts are reported.

## 4. CNN attacker (an additional learned-feature attack pipeline)

**Status of the model.** Adapted from CNN1 of Aquino, Costa and Costa Filho (Sensors 2022, 22(15):5644; s 4.2 and
Figure 4 checked 2026-12-06 on the publisher's page; no code published). Adapted, not reproduced: input channels,
window length, training schedule, checkpoint criterion and framework differ (table). Chosen because it is a published
1-D CNN used for both activity recognition and closed-set user identification on raw 50 Hz phone accelerometer windows.
It is described as an additional attacker; section 7 states when "higher accuracy" may be claimed.

| Item | Aquino CNN1 | Phase 2 |
|---|---|---|
| Input | 151 x 3 accelerometer | L x 6 (acc + gyro); L = 128 at 50 Hz, 51 at 20 Hz |
| Blocks | 4 x (2 conv layers, 100 maps, kernel 8, ReLU) | same; 'same' padding (PyTorch, asymmetric for even kernel) |
| Pooling | max pool 2/2 after blocks 1-3, rounding up (151 -> 76 -> 38 -> 19, Fig 4) | same (`ceil_mode=True`) |
| Head | global average pooling, dropout 0.5, softmax | same; outputs = enrolled participants |
| Loss | not stated beyond softmax classification | mean cross-entropy, no class weights, no label smoothing |
| Optimiser | Adam, defaults | Adam, lr 1e-3, betas (0.9, 0.999), no weight decay |
| Batch, epochs | 256, 300 | 256, at most 100; early stop after 15 epochs without a new best |
| Checkpoint | best validation macro-F1; validation = reported set | best validation window top-1, from training data only; ties -> earliest epoch; no refit on train + validation |
| Framework | TensorFlow 2 | PyTorch (version logged) |

**Pipeline (the attack pipelines differ from Phase 1 RF; claims are about pipelines, not architecture alone).**
- Every released recording is mapped back to the dataset's native rate and length with Phase 1's `back_to_native`
  (polyphase up, crop or pad the end by repeating the last sample) BEFORE windowing, for A1 and A2 alike. All
  conditions then share the raw window grid; the runner asserts that the (segment, start) index set of test windows is
  identical to raw for every condition, and splits are the raw splits.
- Relation to Phase 1: the A1 pipeline equals Phase 1's A1-RF input. Phase 1's A2-RF instead windows P1 data at the
  released rate; so for P1 conditions the A2 pipelines differ in representation as well as model, and for P3/P4 they
  differ in model only. RF-versus-CNN contrasts are therefore reported as contrasts between attack pipelines.
- Utility eligibility comes from the Phase 1 RF activity model on released-rate windows; it is a fixed screen, not a
  property of the CNN pipeline.
- **Validation (training data only).** 15% of each participant's training windows (at least 1 if the participant has
  at least 2 training windows; a participant with 1 training window gets none, reported). Random regimes: a random draw
  per participant (stream 1). Validation windows may share samples with training windows in the random regimes; this
  mirrors that regime's own overlap, is disclosed, and is not purged. Held-out regimes: the last 15% in time of each
  participant's training windows within each training segment, with training windows overlapping them dropped.
  Validation may lack some participants' classes; accuracy is computed over the windows present.
- **Standardisation.** Per-channel mean and SD from the fit indices (training minus validation) of the attacker's own
  training data (A1: raw; A2: released), applied unchanged to validation and test. A channel with SD below 1e-8 is
  centred only (SD set to 1).
- **Tuning budget: none.** No hyperparameter search. One engineering smoke test (HAPT raw, seed 0, A2-random, 3
  epochs) checks shapes, memory and loss decrease; it computes no test outputs.
- **Attackers.** A1: one CNN per (dataset, split regime, seed) on raw training windows, applied to every condition's
  test windows. A2: one CNN per (dataset, condition, split regime, seed) on that condition's training windows. Raw: A1
  = A2.
- **Determinism.** Seeds as section 2, `cudnn.deterministic = True`, `cudnn.benchmark = False`. GPU bit-reproducibility
  not claimed.
- **Outputs (frozen aggregations only).** Per participant, condition, regime and seed: windows, top-1 correct, top-5
  hits; recording groups (participant x session x activity, probabilities averaged) and recording-level correct.
  Training logs: epochs run, best epoch, best validation accuracy. Package versions, run dates.
- **Size.** Core 3 x 5 x (2 A1 + 22 A2) = 360 trainings; PAMAP2/MHEALTH 240 (plus their RF grid on Kaggle CPU). Run
  time not yet measured; batches sized to the Kaggle GPU quota.

## 5. Failures and completeness

- A run that errors, produces a non-finite loss or saves no checkpoint is retried at most twice with identical
  configuration and seeds; a run still failing is missing. Settings are never changed to rescue a run. A run that
  completes but learns little is reported as it is.
- **Primary completeness.** A core dataset is complete for H1 if, for every eligible candidate (3-point set) and every
  seed, both the A1-random and the A2-held CNN outputs exist. Missing A2-random, A1-held, 5-point-only or other
  descriptive cells do not affect primary completeness; they are reported as missing in the descriptive tables.
- Values are never imputed; A1 is never filled with A2.

## 6. Statistic and uncertainty (per dataset)

**Counts.** For participant i, candidate c, regime g, seed s: correct windows K[c,g,s,i] and windows N[c,g,s,i]
(N depends on the regime's test set, not on c). For participant weights w (1 = everyone once), the window-micro
accuracy of a participant set A is acc_s(A) = sum_{i in A} w_i K / sum_{i in A} w_i N, and the seed-mean
accuracy is the mean over the five seeds of acc_s (as Phase 1).

**Cross-fitted point statistic.** R = 100 random halvings (generator seed 20261206). In each halving the participants
are permuted and split into halves of sizes floor(n/2) and ceil(n/2). Each half serves once as S and once as E (two
folds); in each fold c_naive and c_ref are chosen on S (lowest seed-mean top-1 within the frozen eligible set, ties by
the fixed order) and X, M are computed on E. The point statistics are the means of X and M over the 2R folds. Selection
is inside every fold (Cawley and Talbot 2010); the statistic remains conditional on the fitted models, which saw all
participants.

**Bootstrap.** B = 1000 replicates (generator seed 20261207), all retained. Each replicate draws multiplicities w
~ Multinomial(n, 1/n) over the n participants. The distinct participants with w > 0 (U of them) are permuted and split
into halves of floor(U/2) and ceil(U/2); copies of a participant always stay together, and their multiplicity enters
as the weight w_i in every sum. The full statistic (R = 100 halvings, both folds, selection inside each fold) is
recomputed with these weights. With n >= 24 a half cannot be empty (U >= 2 with probability effectively 1; a replicate
with U < 4 would be redrawn and counted, and none is expected). Bounds are percentiles of the B replicate values.

**Decision for dataset d at component levels (a_X, a_M).** PASS if both hold:
1. the (1 - a_X) quantile of the bootstrap distribution of mean X is below 2; and
2. the (a_M/2, 1 - a_M/2) percentile interval of mean M lies entirely above +5 or entirely below -5.
Within a dataset the two parts are combined by the intersection-union principle; the per-dataset level is the larger
of the two component levels. CANDIDATE levels (revision 1, section 10): a_X = 0.0125, a_M = 0.025, giving a
per-dataset level of 0.025. These are approximate tests: percentile bounds for a statistic containing an argmin are
not exact. A bootstrap interval excluding zero is not evidence that X is below 2; only the bound matters.

**Failure categories per dataset.** COST NOT SHOWN SMALL, MISSTATEMENT NOT SHOWN LARGE, BOTH, INCOMPLETE.

## 7. Overall verdict

- **Frozen interpretation (calibration v2 criterion not met).**
  - The 2-of-3 rule below is a prespecified DESCRIPTIVE decision rule. No formal 5% error-control claim is made.
  - Bootstrap bounds are approximate, model-conditional summaries; calibration did not establish their nominal
    coverage.
  - Not meeting the rule means "the prespecified pattern was not demonstrated", not evidence that the pattern is
    absent, especially given the low simulated power (section 10, item 4).
  - Retaining R = 100 halvings is supported by the simulations tested, not guaranteed for every dataset.
- **Overall rule.** SUPPORTED if at least 2 of the 3 core datasets PASS at the per-dataset level 0.025 (section 6).
  Error argument: under the null that at most one dataset satisfies H1, at least two dataset tests are of true nulls.
  If exactly two, a SUPPORTED verdict requires at least one of them to pass falsely: probability at most 2 x 0.025 =
  0.05. If all three, it requires two false passes: the expected number of false passes is at most 0.075, so the
  probability of two or more is at most 0.0375. This holds under any dependence between datasets IF each per-dataset
  test has level at most 0.025. That premise is only approximate; whether the overall verdict may be called 5%-controlled
  is decided by the synthetic calibration of section 10, before freezing:
  - criterion met: the verdict is reported as an approximately 5%-controlled confirmatory test, with the calibration
    results cited;
  - criterion not met: no formal 5% control is claimed; "at least 2 of 3 datasets PASS" is reported as a prespecified
    descriptive decision rule, and per-dataset results as approximate bootstrap decisions.
- **NOT SUPPORTED** if fewer than 2 datasets PASS at 0.025 and this cannot change: (number passing) + (number
  incomplete) < 2. A failed confirmatory test is reported as such, with each dataset's failure category.
- **INCONCLUSIVE** if missing outcomes could change the verdict: fewer than 2 PASS, but passes plus incomplete
  datasets >= 2.
- **Descriptive decision rule (not 5%-controlled).** The number of datasets passing at a = 0.05 per dataset is also
  reported; "2 of 3 at 0.05" is a prespecified descriptive summary, not an overall confirmatory claim.
- **Attacker accuracy (descriptive).** Raw-data CNN pipeline versus RF top-1 per regime and seed. The paper may say the
  CNN pipeline had higher raw held-out top-1 than the RF on a dataset only if this holds in at least 4 of 5 seeds; this
  does not establish strength on protected data. No best-of-two or per-participant attacker choice is computed: choosing
  the attacker with scoring outcomes would use the answers.
- 5-point margin: same statistic, reported, no verdict.

## 8. Descriptive analyses (no verdict)

- Attacker-only (A2-random) and A1-held procedures: X and M as in section 6.
- Fixed-selection quantities (choice per regime, selection cost against the A2-held best, misstatement) with the Phase
  1 conditional participant bootstrap, comparable with Phase 1 tables.
- Top-5 and recording-level metric sensitivity of the top-1 choices (excess and agreement), labelled exploratory and
  conditional on the fixed selections. Phase 1 shows the choice was not stable across metrics on MotionSense; Phase 2
  makes no claim of cross-metric stability.
- RQ3 (utility feasibility) is not re-tested (utility uses the same RF activity model). The conservative half-margin
  rule remains a Phase 1 exploratory analysis.
- PAMAP2 and MHEALTH (9 and 10 participants): descriptive breadth only, not independent confirmatory evidence.
  Fixed-selection quantities with conditional participant-bootstrap intervals, for RF and CNN pipelines; no halvings,
  no verdict.

## 9. Thresholds (approved by Sam, 2026-12-06)

| Threshold | Value | Applies to |
|---|---|---|
| delta (selection excess small) | 2 points of window top-1 | upper bound of mean X |
| Delta (misstatement large) | 5 points of window top-1 | percentile interval of mean M |
| Utility margin | 3 F1 points primary; 5 descriptive | fixed eligible sets |
| Level | candidate a_X = 0.0125, a_M = 0.025 (per dataset 0.025) for the overall test; a_X = a_M = 0.05 for the descriptive count | sections 6, 7, 10 |

Both thresholds were chosen after the Phase 1 results and before any CNN outcome. delta = 2 had been fixed on
2026-12-04 as the project's practical threshold for a consequential change of choice; Delta = 5 was set on 2026-12-06.
Neither is a validated privacy boundary. The cross-fitted statistic has not been computed on Phase 1 data; it will be,
after freezing and before any CNN outcome is inspected, and reported as exploratory.

## 10. Code, synthetic checks and deviations

- Analysis code: `code/h1_crossfit.py` (statistic, bootstrap, decisions, verdict). Tests: `tests/test_h1_crossfit.py`.
- Synthetic checks required before freezing (synthetic counts only; no real outcomes):
  1. **Known values.** Scenarios in which the selections are determined by construction give mean X and mean M equal
     to their analytic values (within Monte Carlo error) and identical results for any participant order.
  2. **Ties.** Candidates tied in population risk under one regime, with the analytic X unaffected by which is chosen;
     the fixed-order rule is applied and tie counts are recorded.
  3. **Calibration v1 (done 2026-12-06; `code/h1_calibration.py`, `results/synthetic/h1_calibration.txt`).** 400
     simulated datasets per scenario, B = 1000, R = 100, 30 participants, 4 candidates. Boundary values were simulated
     estimates (1000 point runs), not analytic, and their Monte Carlo error was not reported. Cost component at a
     simulated E[mean X] = 1.998: rejection 4.0% at a = 0.025 (se 1.0) and 7.0% at 0.05 (se 1.3); misstatement at
     E[mean M] = 4.98: 2.5% and 5.5%; with heterogeneity 1.3% and 3.3%; power (X = 0, M = 10) 100%. The cost bounds were
     liberal in these scenarios; the simulations do not establish the cause. With a component rate near 4%, the
     worst-case bound of section 7 would be about 8%: an illustration from an estimated rate, not a demonstrated
     overall error rate. The v1 rule (halve the level if the excess over 1.5 x nominal exceeded Monte Carlo error) was
     not triggered, but 400 simulations cannot distinguish 4% from 2.5% reliably. v1 is superseded by v2.
  4. **Calibration v2 (specified 2026-12-06 before running; `code/h1_calibration_v2.py`).** Tests the candidate levels
     a_X = 0.0125, a_M = 0.025 with fresh generator seeds (base 20261210).
     - Generator as v1 (shared participant effect, participant x candidate x regime interaction sd_v, binomial windows),
       with dataset profiles matching the core datasets: HAPT 30 participants, 8 candidates, A1-random windows per
       participant and seed 85-124, A2-held 69-205; MotionSense 24, 7, 232-330, 160-267; WISDM 51, 4, 658-779, 704-836
       (uniform per participant, fixed across seeds and candidates).
     - True values are the expectation of the point statistic at that sample size, estimated from 20,000 point runs
       (R = 20) and reported with their standard error. Boundary scenarios are tuned by a shift parameter until the
       estimate is within 2 standard errors of the boundary; the tuned value and its standard error are reported.
     - Null scenarios (the criterion applies to every one):
       a. X near-deterministic: interaction sd 0, margins of 15 points except the reference-versus-naive A2 gap; X = 2;
          one per profile (3).
       b. X unstable: three naive candidates within 1 point under A1-random with different A2-held risks, two reference
          candidates within 0.5 point under A2-held, interaction sd 5, so the winners change across halves; X = 2; one
          per profile (3).
       c. X above the boundary: scenario b (HAPT profile) at X = 2.1 and X = 2.25 (2).
       d. M at +5 and at -5, near-deterministic selection: HAPT profile with interaction sd 3, MotionSense profile
          with interaction sd 8 (4).
       e. M unstable: three naive candidates within 0.6 point under A1-random whose misstatements differ (about 3.8
          to 5.6), tuned to E[mean M] = 5 (HAPT profile) (1).
       f. M inside the null: |M| = 4.75 (HAPT profile, sd 3) (1).
       14 null scenarios, 2000 simulated datasets each, B = 1000, R = 100.
     - **Acceptance criterion (fixed now).** For every null scenario, the one-sided 95% Clopper-Pearson upper bound
       on the PASS rejection frequency at (a_X, a_M) = (0.0125, 0.025) is at most 0.025. If every scenario meets it, the
       candidate levels are adopted and the overall verdict may be called approximately 5%-controlled (section 7).
       If any scenario fails, the levels are still adopted for reporting, no formal 5% control is claimed, and the
       2-of-3 rule is a prespecified descriptive decision rule. No further level is tried.
     - Reported only: component rejection frequencies; frequencies at the v1 levels (0.025, 0.05) for comparison;
       tie counts; power at X = 0.5, M = 8 for the HAPT and MotionSense profiles (500 datasets each).
     - **Number of halvings.** For scenarios b (HAPT) and d (M = +5, HAPT), 300 datasets each are decided with
       bootstrap R = 100 and R = 400 (same bootstrap weights). R = 100 is retained only if the one-sided 95%
       Clopper-Pearson upper bound on the share of datasets whose PASS decision differs is at most 0.02; otherwise R =
       400 is adopted for the point statistic and the bootstrap. Point-statistic differences are also reported.
     - Compute: estimated 3 CPU hours single-threaded (about 1 hour with 4 workers); Kaggle CPU kernel
       `kaggle/k-h1-calibration-v2` (synthetic data only, no inputs), not the laptop. Actual: 17,845 s on 4 workers.
     - **Result (2026-12-07; `results/synthetic/kaggle_v2/`).** Every scenario was tuned to its target within 2
       standard errors. Criterion met in 7 of 14 null scenarios, so it is NOT met. PASS rejection frequency (CP 95%
       upper bound), 2000 datasets each:
       - X = 2, near-deterministic selection: HAPT 2.75% (3.43%), MotionSense 2.60% (3.26%), WISDM 2.20% (2.82%):
         not met. The cost component, run at a_X = 0.0125, rejected at about twice its own level.
       - X = 2, unstable near-tied winners: 0.75% (1.15%), 0.15% (0.39%), 0.40% (0.72%): met. X = 2.10: 0.30%; X =
         2.25: 0.20%: met.
       - M = +5 / -5, sd 3 (HAPT): 2.35% / 2.35% (2.99% each); sd 8 (MotionSense): 2.55% / 2.10% (3.21% / 2.71%):
         not met. Point estimates are at the nominal 2.5%. Limitation of the criterion: requiring the upper bound to
         be at most nominal demands evidence of conservatism rather than checking for substantial inflation. A
         nominally calibrated test can meet it, but only with low probability. This was not recognised when the
         criterion was set; it is recorded here and the criterion is applied as fixed, not changed retrospectively.
       - M unstable: 0.05%; |M| = 4.75: 1.25% (1.74%): met.
       - In these scenarios the cost bound was liberal when selection was near-deterministic and conservative when
         winners changed across halves; the simulations do not establish the cause.
       - Power (reported only; X about 0.32, M about 8.5): PASS 36.8% (HAPT profile) and 33.8% (MotionSense profile);
         the cost component limits it (43.8% and 40.2%).
       - Number of halvings: PASS differed between R = 100 and R = 400 in 0 of 300 datasets in both checks (CP upper
         0.99%), so R = 100 is retained. Point differences: |dX| max 0.29, |dM| max 0.34.
     - **Consequence (as prespecified).** Levels a_X = 0.0125, a_M = 0.025 and R = 100 are adopted for reporting. No
       formal 5% control is claimed for the overall verdict: "at least 2 of 3 datasets PASS" is a prespecified
       descriptive decision rule (section 7, criterion-not-met branch), and per-dataset PASS is an approximate
       bootstrap decision. No further level is tried.
  5. Real outcomes (Phase 1 cross-fitted statistic, CNN results) stay unexamined until the protocol is frozen.
- Any change after freezing is logged below with date, reason and whether outcomes had been seen; results under the
  frozen version are reported first.

### Pre-freeze revisions
- Revision 1 (2026-12-06; no real outcome examined): calibration v1 found the cost component liberal (4.0% at a =
  0.025, 400 simulations). Candidate levels a_X = 0.0125 for the cost component only, a_M = 0.025 unchanged; to be
  accepted or not by the v2 criterion above. Sam chose this candidate on 2026-12-06.
- Revision 1 outcome (2026-12-07; no real outcome examined): calibration v2 criterion not met (7/14); levels adopted
  for reporting with the descriptive decision rule, as prespecified.

### Deviations log
(none)

## 11. Frozen files (SHA-256, LF line endings as stored in the repository)

| File | SHA-256 |
|---|---|
| `code/h1_crossfit.py` | 9becd3c24cb2c6817da7feb67e3717d666a2ed0a2bc6bd86fdd168bc5e6fc678 |
| `code/h1_calibration_v2.py` | 714a8e162153539650bd2aa1b7621609af0dd01e37a1e9563ce7105ae3d59b71 |
| `tests/test_h1_crossfit.py` | e6b53e4b3ef4dd371bd38862eed6a904fd4d7a8174884ac7fdf9ccfc61cafd15 |
| `results/synthetic/kaggle_v2/h1_calibration_v2.txt` | 4129fa8e9021f1164a9d6a98633cb95e768f7e680d53d7daca82634245aa42e4 |
| `results/synthetic/kaggle_v2/h1_calibration_v2.csv` | e6102b164c343e256bac1a8c4fc3f8be4e12eb453ee48c620a51e5ff541b229c |
| `results/synthetic/kaggle_v2/pip_freeze.txt` | 0be498cd31ebf3434c825850348d3ca907f80b79c01f354f8068dc018010e12e |

The calibration ran (Kaggle kernel `paper-c-h1-calibration-v2`, version 1) on `h1_crossfit.py` as it stood before the
freeze; the frozen file differs from it only in the comment on the `A_X, A_M` line. All 7 unit tests pass on the
frozen code. `STEP_B_CONTROLS.md` is not part of this freeze: Step B is descriptive and is approved separately.
