# Phase 2 execution notes (Step C CNN run)

Clarifications recorded alongside the frozen protocol (PHASE2_PROTOCOL.md, FROZEN v2, public commit 3d25a50). They
change no frozen model, analysis or decision setting, and PHASE2_PROTOCOL.md itself is not edited (its SHA-256 is
published). All were written before any production CNN test outcome was inspected.

1. **Training count: 590, not 600.** Section 4's size line counts 2 A1 + 22 A2 per core dataset and seed (360) plus
   240 for PAMAP2/MHEALTH. Section 3 removes WISDM downsample 25 as a no-op (identical to raw at WISDM's native 20 Hz),
   so WISDM has 10 A2 trainings per seed and regime, not 11: 10 fewer, 590 in all (HAPT, MotionSense, PAMAP2, MHEALTH
   120 each; WISDM 110). The runner's no-op check found no other no-op on any of the five datasets.
2. **Retained timing fit.** SCIAMA job 3613132 trained one production configuration (WISDM, A2, quantise 16, random
   regime, seed 0) with the frozen settings, from staged source whose SHA-256 values equal the code later committed at
   e063d9cb, on the production data (wisdm_watch.npz SHA-256 cd8364fb...) and in the production environment. Decision
   fixed before any production outcome: that fit is RETAINED as the production fit for its key and is not retrained;
   it is never replaced or chosen on accuracy. code/import_cnn_fit.py copies it into its production shard only after
   checking scope, a single ok row, participant window totals, the data hash, the pip freeze and code identity, and
   records the provenance; the merge report lists it. Code identity: the staged files the timing job executed still
   have their manifest SHA-256, and each equals the committed file once line endings are normalised. The staging
   copies of run_cnn.py and test_cnn.py had Windows (CRLF) endings, the committed files LF; the first import attempt
   compared raw bytes and refused (2026-12-07), and no job ran. Verified on the real staged source: pipeline,
   protections, loaders and run_grid byte-identical; run_cnn identical apart from line endings. Its test outcomes were not inspected.
3. **Failures and restarts.** Interrupted shards are resubmitted. Every recorded fit, including terminal failures
   after the frozen 1 + 2 attempts, is skipped on restart, so the retry budget is never reset; an interrupted,
   unrecorded fit restarts from epoch 1 (no partial checkpoint). Terminal failures are missing outcomes, reported and
   handled by the protocol's missing-data rule; the merge distinguishes COMPLETE, COMPLETE WITH MISSING OUTCOMES and
   INCOMPLETE.
4. **Compute platform.** All 590 trainings run on SCIAMA (MIG 2g.10gb slices of A100-PCIE-40GB; Python 3.11.18, torch
   2.15.0+cu132), one environment for the whole run; each shard records commit, node, GPU, pip freeze and wall time.
   The ~13.5 GPU-h figure is a planning estimate from one timing fit, not an upper bound. If results are published,
   SCIAMA is acknowledged with its prescribed wording.
5. **PAMAP2/MHEALTH RF grid (recorded 2026-12-07, before any PAMAP2/MHEALTH outcome).** Section 4 planned this grid on
   Kaggle CPU; it runs on SCIAMA (`sciama/job_rf_extra.slurm`, 10 tasks: 2 datasets x 5 seeds, scikit-learn 1.9.1 in
   the SCIAMA environment; Phase 1 RF ran on scikit-learn 1.8.0). Platform only: model, features, splits and seeds
   are Phase 1's. Implementation as coded in `run_grid.py` and tested on synthetic data (`tests/test_rf_extra.py`):
   raw and the 11 candidates only (the eligible-set rule and the comparisons use no other setting); PAMAP2 resampled
   100 -> 50 Hz before any protection; held-out = temporal block per segment with the 4-window guard, applied on each
   grid the attacker sees (raw, native-grid and, for A2, the released grid), so training windows end at least 10.24 s
   before the boundary on every grid; participants without a training or test window under either split in any of
   seeds 0-4 are removed from every split, the activity fold included (record `<grid>.pool.json`). The CNN runner
   evaluated the same pool rule over its shard's seed; the two removal lists are compared before any analysis and a
   difference is reported. Eligible sets: `code/extra_eligible.py` (section 3 rule; no-ops from the CNN runner's
   check). Descriptive analyses: `code/phase2_descriptive.py`, fixed with synthetic tests before any CNN or
   PAMAP2/MHEALTH outcome.
