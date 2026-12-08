# Phase 2 freeze record

- Public timestamped record: https://github.com/SamWattuhewa/motion-reid-eval, branch main, commit
  3d25a50ded45322f87957fcd6ff1929bf8cb420e (2026-12-07T08:49:29Z; author Saminda Wattuhewa, GitHub no-reply).
- Contents of that commit only: protocol/PHASE2_PROTOCOL.md (FROZEN v2), code/h1_crossfit.py, code/h1_calibration.py,
  code/h1_calibration_v2.py, tests/test_h1_crossfit.py, results/synthetic/h1_calibration.txt (v1) and
  results/synthetic/kaggle_v2/ (v2 report, CSV, Kaggle log, pip freeze). No Step B material.
- SHA-256 of protocol/PHASE2_PROTOCOL.md as published: 4d1be9a1003096492051eb05a89ed7d769428874bfced14d8a3f3d77a01cd9a6.
- Verified on a fresh clone of the public repository: all six section-11 checksums match; the 7 H1 unit tests pass.
- At the time of this commit no Phase 2 outcome had been computed or inspected, and the cross-fitted statistic had not
  been computed on Phase 1 data. Step B (descriptive controls, separate from the Phase 2 decision rule) was running on
  Kaggle; its outputs are not inputs to the Phase 2 test.
- This file is kept outside the frozen protocol so the protocol's own checksum is unchanged.
