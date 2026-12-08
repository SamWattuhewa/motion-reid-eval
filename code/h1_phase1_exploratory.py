"""Phase 1 cross-fitted H1 statistic (EXPLORATORY; PHASE2_PROTOCOL.md section 9). Random-forest attacker, Phase 1
per-participant counts, computed after the protocol was frozen (public commit 3d25a50) and before any CNN outcome.

Uses the frozen code unchanged (h1_crossfit: point R = 100, seed 20261206; bootstrap B = 1000, seed 20261207; levels
a_X = 0.0125, a_M = 0.025; descriptive 2-of-3 rule) and the frozen eligible sets and tie order of section 3. Phase 1
is not the confirmatory test: its attacker is the RF, its thresholds were chosen after its results, and Phase 2's
decision applies to the CNN pipeline only. The 5-point eligible sets are reported descriptively.
Light numpy on existing summaries; no model is trained.
Usage: py -I code/h1_phase1_exploratory.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h1_crossfit as H  # noqa: E402
from summaries import reid_counts  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "phase1_h1_exploratory.txt"
ORDER = ["P1_downsample_25", "P1_downsample_10", "P1_downsample_5", "P1_downsample_2", "P3_quantise_64",
         "P3_quantise_16", "P3_quantise_4", "P4_noise_0.1", "P4_noise_0.25", "P4_noise_0.5", "P4_noise_1.0"]
ELIG3 = {"hapt": ["P1_downsample_25", "P1_downsample_10", "P1_downsample_5", "P3_quantise_64", "P3_quantise_16",
                  "P4_noise_0.1", "P4_noise_0.25", "P4_noise_0.5"],
         "motionsense": ["P1_downsample_25", "P1_downsample_10", "P3_quantise_64", "P3_quantise_16", "P4_noise_0.1",
                         "P4_noise_0.25", "P4_noise_0.5"],
         "wisdm_watch": ["P1_downsample_10", "P3_quantise_64", "P3_quantise_16", "P4_noise_0.1"]}
ELIG5 = {"hapt": ORDER, "motionsense": [c for c in ORDER if c != "P1_downsample_2"],
         "wisdm_watch": ELIG3["wisdm_watch"]}
REGIMES = {"A1random": ("A1", "random"), "A2held": ("A2", "heldout")}


def run(ds, elig_names):
    subj, K, N = reid_counts(ds, ORDER, REGIMES, range(5))
    elig = np.array([ORDER.index(c) for c in elig_names])
    pt = H.point(K, N, elig, subj)
    bt = H.bootstrap(K, N, elig, subj)
    return subj, pt, bt


def main():
    lines = ["Phase 1 cross-fitted H1 statistic, RF attacker: EXPLORATORY (protocol s9), computed after the freeze "
             "(public commit 3d25a50ded45322f87957fcd6ff1929bf8cb420e) and before any CNN outcome.",
             f"R={H.R_POINT} (seed {H.SEED_POINT}), B={H.B_BOOT} (seed {H.SEED_BOOT}), a_X={H.A_X}, a_M={H.A_M}; "
             "percentile bounds are approximate, model-conditional summaries (calibration did not establish "
             "nominal coverage).", ""]
    for margin, sets in (("3-point (primary set)", ELIG3), ("5-point (descriptive)", ELIG5)):
        status = {}
        lines.append(f"== eligible sets: {margin}")
        for ds in ("hapt", "motionsense", "wisdm_watch"):
            subj, pt, bt = run(ds, sets[ds])
            d = H.decide(bt["Xb"], bt["Mb"], H.A_X, H.A_M)   # both levels explicit (decide defaults a_m to a_x)
            status[ds] = "PASS" if d["pass"] else "FAIL"
            lines.append(
                f"{ds}: n={len(subj)}, candidates={len(sets[ds])}; mean X={pt['X']:.3f} (fold SD {pt['X_sd_folds']:.3f}),"
                f" upper {1 - H.A_X:.4f} bound {d['X_upper']:.3f}; mean M={pt['M']:.3f} (fold SD "
                f"{pt['M_sd_folds']:.3f}), interval [{d['M_lo']:.3f}, {d['M_hi']:.3f}]; share |M|>5 "
                f"{pt['share_absM_gt5']:.3f}; ties {pt['ties']}; redrawn {bt['redrawn']}; {d['category']}")
        lines.append(f"descriptive 2-of-3 rule ({margin}): {H.verdict(status)} "
                     f"({sum(v == 'PASS' for v in status.values())}/3 PASS); exploratory, RF attacker, not the "
                     "Phase 2 test")
        lines.append("")
    txt = "\n".join(lines)
    OUT.write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
