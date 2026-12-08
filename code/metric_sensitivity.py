"""Metric sensitivity of the top-1 selections, and a check for equivalent protection settings. EXPLORATORY. No training.

1. metric_sensitivity.csv: the protections chosen on window top-1 (the reference choice under A2-held, and the naive
   choice under A1-random, as in decision_cost.csv) are held fixed. For another risk metric M (window top-5 or
   recording-group top-1) we report, under the reference regime A2-held and among the same eligible candidates:
     excess_M = M(choice) - min over eligible c of M(c)        (>= 0; 0 if the choice is M-best or tied with it)
   with a paired participant-cluster bootstrap (B = 2000, the same scheme as participant_uncertainty.py): median,
   95% percentile interval, P(excess > 0), P(excess > 2) and the agreement share (replicates in which the choice is
   within TIE of the M-best value, so a tie counts as agreement). Intervals are conditional on the fixed selections and
   eligible set. Agreement alone shows metric sensitivity; excess shows whether the difference is consequential.
2. equivalent_settings.csv: pairs of conditions (all 17, raw included) whose per-participant summaries are identical
   in every regime, seed and column, and whose activity confusion counts are identical. Identical summaries are
   strong evidence of identical predictions (same released data, same seed); they matter for candidate counts,
   winner agreement and tie-breaking.
Usage: python code/metric_sensitivity.py [--B 2000]
"""
from __future__ import annotations

import argparse
import glob
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import participant_uncertainty as PU  # noqa: E402

ROOT = PU.ROOT
SUMM = ROOT / "summaries"
TIE = 1e-9
METRICS = {"top5": ("n_top5_hit", "n_windows"), "recording": ("n_groups_correct", "n_groups"),
           "top1": ("n_top1_correct", "n_windows")}


def equivalent_settings():
    rows = []
    for ds in PU.DATASETS:
        r = pd.read_csv(SUMM / f"{ds}_reid.csv")
        a = pd.read_csv(SUMM / f"{ds}_activity.csv", dtype=str, keep_default_na=False)
        key = ["seed", "who", "split", "subject"]
        rk = {c: g.drop(columns="condition").sort_values(key).reset_index(drop=True)
              for c, g in r.groupby("condition")}
        ak = {c: g.drop(columns="condition").sort_values(["seed", "subject", "y_true", "y_pred"])
              .reset_index(drop=True) for c, g in a.groupby("condition")}
        for c1, c2 in itertools.combinations(sorted(rk), 2):
            # compare on the regimes both conditions have (A1 is absent for format-changing protections)
            m = rk[c1].merge(rk[c2], on=key, suffixes=("_1", "_2"))
            if len(m) == 0:
                continue
            same_reid = all((m[f"{k}_1"] == m[f"{k}_2"]).all() for k in
                            ("n_windows", "n_top1_correct", "n_top5_hit", "n_groups", "n_groups_correct"))
            if not same_reid:
                continue
            same_act = ak[c1].equals(ak[c2])
            rows.append(dict(dataset=ds, condition_1=c1, condition_2=c2, compared_rows=len(m),
                             reid_identical=same_reid, activity_identical=same_act))
    return pd.DataFrame(rows, columns=["dataset", "condition_1", "condition_2", "compared_rows", "reid_identical",
                                       "activity_identical"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261205)
    a = ap.parse_args()
    eq = equivalent_settings()
    eq.to_csv(ROOT / "equivalent_settings.csv", index=False)

    dc = pd.read_csv(ROOT / "decision_cost.csv")
    grid = pd.concat(pd.read_csv(f) for f in glob.glob(str(ROOT / "*" / "grid_confirm_*.csv")))
    rng = np.random.default_rng(a.seed)
    rows = []
    for ds in PU.DATASETS:
        conds = sorted(c for c in set(grid[grid.dataset == ds].condition) if c.startswith(("P1_", "P3_", "P4_")))
        ci = {c: i for i, c in enumerate(conds)}
        held = list(PU.REGIMES).index("A2-held")
        T = {}
        S = None
        for met, (col, tot) in METRICS.items():
            subj, C, N = PU.S.reid_counts(ds, conds, PU.REGIMES, list(PU.SEEDS), column=col, total=tot)
            if S is None:
                S = len(subj)
                W = np.vstack([np.ones(S), rng.multinomial(S, np.ones(S) / S, size=a.B)])   # row 0 = point
            T[met] = PU.top1(C, N, W)[:, :, held]                                         # (B+1, cond)
        for lim in (3.0, 5.0):
            s = dc[(dc.dataset == ds) & (dc.limit == lim)].set_index("regime")
            elig = PU.elig_set(grid, ds, lim)
            cols = [ci[c] for c in elig]
            for sel, ch in (("reference (A2-held)", s.loc["A1-random", "truth_best"]),
                            ("naive (A1-random)", s.loc["A1-random", "choice"])):
                for met in ("top5", "recording"):
                    X = T[met][:, cols]
                    best = X.min(1)
                    exc = T[met][:, ci[ch]] - best
                    pt_best = [elig[j] for j in np.flatnonzero(np.abs(X[0] - best[0]) <= TIE)]
                    b = exc[1:]
                    rows.append(dict(dataset=ds, margin=lim, selector=sel, choice=ch, metric=met,
                                     n_candidates=len(elig), metric_best_point="|".join(pt_best),
                                     excess_point=exc[0], excess_median=np.median(b),
                                     excess_lo=np.percentile(b, 2.5), excess_hi=np.percentile(b, 97.5),
                                     p_gt0=(b > TIE).mean(), p_gt2=(b > 2).mean(),
                                     agreement=(b <= TIE).mean()))
    out = pd.DataFrame(rows)
    out.round(3).to_csv(ROOT / "metric_sensitivity.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print("Equivalent settings (identical per-participant summaries):")
    print(eq.to_string(index=False) if len(eq) else "  none")
    print("\nMetric sensitivity of the fixed top-1 choices under A2-held (EXPLORATORY; conditional on the selections; "
          "points of the named metric):")
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
