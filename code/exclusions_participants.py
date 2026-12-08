"""Participant counts, and a check of the splits excluded as utility-undetermined. EXPLORATORY. No training.

1. participants.csv: per dataset, participants in the re-identification data, test participants per regime,
   activity-fold (leave-subjects-out) size per seed, and how many activity participants fall in each half of the
   1000 half-splits (the utility rule needs at least 2 in every seed).
2. exclusion_check.csv: the strict rule leaves some splits utility-undetermined (for example 181 of 1000 on
   MotionSense). Rerun the same 1000 splits with a relaxed minimum of 1 activity participant per seed and compare
   excess and misstatement on the splits the strict rule excluded with those it kept. Reported either way.
Usage: python code/exclusions_participants.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import selection_procedure_split as SPS  # noqa: E402

ROOT = SPS.ROOT


def participants():
    rows = []
    rng = np.random.default_rng(20261205)
    for ds in SPS.DATASETS:
        conds, subj, C, N, CM, afold = SPS.load(ds)
        S = len(subj)
        per_half = []
        for _ in range(1000):
            sel = np.zeros(S, bool); sel[rng.permutation(S)[: S // 2]] = True
            per_half.append([min((afold[s] & h).sum() for s in range(afold.shape[0])) for h in (sel, ~sel)])
        per_half = np.array(per_half)
        test = {r: int((N[0, j].sum(0) > 0).sum()) for j, r in enumerate(SPS.REG)}
        rows.append(dict(dataset=ds, participants=S, **{f"test_participants_{r}": v for r, v in test.items()},
                         activity_fold_per_seed="/".join(str(int(a.sum())) for a in afold),
                         half_size=S // 2,
                         min_activity_in_selection_half_median=float(np.median(per_half[:, 0])),
                         min_activity_in_scoring_half_median=float(np.median(per_half[:, 1])),
                         splits_selection_half_below_2=int((per_half[:, 0] < 2).sum()),
                         splits_scoring_half_below_2=int((per_half[:, 1] < 2).sum())))
    return pd.DataFrame(rows)


def exclusion_check():
    strict = pd.read_csv(ROOT / "selection_procedure_split_rows.csv")
    SPS.MIN_UTIL = 1
    relaxed = pd.concat([SPS.run(ds, 1000, rng) for rng in [np.random.default_rng(20261205)]
                         for ds in SPS.DATASETS], ignore_index=True)
    SPS.MIN_UTIL = 2
    excluded = strict[strict.category == "utility-undetermined"][["dataset", "split", "margin"]]
    excluded = excluded.assign(strict_excluded=True)
    r = relaxed[relaxed.category == "evaluable"].merge(excluded, on=["dataset", "split", "margin"], how="left")
    r["strict_excluded"] = r.strict_excluded.fillna(False).astype(bool)
    out = []
    for (ds, m, reg, ex), g in r.groupby(["dataset", "margin", "regime", "strict_excluded"]):
        out.append(dict(dataset=ds, margin=m, regime=reg, group="excluded by strict rule" if ex else "kept",
                        splits=len(g), same_choice=g.same_choice.mean(), excess_median=g.excess.median(),
                        excess_p2_5=g.excess.quantile(0.025), excess_p97_5=g.excess.quantile(0.975),
                        P_excess_gt2=(g.excess > 2).mean(), misstatement_median=g.misstatement.median()))
    return pd.DataFrame(out)


def main():
    p = participants()
    p.to_csv(ROOT / "participants.csv", index=False)
    e = exclusion_check()
    e.round(3).to_csv(ROOT / "exclusion_check.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(p.to_string(index=False))
    print("\nRelaxed rule (>= 1 activity participant per seed): excluded vs kept splits (EXPLORATORY)")
    print(e.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
