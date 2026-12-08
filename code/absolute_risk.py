"""Absolute identification risk and utility for every protection, and for the choices made under each regime.
Light: reads the grid CSVs, decision_cost.csv and the per-participant summaries; no training.

Outputs (results/confirm/):
  absolute_risk_full.csv  every dataset x condition x regime (A1/A2 x random / random-purged / held-out):
                          five-seed mean and SD of window top-1, window top-5 and recording-group accuracy,
                          chance levels (top-1 1/N; top-5 min(5,N)/N), test windows and recording groups,
                          training windows, activity macro-F1 and its loss against raw.
                          A1 is defined only for format-keeping protections; other A1 cells are left empty.
  absolute_risk_main.csv  at the pre-specified margins (3, 5 F1 points): the choice under the naive regime
                          (A1-random), the attacker-only regime (A2-random) and the reference (A2-held), with the
                          accuracy each regime reports for its choice, the reference accuracy of that choice,
                          the raw reference accuracy, chance, the risk reduction against raw under the reference,
                          activity F1 and its loss, and the selection cost.
Recording groups are subject x session x activity, with class probabilities averaged within a group
(pipeline.eval_reid). Usage: python code/absolute_risk.py
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results" / "confirm"
SUMM = ROOT / "summaries"
REGIMES = {"A1-random": ("A1", "random"), "A1-purged": ("A1", "random-purged"), "A1-held": ("A1", "heldout"),
           "A2-random": ("A2", "random"), "A2-purged": ("A2", "random-purged"), "A2-held": ("A2", "heldout")}


def regime_rows(g, who, sp):
    g = g[g.who == who]
    return g[g.split == sp] if sp != "heldout" else g[g.split.str.startswith("heldout")]


def main():
    grid = pd.concat(pd.read_csv(f) for f in sorted(glob.glob(str(ROOT / "*" / "grid_confirm_*.csv"))))
    full = []
    for ds, gd in grid.groupby("dataset"):
        groups = pd.read_csv(SUMM / f"{ds}_reid.csv").groupby(["condition", "seed", "who", "split"]).n_groups.sum()
        act = gd[gd.who == "activity"].pivot(index="seed", columns="condition", values="macro_f1") * 100
        for cond in sorted(gd.condition.unique()):
            f1 = act[cond]
            loss = act["P0_raw"] - act[cond]
            for reg, (who, sp) in REGIMES.items():
                r = regime_rows(gd[gd.condition == cond], who, sp)
                if r.top1.isna().all():
                    continue                                            # A1 undefined for this protection
                n_id = int(round(1 / r.chance.iloc[0]))
                ng = [groups.get((cond, s, who, x), np.nan) for s, x in zip(r.seed, r.split)]
                full.append(dict(dataset=ds, condition=cond, regime=reg, split=r.split.iloc[0], seeds=len(r),
                                 identities=n_id,
                                 top1=100 * r.top1.mean(), top1_sd=100 * r.top1.std(ddof=1),
                                 top5=100 * r.top5.mean(), top5_sd=100 * r.top5.std(ddof=1),
                                 recording=100 * r.recording_acc.mean(),
                                 recording_sd=100 * r.recording_acc.std(ddof=1),
                                 chance_top1=100 / n_id, chance_top5=100 * min(5, n_id) / n_id,
                                 test_windows=r.n_test.mean(), test_groups=float(np.mean(ng)),
                                 train_windows=r.n_train.mean(),
                                 activity_f1=f1.mean(), activity_f1_loss=loss.mean(),
                                 activity_f1_loss_max=loss.max()))
    full = pd.DataFrame(full)
    full.round(3).to_csv(ROOT / "absolute_risk_full.csv", index=False)

    dc = pd.read_csv(ROOT / "decision_cost.csv")
    F = full.set_index(["dataset", "condition", "regime"])
    main_rows = []
    for (ds, lim), d in dc[dc.limit.isin([3.0, 5.0])].groupby(["dataset", "limit"]):
        d = d.set_index("regime")
        ref_choice = d.loc["A1-random", "truth_best"]
        raw_ref = F.loc[(ds, "P0_raw", "A2-held"), "top1"]
        for reg in ("A1-random", "A2-random", "A2-held"):
            ch = ref_choice if reg == "A2-held" else d.loc[reg, "choice"]
            ref = F.loc[(ds, ch, "A2-held")]
            main_rows.append(dict(
                dataset=ds, margin=lim, regime=reg, n_candidates=int(d.loc["A1-random", "n_candidates"]),
                choice=ch, reported_top1=F.loc[(ds, ch, reg), "top1"], reference_top1=ref.top1,
                raw_reference_top1=raw_ref, chance_top1=ref.chance_top1,
                reduction_vs_raw=raw_ref - ref.top1, reference_over_chance=ref.top1 / ref.chance_top1,
                activity_f1=ref.activity_f1, activity_f1_loss=ref.activity_f1_loss,
                selection_cost=0.0 if reg == "A2-held" else d.loc[reg, "cost"]))
    main_t = pd.DataFrame(main_rows)
    main_t.round(2).to_csv(ROOT / "absolute_risk_main.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("Choices at the pre-specified margins: absolute reference-regime risk (window top-1, %)")
    print(main_t.round(2).to_string(index=False))
    print(f"\nFull table: {len(full)} rows -> absolute_risk_full.csv")


if __name__ == "__main__":
    main()
