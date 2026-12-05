"""Decision-cost analysis: when does choosing a protection under a flawed evaluation regime
lead to a materially worse choice, as opposed to merely misstating absolute risk?

Reference regime (not ground truth): A2-held (retraining attacker, held-out sessions / temporal block). Selection regimes: A1-random,
A1-held, A2-random (+ A1-purged, A2-purged when present). For each utility limit m (activity macro-F1 points below
raw, met in EVERY seed, as in the decision rule):
  candidates  C(m) = eligible conditions with A1 defined (P1/P3/P4), so every regime chooses from the same set
  choice      = lowest seed-mean top-1 under the selection regime (ties: the worst-for-truth tied choice, conservative)
  decision cost (regret) = truth top-1 of the choice - best truth top-1 in C(m)      [percentage points]
  risk misstatement      = truth top-1 of the choice - selection-regime top-1 of the choice
Per-seed versions (select and evaluate within each seed) give the spread. Light (pandas), safe locally.
Usage: py -I code/decision_cost.py <grid csv> [...] --out results/confirm/decision_cost
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rank_stability as RS  # noqa: E402  (tidy, frozen_conditions, a1_defined)

TRUTH = "A2-held"
SELECT = ["A1-random", "A1-held", "A2-random", "A1-purged", "A2-purged"]
LIMITS = np.arange(0.5, 10.01, 0.5)


def tidy_all(d):
    """rank_stability.tidy plus A1-held (not one of its regimes)."""
    top, f1 = RS.tidy(d)
    x = d[(d.who == "A1") & d.split.str.startswith("heldout")].drop_duplicates(
        subset=["dataset", "condition", "seed"], keep="last").set_index(["dataset", "condition", "seed"]).top1
    top["A1-held"] = x.reindex(top.index)
    return top, f1


def choose(vals: pd.Series, truth: pd.Series) -> str:
    m = vals.min()
    tied = vals.index[(vals - m).abs() <= RS.TIE_TOL]
    return truth.loc[tied].idxmax()          # conservative tie-break


def analyse(top_ds, f1_ds, seeds):
    rows = []
    sel = [r for r in SELECT if r in top_ds and top_ds[r].notna().any()]
    for m in LIMITS:
        E, _ = RS.eligible(f1_ds, seeds, m)
        C = [c for c in E if RS.a1_defined(c)]
        if len(C) < 2:
            continue
        sub = top_ds.loc[[(c, s) for c in C for s in seeds]]
        mean = sub.groupby(level=0).mean()
        best_truth = mean[TRUTH].min()
        for r in sel:
            ch = choose(mean[r], mean[TRUTH])
            per_seed = []
            for s in seeds:
                x = sub.xs(s, level=1)
                c_s = choose(x[r], x[TRUTH])
                per_seed.append(x.loc[c_s, TRUTH] - x[TRUTH].min())
            rows.append(dict(limit=m, regime=r, n_candidates=len(C), choice=ch,
                             truth_best=mean[TRUTH].idxmin(),
                             cost=100 * (mean.loc[ch, TRUTH] - best_truth),
                             cost_seed_mean=100 * np.mean(per_seed), cost_seed_max=100 * np.max(per_seed),
                             misstatement=100 * (mean.loc[ch, TRUTH] - mean.loc[ch, r]),
                             truth_top1_choice=100 * mean.loc[ch, TRUTH], raw_truth=np.nan))
    return pd.DataFrame(rows)


def plot(res: pd.DataFrame, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # dataviz reference palette, slots 1-3 in fixed order (validated light mode; contrast WARN -> direct labels,
    # distinct markers, CSV table alongside)
    style = {"A1-random": ("#257de0", "o", "-"), "A1-held": ("#f47230", "s", "--"), "A2-random": ("#00b894", "^", "-")}
    ink, ink2, grid = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    dsets = list(res.dataset.unique())
    fig, ax = plt.subplots(2, len(dsets), figsize=(5.4 * len(dsets), 6.6), sharex=True, squeeze=False)
    for j, ds in enumerate(dsets):
        for i, (col, title) in enumerate([("cost", "decision cost under A2-held (pp)"),
                                          ("misstatement", "Risk misstatement of the chosen protection (pp)")]):
            a = ax[i][j]
            ends = {}
            for r, (c, mk, ls) in style.items():
                x = res[(res.dataset == ds) & (res.regime == r)]
                if x.empty:
                    continue
                a.plot(x.limit, x[col], color=c, lw=2, ls=ls, marker=mk, ms=4.5, label=r)
                ends.setdefault(round(float(x[col].iloc[-1]), 1), []).append(r)
            # one label per end value (coinciding lines share it); nudge apart labels closer than ~5% of the range
            lo, hi = a.get_ylim()
            gap, placed = 0.055 * (hi - lo), []
            for yv in sorted(ends):
                y = yv if not placed or yv - placed[-1] >= gap else placed[-1] + gap
                placed.append(y)
                a.annotate(" = ".join(ends[yv]), (LIMITS[-1], yv), xytext=(LIMITS[-1] + 0.15, y),
                           textcoords="data", color=ink, fontsize=8, va="center")
            a.axhline(0, color=ink2, lw=0.8)
            if col == "cost":
                a.axhline(2, color=ink2, lw=0.8, ls=":")
                a.annotate("2-pt threshold", (LIMITS[-1], 2), xytext=(5, -7), textcoords="offset points",
                           color=ink2, fontsize=7.5, va="center")
                a.set_ylabel("pp above best choice", fontsize=8, color=ink2)
            else:
                a.set_ylabel("+ = risk understated, - = overstated", fontsize=8, color=ink2)
            a.set_title(f"{ds}: {title}" if i == 0 else title, fontsize=9, color=ink, loc="left")
            a.grid(axis="y", color=grid, lw=0.8)
            for s in ("top", "right"):
                a.spines[s].set_visible(False)
            a.tick_params(colors=ink2, labelsize=8)
            if i == 1:
                a.set_xlabel("Utility limit: activity F1 points below raw (met in every seed)", fontsize=8, color=ink)
    ax[0][0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.text(0.01, 0.005, "Selection regime chooses the lowest seed-mean top-1 among eligible P1/P3/P4 conditions; "
             "reference = retraining attacker on held-out recordings (A2-held), not ground truth. Limits beyond 3 and 5 are exploratory. 5 seeds; seed variability only.",
             fontsize=7, color=ink2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out.with_suffix(".png"), dpi=160)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--datasets", default="hapt,motionsense,wisdm_watch")
    ap.add_argument("--out", default="results/confirm/decision_cost")
    a = ap.parse_args()
    d = pd.concat([pd.read_csv(f) for f in a.csv])
    seeds = [int(s) for s in a.seeds.split(",")]
    top, f1 = tidy_all(d)
    res = []
    for ds in a.datasets.split(","):
        if ds not in top.index.get_level_values(0):
            print(f"{ds}: no rows, skipped")
            continue
        miss = RS.completeness(top.xs(ds, level=0), f1.xs(ds, level=0), seeds, ["A1-random", "A2-random", "A2-held"])
        if miss:
            print(f"{ds}: INCOMPLETE ({len(miss)} missing), skipped")
            continue
        r = analyse(top.xs(ds, level=0), f1.xs(ds, level=0), seeds)
        r.insert(0, "dataset", ds)
        res.append(r)
    res = pd.concat(res).drop(columns="raw_truth")
    out = Path(a.out)
    res.round(3).to_csv(out.with_suffix(".csv"), index=False)
    plot(res, out)
    show = res[res.regime.isin(["A1-random", "A1-held", "A2-random"])]
    print(show.pivot_table(index=["dataset", "limit"], columns="regime", values="cost").round(1).to_string())
    print("\nmax per-seed cost:")
    print(show.pivot_table(index=["dataset", "limit"], columns="regime", values="cost_seed_max").round(1).to_string())
    print("\nchoices:")
    print(show.pivot_table(index=["dataset", "limit"], columns="regime", values="choice", aggfunc="first").to_string())
