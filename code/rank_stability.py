"""Decision-rule analysis. Light, pandas only.

Implements, per core dataset:
  * Regimes: A1-random, A2-random, A2-held (+ A1-purged, A2-purged overlap sensitivity when present).
  * Undefined A1 (P2/P5/P6: runner writes NaN + note) is NEVER filled with A2. A1 contrasts use only the common
    set: eligible conditions with a genuinely evaluated A1 and A2 (P1, P3, P4). A2-only contrasts are reported on
    both the common set and the full eligible set, labelled.
  * Fixed eligibility: activity macro-F1 within the margin of raw IN EVERY SEED (same seed's raw), complete in
    every compared regime. Exclusions reported. P0 is the reference, never a winner.
  * Completeness: every frozen condition x seed x defined regime must be present, else the dataset is INCOMPLETE
    and is not classified.
  * Winners: lowest seed-mean window top-1; ties (within TIE_TOL) reported, an unresolved tie never counts.
  * Robust change (p = winner of regime 1, q = winner of regime 2): distinct unique winners, the same pair
    reverses in >= MIN_REV of the seeds, and both seed-mean advantages >= MIN_ADV (2 points). Also required at
    the 5-point utility margin (reported, incl. whether the pair changes).
  * Kendall tau-b per seed and on seed means: descriptive only.
  * Seed-1..4 sensitivity: same contrast without seed 0, counts reported (no verdict).
Outputs project-outcome CANDIDATES only. GO also needs the written prior-work comparison; REFRAME needs
participant-cluster equivalence evidence from saved predictions; neither is computed here. Seed spread is run
variability on these participants, not population uncertainty.

Usage: py -I code/rank_stability.py <grid csv> [more csvs] [--seeds 0,1,2,3,4] [--datasets hapt,motionsense,wisdm_watch]
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import protections as R  # noqa: E402

MIN_ADV = 0.02          # 2 percentage points of top-1 (project threshold, not a privacy boundary)
TIE_TOL = 1e-9          # seed-mean top-1 values closer than this are a tie
MARGINS = (3.0, 5.0)    # primary, sensitivity (F1 points)
FORMAT_KEEPING = ("P1_", "P3_", "P4_")
REGIMES = {"A1-random": ("A1", "random"), "A2-random": ("A2", "random"), "A2-held": ("A2", "held"),
           "A1-purged": ("A1", "random-purged"), "A2-purged": ("A2", "random-purged")}
A1_REGIMES = {r for r, (w, _) in REGIMES.items() if w == "A1"}


def frozen_conditions() -> list[str]:
    """The frozen condition list = the runner's grid labels (same rule as run_grid.py)."""
    out = []
    for cond, plist in R.GRID.items():
        for params in plist:
            out.append(cond + ("" if not params else "_" + "_".join(str(v) for v in params.values())))
    return out


def a1_defined(cond: str) -> bool:
    return cond == "P0_raw" or cond.startswith(FORMAT_KEEPING)


def tidy(d: pd.DataFrame):
    """-> top1[(dataset, condition, seed)] x regime (NaN = undefined or missing), f1[(dataset, condition, seed)]."""
    d = d.drop_duplicates(subset=["dataset", "condition", "seed", "who", "split"], keep="last")
    reid = d[d.who.isin(["A1", "A2"])].copy()
    reid["split"] = np.where(reid.split.str.startswith("heldout"), "held", reid.split)
    inv = {v: k for k, v in REGIMES.items()}
    reid["regime"] = [inv.get((w, s)) for w, s in zip(reid.who, reid.split)]
    reid = reid[reid.regime.notna()]
    top = reid.pivot_table(index=["dataset", "condition", "seed"], columns="regime", values="top1", dropna=False)
    f1 = d[d.who == "activity"].set_index(["dataset", "condition", "seed"]).macro_f1
    return top, f1


def completeness(top_ds: pd.DataFrame, f1_ds: pd.Series, seeds, regimes) -> list[str]:
    missing = []
    for c in frozen_conditions():
        for s in seeds:
            if (c, s) not in f1_ds.index or pd.isna(f1_ds.get((c, s))):
                missing.append(f"{c} s{s} utility")
            for r in regimes:
                if r in A1_REGIMES and not a1_defined(c):
                    continue
                v = top_ds[r].get((c, s), np.nan) if r in top_ds else np.nan
                if pd.isna(v):
                    missing.append(f"{c} s{s} {r}")
    return missing


def eligible(f1_ds: pd.Series, seeds, margin: float):
    """Conditions meeting the margin vs the same seed's raw F1 in every seed. -> (set, exclusions dict)."""
    keep, excl = [], {}
    for c in frozen_conditions():
        if c == "P0_raw":
            continue
        fails = [s for s in seeds if f1_ds[(c, s)] < f1_ds[("P0_raw", s)] - margin / 100]
        (excl.__setitem__(c, f"F1 below margin in seeds {fails}") if fails else keep.append(c))
    return keep, excl


def winners(means: pd.Series) -> list[str]:
    m = means.min()
    return sorted(means.index[(means - m).abs() <= TIE_TOL])


def contrast(top_ds: pd.DataFrame, conds: list[str], r1: str, r2: str, seeds, min_rev: int | None) -> dict:
    sub = top_ds.loc[[(c, s) for c in conds for s in seeds], [r1, r2]]
    m = sub.groupby(level=0).mean()
    w1, w2 = winners(m[r1]), winners(m[r2])
    per_seed_tau = []
    for s in seeds:
        x = sub.xs(s, level=1)
        per_seed_tau.append(stats.kendalltau(x[r1], x[r2], variant="b").statistic if len(x) > 2 else np.nan)
    out = dict(contrast=f"{r1} vs {r2}", n_conditions=len(conds), winners_1=w1, winners_2=w2,
               tau_b_means=stats.kendalltau(m[r1], m[r2], variant="b").statistic if len(m) > 2 else np.nan,
               tau_b_seed_mean=float(np.nanmean(per_seed_tau)) if len(per_seed_tau) else np.nan)
    if len(w1) > 1 or len(w2) > 1:
        return {**out, "status": "unresolved tie", "robust": False}
    p, q = w1[0], w2[0]
    if p == q:
        return {**out, "status": "same winner", "p": p, "q": q, "robust": False}
    adv1 = m.loc[q, r1] - m.loc[p, r1]          # p beats q under regime 1
    adv2 = m.loc[p, r2] - m.loc[q, r2]          # q beats p under regime 2
    rev = [int(sub.loc[(p, s), r1] < sub.loc[(q, s), r1] and sub.loc[(q, s), r2] < sub.loc[(p, s), r2])
           for s in seeds]
    fam = "strength change within family" if p.split("_")[0] == q.split("_")[0] else "family change"
    robust = (min_rev is not None and sum(rev) >= min_rev and adv1 >= MIN_ADV and adv2 >= MIN_ADV)
    return {**out, "status": "winner changes", "p": p, "q": q, "kind": fam, "adv_r1": adv1, "adv_r2": adv2,
            "reversals": f"{sum(rev)}/{len(seeds)}", "reversal_seeds": rev,
            "p_seeds_r1": sub.xs(p, level=0)[r1].round(4).tolist(), "q_seeds_r1": sub.xs(q, level=0)[r1].round(4).tolist(),
            "p_seeds_r2": sub.xs(p, level=0)[r2].round(4).tolist(), "q_seeds_r2": sub.xs(q, level=0)[r2].round(4).tolist(),
            "robust": bool(robust)}


def analyse_dataset(top_ds, f1_ds, seeds, min_rev):
    present = [r for r in REGIMES if r in top_ds and top_ds[r].notna().any()]
    core = ["A1-random", "A2-random", "A2-held"]
    res = dict(missing=completeness(top_ds, f1_ds, seeds, [r for r in present if r in REGIMES] + [
        r for r in core if r not in present]))
    if res["missing"]:
        res["verdict"] = "INCOMPLETE"
        return res
    for margin in MARGINS:
        E, excl = eligible(f1_ds, seeds, margin)
        C = [c for c in E if a1_defined(c)]
        rows = []
        pairs = [("A1-random", "A2-held", C, "common"), ("A1-random", "A2-random", C, "common"),
                 ("A2-random", "A2-held", C, "common"), ("A2-random", "A2-held", E, "all-A2")]
        if "A1-purged" in present:
            pairs += [("A1-purged", "A2-held", C, "common"), ("A1-purged", "A2-purged", C, "common")]
        for r1, r2, conds, setname in pairs:
            if len(conds) < 2:
                rows.append(dict(contrast=f"{r1} vs {r2}", set=setname, status="fewer than 2 eligible", robust=False))
                continue
            rows.append({"set": setname, **contrast(top_ds, conds, r1, r2, seeds, min_rev)})
            if len(seeds) > 1 and 0 in seeds and (r1, r2) == ("A1-random", "A2-held"):
                s14 = [s for s in seeds if s != 0]
                rows.append({"set": setname + " seeds 1-4 (sensitivity, no verdict)",
                             **contrast(top_ds, conds, r1, r2, s14, None)})
        res[margin] = dict(eligible=E, common=C, excluded=excl, contrasts=rows)
    prim3 = res[MARGINS[0]]["contrasts"][0]
    prim5 = res[MARGINS[1]]["contrasts"][0]
    res["pair_same_at_5"] = (prim3.get("p"), prim3.get("q")) == (prim5.get("p"), prim5.get("q"))
    if prim3["status"] == "unresolved tie":
        res["verdict"] = "TIE (does not count)"
    elif prim3["robust"] and prim5["robust"]:
        res["verdict"] = "ROBUST CHANGE"
    else:
        res["verdict"] = "NO ROBUST CHANGE (not evidence of stability)"
    return res


def overall(results: dict) -> str:
    v = [r["verdict"] for r in results.values()]
    if any(x == "INCOMPLETE" for x in v):
        return "INCONCLUSIVE: incomplete dataset(s), not classified"
    n = sum(x == "ROBUST CHANGE" for x in v)
    if n >= 2:
        return f"GO candidate ({n}/{len(v)} robust): still needs the written prior-work comparison"
    if n == 0 and all(x.startswith("NO ROBUST") for x in v):
        return ("REFRAME candidate only if participant-cluster equivalence evidence supports stability on >= 2 "
                "datasets AND the prior-work comparison shows added value; otherwise INCONCLUSIVE")
    return f"INCONCLUSIVE / heterogeneous ({n}/{len(v)} robust)"


def purge_fraction(d: pd.DataFrame) -> pd.Series:
    """Retained training share under random-purged vs random, per dataset/attacker (overlap vs data-size confound)."""
    x = d[d.split.isin(["random", "random-purged"]) & d.who.isin(["A1", "A2"])].dropna(subset=["n_train"])
    t = x.pivot_table(index=["dataset", "who"], columns="split", values="n_train", aggfunc="mean")
    return (t["random-purged"] / t["random"]) if "random-purged" in t else pd.Series(dtype=float)


def run(d: pd.DataFrame, seeds, datasets):
    top, f1 = tidy(d)
    min_rev = len(seeds) - 1 if len(seeds) == 5 else len(seeds)   # 4 of 5; all seeds otherwise
    out = {}
    for ds in datasets:
        if ds not in top.index.get_level_values(0):
            out[ds] = dict(verdict="INCOMPLETE", missing=["no rows"])
            continue
        out[ds] = analyse_dataset(top.xs(ds, level=0), f1.xs(ds, level=0), seeds, min_rev)
    return out, overall(out)


def report(results, verdict):
    for ds, r in results.items():
        print(f"\n######## {ds}: {r['verdict']}")
        if r["verdict"] == "INCOMPLETE":
            print(f"  missing ({len(r['missing'])}): {r['missing'][:10]}{' ...' if len(r['missing']) > 10 else ''}")
            continue
        for margin in MARGINS:
            x = r[margin]
            print(f"  margin {margin:g} F1 pts: eligible {len(x['eligible'])}, common (A1 defined) {len(x['common'])}; "
                  f"excluded: {list(x['excluded'])}")
            for c in x["contrasts"]:
                keys = ["set", "status", "p", "q", "kind", "adv_r1", "adv_r2", "reversals", "tau_b_means",
                        "tau_b_seed_mean", "robust"]
                s = ", ".join(f"{k}={round(c[k], 4) if isinstance(c.get(k), float) else c[k]}" for k in keys if k in c)
                print(f"    {c['contrast']}: {s}")
        print(f"  winning pair same at 5-pt margin: {r['pair_same_at_5']}")
    print(f"\n==== Project outcome candidate: {verdict}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--datasets", default="hapt,motionsense,wisdm_watch")
    a = ap.parse_args()
    d = pd.concat([pd.read_csv(f) for f in a.csv])
    res, verdict = run(d, [int(s) for s in a.seeds.split(",")], a.datasets.split(","))
    report(res, verdict)
    pf = purge_fraction(d)
    if len(pf):
        print("\nTraining share retained by purging (purged contrasts mix overlap removal with less data):")
        print(pf.round(3).to_string())
    print("Wording: rankings 'apparently stable' or 'uncertain'; no equivalence or statistically established reversal "
          "claims without participant-cluster inference.")
