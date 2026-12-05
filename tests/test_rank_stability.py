"""Synthetic checks of the decision rule: undefined A1, ties, eligibility, incomplete grid,
paired reversal (2-point advantage, 4/5 seeds). Run: py -I tests/test_rank_stability.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import rank_stability as RS  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
CONDS = RS.frozen_conditions()


def grid(base=0.5, overrides=None, f1=None, drop=None, a1_value_for_undefined=False):
    """Every condition worse (higher top1) than base+0.10 unless overridden: overrides[(cond, regime)] = value
    or list per seed. f1[cond] = F1 drop in points (default 0)."""
    overrides, f1 = overrides or {}, f1 or {}
    rows = []
    for i, c in enumerate(CONDS):
        for s in SEEDS:
            for reg, (who, split) in RS.REGIMES.items():
                if "purged" in reg:
                    continue
                v = overrides.get((c, reg), base + 0.10 + 0.01 * i)
                v = v[s] if isinstance(v, list) else v
                if who == "A1" and not RS.a1_defined(c):
                    v = v if a1_value_for_undefined else np.nan
                sp = "heldout-session" if split == "held" else split
                rows.append(dict(dataset="x", condition=c, seed=s, who=who, split=sp, top1=v))
            rows.append(dict(dataset="x", condition=c, seed=s, who="activity", split="lso",
                             macro_f1=0.95 - f1.get(c, 0) / 100))
    d = pd.DataFrame(rows)
    if drop:
        d = d[~((d.condition == drop[0]) & (d.seed == drop[1]))]
    return d


def verdict(d):
    res, _ = RS.run(d, SEEDS, ["x"])
    return res["x"]


p, q = "P3_quantise_4", "P4_noise_1.0"
# 1. robust reversal: p best under A1-random, q best under A2-held, 3-point advantages, all seeds
ok = {(p, "A1-random"): 0.10, (q, "A1-random"): 0.13, (p, "A2-held"): 0.33, (q, "A2-held"): 0.30}
r = verdict(grid(overrides=ok))
assert r["verdict"] == "ROBUST CHANGE", r["verdict"]
c = r[3.0]["contrasts"][0]
assert (c["p"], c["q"], c["kind"]) == (p, q, "family change") and c["reversals"] == "5/5"

# 2. advantage below 2 points -> not robust
small = {**ok, (q, "A1-random"): 0.115}
assert verdict(grid(overrides=small))["verdict"].startswith("NO ROBUST")

# 3. only 3/5 seeds reverse -> not robust (means still favour the swap)
mixed = {**ok, (p, "A2-held"): [0.33, 0.33, 0.33, 0.28, 0.28], (q, "A2-held"): [0.27, 0.27, 0.27, 0.29, 0.29]}
r = verdict(grid(overrides=mixed))
assert r[3.0]["contrasts"][0]["reversals"] == "3/5" and r["verdict"].startswith("NO ROBUST")

# 4. tie at the top -> TIE, never counts
tie = {**ok, ("P1_downsample_25", "A1-random"): 0.10}
assert verdict(grid(overrides=tie))["verdict"].startswith("TIE")

# 5. undefined A1 is never filled: a P2 that would win under A2 must not enter A1 contrasts,
#    and an A1 value wrongly present for P2 must not be used either
p2 = {**ok, ("P2_magnitude", "A2-held"): 0.05, ("P2_magnitude", "A1-random"): 0.01}
r = verdict(grid(overrides=p2, a1_value_for_undefined=True))
prim = r[3.0]["contrasts"][0]
assert "P2_magnitude" not in r[3.0]["common"] and prim["q"] == q, prim
allA2 = [c for c in r[3.0]["contrasts"] if c["set"] == "all-A2"][0]
assert allA2["winners_2"] == ["P2_magnitude"]          # A2-only analysis does include it

# 6. eligibility in EVERY seed: q fails the 3-pt margin -> excluded at 3, eligible at 5 -> not robust overall
r = verdict(grid(overrides=ok, f1={q: 4}))
assert q in r[3.0]["excluded"] and q in r[5.0]["eligible"] and not r["verdict"] == "ROBUST CHANGE"

# 7. incomplete grid -> INCOMPLETE, not classified
r = verdict(grid(overrides=ok, drop=(p, 2)))
assert r["verdict"] == "INCOMPLETE" and r["missing"]

# 8. overall outcome needs >= 2 robust datasets
d1, d2 = grid(overrides=ok), grid(overrides=small)
d = pd.concat([d1.assign(dataset="a"), d1.assign(dataset="b"), d2.assign(dataset="c")])
_, v = RS.run(d, SEEDS, ["a", "b", "c"])
assert v.startswith("GO candidate (2/3"), v
_, v = RS.run(pd.concat([d1.assign(dataset="a"), d2.assign(dataset="b"), d2.assign(dataset="c")]), SEEDS, ["a", "b", "c"])
assert v.startswith("INCONCLUSIVE"), v
print("rank_stability: all 8 decision-rule tests passed")
