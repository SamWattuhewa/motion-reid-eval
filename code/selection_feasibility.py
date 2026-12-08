"""Utility feasibility, regret and a conservative selection rule on the participant half-splits. EXPLORATORY.

Light: numpy on the per-participant summaries; no training. Uses exactly the 1000 half-splits of
selection_procedure_split.py (same seed and order), so every split matches that analysis. All results are
conditional on the fitted models, which were fitted with every participant; ranges are split-sensitivity ranges
over overlapping splits, not confidence intervals.

Definitions (fixed before computing; see the paper's Problem formulation):
  shortfall(c, s)    = (raw F1_s - margin) - F1_s(c), in F1 points, on the scoring half's activity participants of
                       seed s. The all-seeds rule makes c infeasible if shortfall > 0 in ANY seed.
  violation magnitude= max over seeds of shortfall, for infeasible choices (consistent with the all-seeds rule).
  feasible on E      = scoring-half utility measurable (>= MIN_UTIL participants in every seed) and no shortfall.
  oracle (empirical, retrospective) = among candidates feasible on E, the lowest A2-held top-1 on E.
  regret             = A2-held top-1 on E of the procedure's choice - that of the oracle (>= 0 by construction
                       when the choice is itself feasible; reported for feasible choices only).
  joint success      = choice feasible on E AND excess over the reference procedure <= 2 points (primary: the
                       chosen protection only). Secondary: both the choice and the reference choice feasible.
  conservative rule  = select at half the margin on S (1.5 or 2.5 points), judge at the full margin on E.
                       A safety-margin heuristic, not guaranteed coverage. Exploratory in Phase 1.
Categories, reported separately and never dropped: utility-undetermined (S), no-eligible (S), scoring-undetermined
(E), oracle-empty (E measurable, no feasible candidate).
Usage: python code/selection_feasibility.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import selection_procedure_split as SPS  # noqa: E402

ROOT = SPS.ROOT
PROCS = ["A1-random", "A1-held", "A2-random", "A2-held"]       # A2-held = reference procedure
TOL = 2.0


def shortfalls(CM, afold, mask, margin):
    """-> None if not measurable, else array [cond, seed] of shortfall in F1 points (raw row included)."""
    nc, ns = CM.shape[0], CM.shape[1]
    out = np.zeros((nc, ns))
    for s in range(ns):
        m = mask & afold[s]
        if m.sum() < SPS.MIN_UTIL:
            return None
        raw = 100 * SPS.macro_f1(CM[0, s, m].sum(0))
        for i in range(nc):
            out[i, s] = (raw - margin) - 100 * SPS.macro_f1(CM[i, s, m].sum(0))
    return out


def run(ds, n_splits, rng):
    conds, subj, C, N, CM, afold = SPS.load(ds)
    cand = list(range(1, len(conds)))
    S = len(subj)
    rows = []
    for b in range(n_splits):
        sel = np.zeros(S, bool); sel[rng.permutation(S)[: S // 2]] = True
        sco = ~sel
        Ts, Te = SPS.top1(C, N, sel), SPS.top1(C, N, sco)
        for margin in SPS.MARGINS:
            sf_e = shortfalls(CM, afold, sco, margin)
            for rule, sel_margin in (("standard", margin), ("conservative", margin / 2)):
                base = dict(dataset=ds, split=b, margin=margin, rule=rule)
                sf_s = shortfalls(CM, afold, sel, sel_margin)
                if sf_s is None:
                    rows.append({**base, "category": "utility-undetermined"}); continue
                E = [i for i in cand if (sf_s[i] <= 0).all()]
                if not E:
                    rows.append({**base, "category": "no-eligible"}); continue
                ch = {p: SPS.pick({i: Ts[i, k] for i in E}, E)[0] for k, p in enumerate(PROCS)}
                if sf_e is None:
                    for p in PROCS:
                        rows.append({**base, "category": "scoring-undetermined", "procedure": p, "choice": conds[ch[p]],
                                     "excess": Te[ch[p], 3] - Te[ch["A2-held"], 3]})
                    continue
                feas = [i for i in cand if (sf_e[i] <= 0).all()]
                oracle = SPS.pick({i: Te[i, 3] for i in feas}, feas)[0] if feas else None
                for p in PROCS:
                    c = ch[p]
                    mag = max(0.0, sf_e[c].max())
                    ok = mag == 0.0
                    ref_ok = sf_e[ch["A2-held"]].max() <= 0
                    exc = Te[c, 3] - Te[ch["A2-held"], 3]
                    rows.append({**base, "category": "evaluable" if feas else "oracle-empty", "procedure": p,
                                 "choice": conds[c], "excess": exc, "feasible": ok, "violation": mag,
                                 "regret": (Te[c, 3] - Te[oracle, 3]) if (feas and ok) else np.nan,
                                 "joint": ok and exc <= TOL, "joint_both": ok and ref_ok and exc <= TOL})
    return pd.DataFrame(rows)


def summarise(df):
    out = []
    for (ds, m, rule), g in df.groupby(["dataset", "margin", "rule"]):
        cats = g.drop_duplicates("split").category.value_counts()
        for p, e in g[g.procedure.notna()].groupby("procedure"):
            meas = e[e.category.isin(["evaluable", "oracle-empty"])]
            viol = meas[~meas.feasible.astype(bool)]
            reg = meas.regret.dropna()
            out.append(dict(
                dataset=ds, margin=m, rule=rule, procedure=p, splits=g.split.nunique(),
                utility_undetermined=int(cats.get("utility-undetermined", 0)),
                no_eligible=int(cats.get("no-eligible", 0)),
                scoring_undetermined=int(cats.get("scoring-undetermined", 0)),
                oracle_empty=int(cats.get("oracle-empty", 0)), measurable=len(meas),
                violation_rate=(len(viol) / len(meas)) if len(meas) else np.nan,
                violation_median=viol.violation.median() if len(viol) else np.nan,
                violation_p90=viol.violation.quantile(0.9) if len(viol) else np.nan,
                violation_max=viol.violation.max() if len(viol) else np.nan,
                joint_success=meas.joint.astype(bool).mean() if len(meas) else np.nan,
                joint_success_both=meas.joint_both.astype(bool).mean() if len(meas) else np.nan,
                regret_n=len(reg), regret_zero=(reg <= 1e-9).mean() if len(reg) else np.nan,
                regret_median=reg.median() if len(reg) else np.nan,
                regret_p97_5=reg.quantile(0.975) if len(reg) else np.nan))
    return pd.DataFrame(out)


def main():
    rng = np.random.default_rng(20261205)
    df = pd.concat([run(ds, 1000, rng) for ds in SPS.DATASETS], ignore_index=True)
    df.to_csv(ROOT / "selection_feasibility_rows.csv", index=False)
    sm = summarise(df)
    sm.round(3).to_csv(ROOT / "selection_feasibility.csv", index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
    print("EXPLORATORY. Conditional on the fitted models; split-sensitivity, not confidence intervals.")
    print("Rates use measurable splits (scoring utility measurable); categories are counted per split.")
    print(sm.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
