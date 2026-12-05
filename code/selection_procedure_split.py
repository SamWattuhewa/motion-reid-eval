"""Selection-procedure comparison by participant split. EXPLORATORY.

Light: numpy on saved predictions; no training. All results are conditional on the existing fitted models (every
model was fitted with these participants), so splitting reduces reuse of evaluation outcomes but does not remove all
optimism.

Per replicate: participants are split once into a selection half S and a scoring half E; the SAME split is used for
every protection, regime and seed. Using S only, each procedure applies the strict utility rule (activity macro-F1
within m points of the same seed's raw F1 in EVERY seed) and picks the eligible P1/P3/P4 candidate with the lowest
seed-mean window top-1 under its regime. Regimes: A1-random, A1-held, A2-random; reference procedure: A2-held.

Categories per (replicate, margin), with denominators reported:
  utility-undetermined : some seed has < MIN_UTIL selection-half participants in its activity fold (no fallback to
                         fewer seeds)
  no-eligible          : utility determined, but no candidate meets the rule on S
  evaluable            : otherwise
On evaluable splits, scored on E:
  excess  = A2-held top-1(E) of the regime's choice - A2-held top-1(E) of the reference procedure's choice
            ("excess reference-regime risk versus the reference selection procedure"; can be negative; not regret)
  misstatement = A2-held(E) - regime(E), for the regime's choice
  scoring utility: is each choice still within the margin on E's activity participants in every seed? Measurable
  only if every seed has >= MIN_UTIL scoring-half activity participants; violation rates use measurable cases only.
Ties (|diff| <= 1e-9 on S) are broken by the frozen condition order (outcome-independent).
Ranges over the overlapping splits are SPLIT-SENSITIVITY ranges, not confidence intervals.
Usage: py -I code/selection_procedure_split.py [--splits 1000]
"""
from __future__ import annotations

import argparse
import glob
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rank_stability as RS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1] / "results" / "confirm"
REG = {"A1-random": ("A1", "random"), "A1-held": ("A1", "heldout"), "A2-random": ("A2", "random"),
       "A2-held": ("A2", "heldout")}
SELECT = ["A1-random", "A1-held", "A2-random"]
DATASETS = ["hapt", "motionsense", "wisdm_watch"]
SEEDS = list(range(5))
MARGINS = (3.0, 5.0)
MIN_UTIL = 2
TIE = 1e-9


def regime_key(keys, who, sp):
    ks = {k.rsplit("|", 1)[0] for k in keys}
    m = [k for k in ks if k == f"{who}|random"] if sp == "random" else [k for k in ks if k.startswith(f"{who}|heldout")]
    assert len(m) == 1, (who, sp, ks)
    return m[0]


def load(ds):
    files = {}
    for z in glob.glob(str(ROOT / "*" / "preds_*.zip")):
        zf = zipfile.ZipFile(z)
        for n in zf.namelist():
            if n.startswith(ds + "/") and n.endswith(".npz"):
                files[n.split("/", 1)[1][:-4]] = (zf, n)
    conds = ["P0_raw"] + [c for c in RS.frozen_conditions() if c.startswith(("P1_", "P3_", "P4_"))]
    raw = {}
    subj, labels = set(), set()
    for c in conds:
        for s in SEEDS:
            zf, n = files[f"{c}_s{s}"]          # KeyError = missing prediction file: fail loudly, never skip
            d = np.load(io.BytesIO(zf.read(n)))
            raw[(c, s)] = d
            for w, sp in REG.values():
                subj |= set(d[regime_key(d.keys(), w, sp) + "|y_true"].tolist())
            labels |= set(d["activity|lso|y_true"].tolist()) | set(d["activity|lso|y_pred"].tolist())
    subj = np.array(sorted(subj)); lab = np.array(sorted(labels)); L = len(lab)
    C = np.zeros((len(conds), len(REG), len(SEEDS), len(subj)))
    N = np.zeros_like(C)
    CM = np.zeros((len(conds), len(SEEDS), len(subj), L, L))        # activity confusion per participant
    afold = np.zeros((len(SEEDS), len(subj)), bool)                  # activity-fold membership per seed
    for i, c in enumerate(conds):
        for s in SEEDS:
            d = raw[(c, s)]
            for j, (w, sp) in enumerate(REG.values()):
                k = regime_key(d.keys(), w, sp)
                yt, yp = d[k + "|y_true"], d[k + "|y_pred"]
                idx = np.searchsorted(subj, yt)
                C[i, j, s] = np.bincount(idx, weights=(yt == yp), minlength=len(subj))
                N[i, j, s] = np.bincount(idx, minlength=len(subj))
            at, ap, asub = d["activity|lso|y_true"], d["activity|lso|y_pred"], d["activity|lso|subject"]
            pi = np.searchsorted(subj, asub)
            ti, qi = np.searchsorted(lab, at), np.searchsorted(lab, ap)
            np.add.at(CM, (i, s, pi, ti, qi), 1)
            fold = np.zeros(len(subj), bool); fold[np.unique(pi)] = True
            if i == 0:
                afold[s] = fold
            else:
                assert (afold[s] == fold).all(), f"{ds}: activity fold differs across protections in seed {s}"
    return conds, subj, C, N, CM, afold


def macro_f1(cm):
    """sklearn average='macro' on the pooled confusion: labels present in y_true or y_pred."""
    tp = np.diag(cm); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    present = (cm.sum(0) + cm.sum(1)) > 0
    den = 2 * tp + fp + fn
    f = np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)
    return f[present].mean()


def utility(CM, afold, mask, margin, cand_idx):
    """-> (determined: bool, eligible: bool array over cand_idx). Strict: every seed must be measurable."""
    ns = CM.shape[1]
    elig = np.ones(len(cand_idx), bool)
    for s in range(ns):
        m = mask & afold[s]
        if m.sum() < MIN_UTIL:
            return False, None
        raw = macro_f1(CM[0, s, m].sum(0))
        for k, i in enumerate(cand_idx):
            if macro_f1(CM[i, s, m].sum(0)) < raw - margin / 100:
                elig[k] = False
    return True, elig


def top1(C, N, mask):
    """-> [cond, regime] seed-mean window top-1 (percent) on participants in mask."""
    return 100 * (C[..., mask].sum(-1) / N[..., mask].sum(-1)).mean(-1)


def pick(vals, order):
    m = min(vals.values())
    tied = [k for k in order if abs(vals[k] - m) <= TIE]
    return tied[0], len(tied) > 1


def run(ds, n_splits, rng):
    conds, subj, C, N, CM, afold = load(ds)
    # sanity: full-fold F1 and full-sample top-1 reproduce the grid CSV
    grid = pd.concat(pd.read_csv(f) for f in glob.glob(str(ROOT / "*" / "grid_confirm_*.csv")))
    g = grid[(grid.dataset == ds) & (grid.who == "activity")].drop_duplicates(["condition", "seed"], keep="last")
    allm = np.ones(len(subj), bool)
    for i, c in enumerate(conds):
        for s in SEEDS:
            ref = g[(g.condition == c) & (g.seed == s)].macro_f1.iloc[0]
            assert abs(macro_f1(CM[i, s, afold[s]].sum(0)) - ref) < 1e-9, (ds, c, s, "activity F1 != CSV")
    T = top1(C, N, allm)
    h = grid[(grid.dataset == ds) & (grid.who == "A2") & grid.split.str.startswith("heldout")]
    h = 100 * h.drop_duplicates(["condition", "seed"], keep="last").groupby("condition").top1.mean()
    assert np.allclose(T[:, 3], h.reindex(conds).values, atol=1e-6), "A2-held top-1 != CSV"
    cand = list(range(1, len(conds)))                       # frozen order = tie-break order
    rows = []
    S = len(subj)
    for b in range(n_splits):
        sel = np.zeros(S, bool); sel[rng.permutation(S)[: S // 2]] = True
        sco = ~sel
        Ts, Te = top1(C, N, sel), top1(C, N, sco)
        for m in MARGINS:
            det, elig = utility(CM, afold, sel, m, cand)
            base = dict(dataset=ds, split=b, margin=m, n_sel=int(sel.sum()), n_sco=int(sco.sum()))
            if not det:
                rows.append({**base, "category": "utility-undetermined"}); continue
            E = [cand[k] for k in np.flatnonzero(elig)]
            if not E:
                rows.append({**base, "category": "no-eligible"}); continue
            ref_i, ref_tie = pick({i: Ts[i, 3] for i in E}, E)
            det_e, elig_e = utility(CM, afold, sco, m, cand)
            for r in SELECT:
                j = list(REG).index(r)
                ch, tie = pick({i: Ts[i, j] for i in E}, E)
                rows.append({**base, "category": "evaluable", "regime": r, "n_eligible": len(E),
                             "choice": conds[ch], "ref_choice": conds[ref_i], "same_choice": ch == ref_i,
                             "tie_regime": tie, "tie_ref": ref_tie,
                             "excess": Te[ch, 3] - Te[ref_i, 3], "misstatement": Te[ch, 3] - Te[ch, j],
                             "score_util_measurable": det_e,
                             "choice_violates": (None if not det_e else not elig_e[cand.index(ch)]),
                             "ref_violates": (None if not det_e else not elig_e[cand.index(ref_i)])})
    return pd.DataFrame(rows)


def summarise(df):
    out = []
    for (ds, m), g in df.groupby(["dataset", "margin"]):
        att = g.split.nunique()
        cat = g.drop_duplicates("split").category.value_counts()
        ev = g[g.category == "evaluable"]
        for r, e in ev.groupby("regime"):
            x = e.excess.values; mu = e[e.score_util_measurable]
            out.append(dict(dataset=ds, margin=m, regime=r, attempted=att,
                            evaluable=int(cat.get("evaluable", 0)),
                            util_undetermined=int(cat.get("utility-undetermined", 0)),
                            no_eligible=int(cat.get("no-eligible", 0)),
                            same_choice=e.same_choice.mean(), ties=int((e.tie_regime | e.tie_ref).sum()),
                            excess_mean=x.mean(), excess_median=np.median(x),
                            excess_p2_5=np.percentile(x, 2.5), excess_p97_5=np.percentile(x, 97.5),
                            P_excess_gt0=(x > 0).mean(), P_excess_lt0=(x < 0).mean(), P_excess_gt2=(x > 2).mean(),
                            mis_median=np.median(e.misstatement), mis_p2_5=np.percentile(e.misstatement, 2.5),
                            mis_p97_5=np.percentile(e.misstatement, 97.5),
                            util_measurable=len(mu),
                            choice_violation_rate=(mu.choice_violates.astype(float).mean() if len(mu) else np.nan),
                            ref_violation_rate=(mu.ref_violates.astype(float).mean() if len(mu) else np.nan)))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261205)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    df = pd.concat([run(ds, a.splits, rng) for ds in DATASETS], ignore_index=True)
    df.to_csv(ROOT / "selection_procedure_split_rows.csv.gz", index=False)
    sm = summarise(df)
    sm.round(3).to_csv(ROOT / "selection_procedure_split.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print("EXPLORATORY. Conditional on the fitted models. Ranges are split-sensitivity ranges over overlapping "
          "half-splits, not confidence intervals.")
    print(sm.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
