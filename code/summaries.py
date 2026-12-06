"""Readers for the per-participant summary tables in results/confirm/summaries (written by export_summaries.py)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DIR = Path(__file__).resolve().parents[1] / "results" / "confirm" / "summaries"


def _split_rows(r: pd.DataFrame, sp: str) -> pd.DataFrame:
    """sp 'random' = the unpurged random split only; sp 'heldout' = the dataset's held-out split."""
    return r[r.split == "random"] if sp == "random" else r[r.split.str.startswith("heldout")]


def reid_counts(ds: str, conds: list[str], regimes: dict, seeds, column: str = "n_top1_correct",
                total: str = "n_windows"):
    """-> subjects, correct[cond, regime, seed, subj], n[cond, regime, seed, subj].

    regimes: {name: (who, split)}. Default counts are windows and top-1 hits; pass column='n_top5_hit' for top-5,
    or column='n_groups_correct', total='n_groups' for recording-group accuracy.
    """
    r = pd.read_csv(DIR / f"{ds}_reid.csv")
    r = r[r.condition.isin(conds)]
    parts = []
    for name, (who, sp) in regimes.items():
        x = _split_rows(r[r.who == who], sp)
        assert x.split.nunique() == 1, (ds, name, x.split.unique())
        parts.append(x.assign(regime=name))
    r = pd.concat(parts)
    subj = np.array(sorted(r.loc[r[total] > 0, "subject"].unique()))
    C = np.zeros((len(conds), len(regimes), len(list(seeds)), len(subj)))
    N = np.zeros_like(C)
    ci = {c: i for i, c in enumerate(conds)}
    ri = {g: j for j, g in enumerate(regimes)}
    si = {s: k for k, s in enumerate(seeds)}
    for row in r.itertuples(index=False):
        p = np.searchsorted(subj, row.subject)
        C[ci[row.condition], ri[row.regime], si[row.seed], p] = getattr(row, column)
        N[ci[row.condition], ri[row.regime], si[row.seed], p] = getattr(row, total)
    seen = r.groupby(["condition", "regime", "seed"]).size()
    assert len(seen) == len(conds) * len(regimes) * len(si), f"{ds}: missing condition/regime/seed rows"
    return subj, C, N


def activity_confusion(ds: str, conds: list[str], subj: np.ndarray, seeds):
    """-> labels, CM[cond, seed, subj, true, pred], afold[seed, subj] (activity-fold membership)."""
    a = pd.read_csv(DIR / f"{ds}_activity.csv", dtype={"y_true": str, "y_pred": str},
                    keep_default_na=False)
    a = a[a.condition.isin(conds)]
    assert set(a.subject) <= set(subj.tolist()), f"{ds}: activity participant missing from re-identification table"
    lab = np.array(sorted(set(a.y_true) | set(a.y_pred)))
    seeds = list(seeds)
    CM = np.zeros((len(conds), len(seeds), len(subj), len(lab), len(lab)))
    ci = {c: i for i, c in enumerate(conds)}
    si = {s: k for k, s in enumerate(seeds)}
    np.add.at(CM, (a.condition.map(ci).values, a.seed.map(si).values, np.searchsorted(subj, a.subject.values),
                   np.searchsorted(lab, a.y_true.values), np.searchsorted(lab, a.y_pred.values)), a["count"].values)
    afold = np.zeros((len(seeds), len(subj)), bool)
    for k, s in enumerate(seeds):
        members = None
        for c in conds:
            m = np.zeros(len(subj), bool)
            m[np.searchsorted(subj, a[(a.condition == c) & (a.seed == s)].subject.unique())] = True
            if members is None:
                members = m
            else:
                assert (members == m).all(), f"{ds}: activity fold differs across protections in seed {s}"
        afold[k] = members
    return lab, CM, afold
