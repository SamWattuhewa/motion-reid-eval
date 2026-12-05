"""Participant-cluster uncertainty. Light: numpy on saved predictions, no training.

Paired participant-cluster bootstrap: each replicate resamples PARTICIPANTS with replacement and applies the same
participant weights to every protection, regime and seed, so pairing across protections/regimes is preserved.
Window-level top-1 per (condition, regime, seed) = weighted correct windows / weighted windows; then averaged over
the 5 seeds (as in the analyses). Selections (naive choice, attacker-only choice, A2-held best, WISDM pair) are
HELD FIXED at the point-estimate choices: intervals are CONDITIONAL ON THOSE SELECTIONS and do not account for
choosing winners from the same data.

Reported at the pre-specified margins (3, 5 F1 pts), relative to the A2-held reference regime:
  naive-choice cost        A2held(choice_A1random) - A2held(best_A2held)
  attacker-only cost       A2held(choice_A2random) - A2held(best_A2held)
  risk misstatement        A2held(choice) - regime(choice), for the naive and attacker-only choices
  WISDM pair               A2held(noise 0.1) - A2held(quantise 16)
with 95% percentile intervals, P(> 0) and P(> 2 pts) over replicates. Separate questions: "above zero" vs "reliably
above the 2-point practical threshold" (the latter needs the lower bound above 2). Supplementary (not conditional on
the naive choice being best): share of replicates in which the fixed naive choice is still the A2-held best.
Usage: py -I code/participant_uncertainty.py [--B 2000]
"""
from __future__ import annotations

import argparse
import glob
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results" / "confirm"
REGIMES = {"A1-random": ("A1", "random"), "A2-random": ("A2", "random"), "A2-held": ("A2", "heldout")}
DATASETS = ["hapt", "motionsense", "wisdm_watch"]
SEEDS = range(5)


def load_counts(ds: str, conds: list[str]):
    """-> subjects, correct[cond, regime, seed, subj], n[cond, regime, seed, subj] (window counts)."""
    files = {}
    for z in glob.glob(str(ROOT / "*" / "preds_*.zip")):
        zf = zipfile.ZipFile(z)
        for name in zf.namelist():
            if name.startswith(ds + "/") and name.endswith(".npz"):
                files[name.split("/", 1)[1][:-4]] = (zf, name)
    per = {}
    subjects = set()
    for c in conds:
        for s in SEEDS:
            zf, name = files[f"{c}_s{s}"]
            d = np.load(io.BytesIO(zf.read(name)))
            for r, (who, sp) in REGIMES.items():
                key = [k for k in {k.rsplit("|", 1)[0] for k in d.keys()} if k.startswith(f"{who}|{sp}")
                       and (sp != "random" or k == f"{who}|random")]
                assert len(key) == 1, (c, s, r, key)
                yt, yp = d[f"{key[0]}|y_true"], d[f"{key[0]}|y_pred"]
                per[(c, r, s)] = (yt, yt == yp)
                subjects |= set(np.unique(yt).tolist())
    subj = np.array(sorted(subjects))
    C = np.zeros((len(conds), len(REGIMES), len(SEEDS), len(subj)))
    N = np.zeros_like(C)
    for i, c in enumerate(conds):
        for j, r in enumerate(REGIMES):
            for s in SEEDS:
                yt, ok = per[(c, r, s)]
                idx = np.searchsorted(subj, yt)
                C[i, j, s] = np.bincount(idx, weights=ok, minlength=len(subj))
                N[i, j, s] = np.bincount(idx, minlength=len(subj))
    return subj, C, N


def top1(C, N, W):
    """W: (B, S) participant weights -> (B, cond, regime) seed-mean window top-1 in percent."""
    num = np.einsum("bs,crks->bcrk", W, C)
    den = np.einsum("bs,crks->bcrk", W, N)
    return 100 * (num / den).mean(-1)


def summarise(x):
    return dict(est=x[0], lo=np.percentile(x[1:], 2.5), hi=np.percentile(x[1:], 97.5),
                p_gt0=(x[1:] > 0).mean(), p_gt2=(x[1:] > 2).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261205)
    a = ap.parse_args()
    dc = pd.read_csv(ROOT / "decision_cost.csv")
    grid = pd.concat(pd.read_csv(f) for f in glob.glob(str(ROOT / "*" / "grid_confirm_*.csv")))
    rng = np.random.default_rng(a.seed)
    rows, supp = [], []
    for ds in DATASETS:
        sel = dc[(dc.dataset == ds) & dc.limit.isin([3.0, 5.0])]
        # A1 exists only for format-keeping protections; every quantity here uses the common P1/P3/P4 set
        conds = sorted(c for c in set(grid[grid.dataset == ds].condition) if c.startswith(("P1_", "P3_", "P4_")))
        subj, C, N = load_counts(ds, conds)
        S = len(subj)
        W = np.vstack([np.ones(S), rng.multinomial(S, np.ones(S) / S, size=a.B)])   # row 0 = point estimate
        T = top1(C, N, W)                                                            # (B+1, cond, regime)
        # sanity: point estimate reproduces the CSV seed-mean top-1
        g = grid[(grid.dataset == ds) & (grid.who == "A2") & grid.split.str.startswith("heldout")]
        csv = 100 * g.groupby("condition").top1.mean()
        ref = T[0, :, 2]
        assert np.allclose(ref, csv.reindex(conds).values, atol=1e-6), "bootstrap point estimate != CSV"
        ci = {c: i for i, c in enumerate(conds)}
        R = {r: j for j, r in enumerate(REGIMES)}
        for lim in (3.0, 5.0):
            s = sel[sel.limit == lim].set_index("regime")
            best = s.loc["A1-random", "truth_best"]
            for reg in ("A1-random", "A2-random"):
                ch = s.loc[reg, "choice"]
                cost = T[:, ci[ch], R["A2-held"]] - T[:, ci[best], R["A2-held"]]
                mis = T[:, ci[ch], R["A2-held"]] - T[:, ci[ch], R[reg]]
                tag = "naive (A1-random)" if reg == "A1-random" else "attacker-only (A2-random)"
                rows.append(dict(dataset=ds, limit=lim, quantity=f"{tag} choice cost", choice=ch, ref_best=best,
                                 **summarise(cost)))
                rows.append(dict(dataset=ds, limit=lim, quantity=f"{tag} risk misstatement", choice=ch,
                                 ref_best=best, **summarise(mis)))
            # supplementary: is the fixed naive choice still the A2-held best among this limit's candidates?
            elig = elig_set(grid, ds, lim)
            cols = [ci[c] for c in elig]
            ch = s.loc["A1-random", "choice"]
            win = np.array(elig)[T[1:, cols, R["A2-held"]].argmin(1)]
            supp.append(dict(dataset=ds, limit=lim, naive_choice=ch, n_candidates=len(elig),
                             share_naive_choice_is_ref_best=(win == ch).mean(),
                             most_common_ref_best=pd.Series(win).value_counts().index[0]))
        if ds == "wisdm_watch":
            d = T[:, ci["P4_noise_0.1"], R["A2-held"]] - T[:, ci["P3_quantise_16"], R["A2-held"]]
            rows.append(dict(dataset=ds, limit=np.nan, quantity="A2-held noise 0.1 - quantise 16",
                             choice="P4_noise_0.1", ref_best="P3_quantise_16", **summarise(d)))
        print(f"{ds}: {S} participants, {len(conds)} conditions, B={a.B}", flush=True)
    out = pd.DataFrame(rows)
    out.round(3).to_csv(ROOT / "participant_uncertainty.csv", index=False)
    sp = pd.DataFrame(supp)
    sp.round(3).to_csv(ROOT / "participant_uncertainty_supplement.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nIntervals CONDITIONAL ON THE FIXED SELECTIONS (pp of window top-1; 95% percentile, paired participant "
          "bootstrap):")
    print(out.drop(columns=["ref_best"]).round(2).to_string(index=False))
    print("\nSupplementary: share of replicates where the fixed naive choice is still the A2-held best:")
    print(sp.round(3).to_string(index=False))


def elig_set(grid, ds, lim):
    """Same rule as rank_stability: F1 within `lim` of the same seed's raw in every seed, A1 defined (P1/P3/P4)."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import rank_stability as RS
    _, f1 = RS.tidy(grid)
    E, _ = RS.eligible(f1.xs(ds, level=0), list(SEEDS), lim)
    return [c for c in E if RS.a1_defined(c)]


if __name__ == "__main__":
    main()
