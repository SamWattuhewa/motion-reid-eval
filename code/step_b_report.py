"""Step B controls report (protocol/STEP_B_CONTROLS.md v2). DESCRIPTIVE: no pass/fail criterion, no input to the
frozen Phase 2 decision rule. Reads the per-participant outputs of the four Kaggle runs in results/step_b/*/step_b/
and the Phase 1 summaries (results/confirm/summaries) for the environment checks. Light numpy; no model is trained.

Accuracy of an arm in one seed = pooled over participants (sum correct / sum windows); arms are averaged over seeds 0-4
(B1 subsamples: averaged over draws within seed first). Intervals: paired participant-cluster percentile bootstrap,
B = 2000, seed 20261208, conditional on the fitted models (the same participants resampled in every arm and seed).
Usage: py -I code/step_b_report.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SB = ROOT / "results" / "step_b"
P1 = ROOT / "results" / "confirm" / "summaries"
OUT = ROOT / "results" / "step_b_report.txt"
B, SEED_BOOT = 2000, 20261208
DATASETS = ("hapt", "motionsense", "wisdm_watch")
SEEDS = range(5)
METRICS = {"top-1": ("n_top1_correct", "n_windows"), "top-5": ("n_top5_hit", "n_windows"),
           "recording": ("n_groups_correct", "n_groups")}
ORDER = ["P1_downsample_25", "P1_downsample_10", "P1_downsample_5", "P1_downsample_2", "P3_quantise_64",
         "P3_quantise_16", "P3_quantise_4", "P4_noise_0.1", "P4_noise_0.25", "P4_noise_0.5", "P4_noise_1.0"]
ELIG3 = {"hapt": ["P1_downsample_25", "P1_downsample_10", "P1_downsample_5", "P3_quantise_64", "P3_quantise_16",
                  "P4_noise_0.1", "P4_noise_0.25", "P4_noise_0.5"],
         "motionsense": ["P1_downsample_25", "P1_downsample_10", "P3_quantise_64", "P3_quantise_16", "P4_noise_0.1",
                         "P4_noise_0.25", "P4_noise_0.5"],
         "wisdm_watch": ["P1_downsample_10", "P3_quantise_64", "P3_quantise_16", "P4_noise_0.1"]}


def load(kind: str) -> pd.DataFrame:
    fs = sorted(SB.glob(f"*/step_b/{kind}"))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def cube(d: pd.DataFrame, keys: list, subj: np.ndarray, num: str, den: str):
    """-> {key tuple: (C[seed, subj], N[seed, subj])}; draws are kept as separate keys."""
    out = {}
    for k, g in d.groupby(keys):
        k = k if isinstance(k, tuple) else (k,)
        C, N = np.zeros((5, len(subj))), np.zeros((5, len(subj)))
        for r in g.itertuples(index=False):
            p = np.searchsorted(subj, r.subject)
            C[r.seed, p], N[r.seed, p] = getattr(r, num), getattr(r, den)
        out[k] = (C, N)
    return out


def acc(C, N, w=None):
    """Seed-mean pooled accuracy; w = participant weights [b, subj] (bootstrap counts) or None."""
    if w is None:
        return float(np.mean(C.sum(1) / N.sum(1)))
    return np.mean((w @ C.T) / (w @ N.T), axis=1)      # [b]


def weights(n, rng):
    return np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(B)]).astype(float)


def ci(x):
    return np.percentile(x, [2.5, 97.5])


def fmt(pt, lohi):
    return f"{100 * pt:+.1f} [{100 * lohi[0]:+.1f}, {100 * lohi[1]:+.1f}]"


# --------------------------------------------------------------------------------------------------- B1
def b1(lines, rng):
    d = load("b1_*_participants.csv")
    lines += ["== B1 size-matched control (raw; random-split test windows; percentage points)",
              "full - subsample: training size and subsampling; subsample - purged: overlap removal plus temporal "
              "proximity and distribution differences at matched size and stratum mix (not a pure overlap effect)."]
    for ds in DATASETS:
        x = d[d.dataset == ds]
        subj = np.array(sorted(x.subject.unique()))
        W = weights(len(subj), rng)
        chk = json.loads(next(SB.glob(f"*/step_b/b1_{ds}_checks.json")).read_text())["preflight"]
        lines.append(f"{ds}: n={len(subj)} participants, removed by preflight {chk['removed']}, chance "
                     f"{100 * chk['chance']:.1f}%")
        for m, (num, den) in METRICS.items():
            cb = cube(x, ["arm", "draw"], subj, num, den)
            full, pur = cb[("full", 0)], cb[("purged", 0)]
            subs = [cb[("size_matched", k)] for k in range(3)]

            def sub_acc(w=None):
                return np.mean([acc(*s, w) for s in subs], axis=0)

            pf, pp, ps = acc(*full), acc(*pur), sub_acc()
            bf, bp, bs = acc(*full, W), acc(*pur, W), sub_acc(W)
            per_seed = np.array([[s[0][i].sum() / s[1][i].sum() for s in subs] for i in SEEDS])
            rng_draw = (per_seed.max(1) - per_seed.min(1)).max()
            lines.append(f"  {m}: full {100 * pf:.1f}, size-matched {100 * ps:.1f}, purged {100 * pp:.1f}; "
                         f"full-subsample {fmt(pf - ps, ci(bf - bs))}; subsample-purged {fmt(ps - pp, ci(bs - bp))}; "
                         f"largest between-draw range within a seed {100 * rng_draw:.1f}")
        st = load(f"b1_{ds}_strata.csv")
        piv = st.pivot_table(index=["seed", "subject", "activity"], columns=["arm", "draw"], values="n_train")
        same = all((piv[("size_matched", k)] == piv[("purged", 0)]).all() for k in range(3))
        lines.append(f"  check: size-matched counts equal purged counts in every stratum, seed and draw: {same}")
        env(lines, x, ds, {"full": "random", "purged": "random-purged"}, "A1", "P0_raw")
    lines.append("")


def env(lines, x, ds, arm_split, who, cond_filter=None):
    """Environment check: Step B arm vs Phase 1 per-participant top-1 counts (same split, seed, condition)."""
    p1 = pd.read_csv(P1 / f"{ds}_reid.csv")
    p1 = p1[p1.who == who]
    for arm, sp in arm_split.items():
        a = x[(x.arm == arm) & (x.draw == 0)]
        if cond_filter:
            a = a[a.condition == cond_filter]
        q = p1[p1.split == sp] if sp != "heldout" else p1[p1.split.str.startswith("heldout")]
        m = a.merge(q, on=["condition", "seed", "subject"], suffixes=("", "_p1"))
        eq_n = (m.n_windows == m.n_windows_p1).all()
        dif = (m.n_top1_correct - m.n_top1_correct_p1).abs()
        tot = 100 * (m.n_top1_correct.sum() - m.n_top1_correct_p1.sum()) / m.n_windows.sum()
        lines.append(f"  environment check, {arm} vs Phase 1 {who} {sp}: {len(m)}/{len(a)} participant rows matched, "
                     f"test windows identical {eq_n}, identical top-1 counts {(dif == 0).mean():.3f} of rows, "
                     f"pooled top-1 difference {tot:+.2f} pp")


# --------------------------------------------------------------------------------------------------- B2
def b2(lines, rng):
    d = load("b2_*_participants.csv")
    lines += ["== B2 within-session temporal-block control (raw; common pool; random minus temporal, percentage "
              "points)", "Not a clean random/temporal/session decomposition (test windows, activity coverage and "
              "training size differ). Phase 1 session-separated raw results are shown beside, not differenced."]
    p1row = {}
    for ds in ("hapt", "motionsense"):
        x = d[d.dataset == ds]
        subj = np.array(sorted(x.subject.unique()))
        W = weights(len(subj), rng)
        c = json.loads(next(SB.glob(f"*/step_b/b2_{ds}_checks.json")).read_text())
        t = c["temporal"]
        ov = [v["overlap_share"] for v in c["random"].values()]
        lines.append(f"{ds}: pool {c['n_pool']} participants, {c['pool_segments']} segments, removed "
                     f"{c['removed_participants']}; temporal arm overlap windows {t['overlap_windows']}, chronology "
                     f"violations {t['chronology_violations']}, segments without windows on both sides "
                     f"{t['coverage']['segments_without_both_sides']}; random arm share of test windows overlapping "
                     f"training {min(ov):.3f}-{max(ov):.3f} across seeds")
        f = pd.read_csv(next(SB.glob(f"*/step_b/b2_{ds}_fits.csv")))
        nt = f.groupby("arm")[["n_train", "n_test"]].mean().round(0).astype(int).to_dict("index")
        lines.append(f"  mean training/test windows: random {nt['random']['n_train']}/{nt['random']['n_test']}, "
                     f"temporal {nt['temporal']['n_train']}/{nt['temporal']['n_test']}")
        p1 = pd.read_csv(P1 / f"{ds}_reid.csv")
        p1 = p1[(p1.who == "A1") & (p1.condition == "P0_raw")]
        for m, (num, den) in METRICS.items():
            cb = cube(x, ["arm"], subj, num, den)
            r, tm = cb[("random",)], cb[("temporal",)]
            pr, pt = acc(*r), acc(*tm)
            h = p1[p1.split.str.startswith("heldout")]
            ph = float((h.groupby("seed")[num].sum() / h.groupby("seed")[den].sum()).mean())
            p1row[(ds, m)] = ph
            lines.append(f"  {m}: random {100 * pr:.1f}, temporal {100 * pt:.1f}; random-temporal "
                         f"{fmt(pr - pt, ci(acc(*r, W) - acc(*tm, W)))}; Phase 1 raw session-separated "
                         f"{100 * ph:.1f} (all trials, different data)")
    lines.append("")


# --------------------------------------------------------------------------------------------------- B3
def b3(lines, rng):
    d = load("b3_*_participants.csv")
    lines += ["== B3 training-only versus transductive scaling (A2-held; percentage points, training-only minus "
              "transductive)", "Utility is not recomputed: the candidate comparison is a fixed-set risk sensitivity "
              "within the Phase 1 3-point eligible set, not a newly validated utility-constrained choice. Downsample "
              "candidates do not use the scale and keep their Phase 1 values in both arms. Risk = seed-mean pooled "
              "top-1; ties by the frozen order."]
    for ds in DATASETS:
        x = d[d.dataset == ds]
        subj = np.array(sorted(x.subject.unique()))
        W = weights(len(subj), rng)
        c = json.loads(next(SB.glob(f"*/step_b/b3_{ds}_checks.json")).read_text())
        lines.append(f"{ds}: n={len(subj)}, held-out kind {c['heldout_kind']}, training-only scale support "
                     f"{c['training_support_samples']:,} of {c['all_samples']:,} samples")
        num, den = METRICS["top-1"]
        cb = cube(x, ["arm", "condition"], subj, num, den)
        conds = [cn for cn in ORDER if ("transductive", cn) in cb]
        risk = {"transductive": {}, "training_only": {}}
        for cn in conds:
            t, o = cb[("transductive", cn)], cb[("training_only", cn)]
            risk["transductive"][cn], risk["training_only"][cn] = acc(*t), acc(*o)
            dd = acc(*o, W) - acc(*t, W)
            recs = []
            for m in ("top-5", "recording"):
                cm = cube(x[x.condition == cn], ["arm"], subj, *METRICS[m])
                recs.append(f"{m} {fmt(acc(*cm[('training_only',)]) - acc(*cm[('transductive',)]), ci(acc(*cm[('training_only',)], W) - acc(*cm[('transductive',)], W)))}")
            lines.append(f"  {cn}: transductive {100 * acc(*t):.1f}, training-only {100 * acc(*o):.1f}; top-1 "
                         f"{fmt(acc(*o) - acc(*t), ci(dd))}; {'; '.join(recs)}")
        p1 = pd.read_csv(P1 / f"{ds}_reid.csv")
        h = p1[(p1.who == "A2") & p1.split.str.startswith("heldout")]
        for cn in ELIG3[ds]:
            if cn.startswith("P1_"):
                g = h[h.condition == cn]
                v = float((g.groupby("seed").n_top1_correct.sum() / g.groupby("seed").n_windows.sum()).mean())
                risk["transductive"][cn] = risk["training_only"][cn] = v
        for arm in ("transductive", "training_only"):
            el = [cn for cn in ORDER if cn in ELIG3[ds]]
            best = min(el, key=lambda cn: (round(risk[arm][cn], 12), el.index(cn)))
            lines.append(f"  risk-minimising eligible candidate, {arm}: {best} ({100 * risk[arm][best]:.1f}% top-1)")
        env(lines, x, ds, {"transductive": "heldout"}, "A2")
    lines.append("")


def main():
    rng = np.random.default_rng(SEED_BOOT)
    f = load("*_fits.csv")
    lines = ["Step B controls report: DESCRIPTIVE (STEP_B_CONTROLS.md v2); no pass/fail, separate from the frozen "
             "Phase 2 decision rule. RF attacker, raw Phase 1 features.",
             f"Fits: {len(f)} ({f.groupby('control').size().to_dict()}), status {f.status.value_counts().to_dict()}, "
             f"retried {(f.attempts > 1).sum()}.",
             f"Intervals: paired participant-cluster percentile bootstrap, B={B}, seed {SEED_BOOT}, conditional on the "
             "fitted models.", ""]
    b1(lines, rng)
    b2(lines, rng)
    b3(lines, rng)
    txt = "\n".join(lines)
    OUT.write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
