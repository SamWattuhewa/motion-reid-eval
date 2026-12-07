"""Calibration v2 for the H1 decision (PHASE2_PROTOCOL.md section 10, item 4). Synthetic counts only.

Tests candidate component levels a_X = 0.0125 (cost) and a_M = 0.025 (misstatement) at the null boundary.
Acceptance criterion (fixed in the protocol before running): for EVERY null scenario, the one-sided 95%
Clopper-Pearson upper bound on the PASS rejection frequency is <= 0.025.

Generator: accuracy (points) of participant p for candidate c under regime g = mu[c, g] + u_p + v[c, g, p];
u ~ N(0, 8) shared by all candidates, v ~ N(0, sd_v); windows per participant n[g, p] ~ U(profile range), fixed across
seeds and candidates; correct counts binomial per seed (5 seeds). Regime 0 = A1-random, 1 = A2-held.
True value of a scenario = expectation of the point statistic at that sample size (simulated, with standard error).

Usage (Kaggle CPU):  python code/h1_calibration_v2.py --workers 4
Smoke test (local):  py -I code/h1_calibration_v2.py --smoke
"""
from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import beta

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h1_crossfit as H  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "synthetic"
BASE = 20261210
SEEDS, SD_U = 5, 8.0
PROFILES = {"hapt": (30, 8, (85, 124), (69, 205)),
            "motionsense": (24, 7, (232, 330), (160, 267)),
            "wisdm": (51, 4, (658, 779), (704, 836))}
FILL = (70.0, 70.0)                       # non-competitive candidates (A1, A2)
LEVEL_X, LEVEL_M, TARGET = H.A_X, H.A_M, 0.025


# ------------------------------------------------------------------ scenarios
def build(kind, profile, d):
    """-> mu (C, 2), sd_v. d is the scenario's shift parameter (tuned to hit the target)."""
    P, C, _, _ = PROFILES[profile]
    mu = np.tile(np.array(FILL), (C, 1))
    if kind == "X_det":                              # naive c0, reference c1; selection near-deterministic
        mu[0] = (30, 50 + d); mu[1] = (45, 50)
        return mu, 0.0
    if kind == "X_unst":                             # near-tied naive group and near-tied reference group
        k = 3 if C >= 5 else 2
        for j in range(k):
            mu[j] = (30 + 0.5 * j, 50 + d + 1.5 * j)
        for j in range(2):
            mu[k + j] = (45, 50 + 0.5 * j)
        return mu, 5.0
    if kind in ("M_pos", "M_neg", "M_in"):           # same candidate chosen by both procedures (X = 0)
        s = -1.0 if kind == "M_neg" else 1.0
        mu[0] = (45 - s * d, 45)
        return mu, None                              # sd_v set by the scenario entry
    if kind == "M_unst":                             # near-tied naive group whose misstatements differ
        for j, (a1, a2) in enumerate(((40.0, 45.6), (40.3, 45.0), (40.6, 44.4))):
            mu[j] = (a1 - d, a2)                     # M about 5.6, 4.7, 3.8 (+ d); reference picks the third
        return mu, 3.0
    if kind == "power":                              # X about 0.5, M about 8
        mu[0] = (37, 45.5); mu[1] = (50, 45)
        return mu, 3.0
    raise ValueError(kind)


# name, kind, profile, target ("X" or "M", value) or None, sd_v override, null?
SCENARIOS = [
    ("a_X_det_hapt", "X_det", "hapt", ("X", 2.0), None, True),
    ("a_X_det_motionsense", "X_det", "motionsense", ("X", 2.0), None, True),
    ("a_X_det_wisdm", "X_det", "wisdm", ("X", 2.0), None, True),
    ("b_X_unst_hapt", "X_unst", "hapt", ("X", 2.0), None, True),
    ("b_X_unst_motionsense", "X_unst", "motionsense", ("X", 2.0), None, True),
    ("b_X_unst_wisdm", "X_unst", "wisdm", ("X", 2.0), None, True),
    ("c_X_unst_hapt_2.10", "X_unst", "hapt", ("X", 2.10), None, True),
    ("c_X_unst_hapt_2.25", "X_unst", "hapt", ("X", 2.25), None, True),
    ("d_M_pos_hapt_sd3", "M_pos", "hapt", ("M", 5.0), 3.0, True),
    ("d_M_neg_hapt_sd3", "M_neg", "hapt", ("M", -5.0), 3.0, True),
    ("d_M_pos_motionsense_sd8", "M_pos", "motionsense", ("M", 5.0), 8.0, True),
    ("d_M_neg_motionsense_sd8", "M_neg", "motionsense", ("M", -5.0), 8.0, True),
    ("e_M_unst_hapt", "M_unst", "hapt", ("M", 5.0), None, True),
    ("f_M_in_hapt_4.75", "M_in", "hapt", ("M", 4.75), 3.0, True),
    ("power_hapt", "power", "hapt", None, None, False),
    ("power_motionsense", "power", "motionsense", None, None, False),
]


def simulate(rng, mu, sd_v, profile):
    P, C, r1, r2 = PROFILES[profile]
    n = np.stack([rng.integers(r1[0], r1[1] + 1, P), rng.integers(r2[0], r2[1] + 1, P)]).astype(float)  # (2, P)
    u = rng.normal(0, SD_U, P)
    v = rng.normal(0, sd_v, (C, 2, P)) if sd_v > 0 else np.zeros((C, 2, P))
    p = np.clip(mu[:, :, None] + u + v, 1, 99) / 100
    nn = np.broadcast_to(n[None, :, None, :], (C, 2, SEEDS, P))
    K = rng.binomial(nn.astype(int), np.broadcast_to(p[:, :, None, :], (C, 2, SEEDS, P))).astype(float)
    return K, nn.copy()


def _scen(entry, d):
    name, kind, prof, target, sd_over, _ = entry
    mu, sd_v = build(kind, prof, d)
    return mu, (sd_over if sd_over is not None else sd_v), prof


# ------------------------------------------------------------------ truth and tuning
def truth(entry, d, n, seed):
    mu, sd_v, prof = _scen(entry, d)
    P, C = PROFILES[prof][:2]
    rng = np.random.default_rng(seed)
    xs, ms = np.empty(n), np.empty(n)
    for i in range(n):
        K, N = simulate(rng, mu, sd_v, prof)
        r = H.point(K, N, np.arange(C), np.arange(P), R=20, seed=int(rng.integers(1 << 31)))
        xs[i], ms[i] = r["X"], r["M"]
    return xs.mean(), xs.std(ddof=1) / np.sqrt(n), ms.mean(), ms.std(ddof=1) / np.sqrt(n)


def initial_d(entry):
    kind, tgt = entry[1], entry[3]
    if kind in ("X_det", "X_unst"):
        return tgt[1]
    if kind in ("M_pos", "M_neg", "M_in"):
        return abs(tgt[1])
    return 0.0


def tune(entry, n_tune, n_final, seed):
    """Find d so that the simulated truth equals the target within 2 standard errors.
    Slope from two evaluations 1 apart (n_tune runs each), then Newton-type corrections with n_final runs each.
    The returned truth is always the estimate made AT the returned d."""
    if entry[3] is None:
        tx, sx, tm, sm = truth(entry, 0.0, n_final, seed)
        return 0.0, tx, sx, tm, sm, True
    which, tgt = entry[3]
    pick = (lambda r: (r[0], r[1])) if which == "X" else (lambda r: (r[2], r[3]))
    d = initial_d(entry)
    lo, hi = pick(truth(entry, d - 0.5, n_tune, seed))[0], pick(truth(entry, d + 0.5, n_tune, seed + 1))[0]
    slope = hi - lo
    if abs(slope) < 0.2:                                   # flat or noisy: fall back to the construction's sign
        slope = -1.0 if entry[1] in ("M_neg", "M_unst") else 1.0
    if entry[1] == "M_unst":                               # M increases with d there by construction
        slope = abs(slope)
    d = d - ((lo + hi) / 2 - tgt) / slope
    for it in range(5):
        r = truth(entry, d, n_final, seed + 10 + it)
        val, se = pick(r)
        if abs(val - tgt) <= 2 * se:
            return (d, *r, True)
        d_next = d - (val - tgt) / slope
        if it == 4:
            return (d, *r, False)
        d = d_next


# ------------------------------------------------------------------ rejection runs
def _chunk(args):
    entry, d, n, seed, B, R = args
    mu, sd_v, prof = _scen(entry, d)
    P, C = PROFILES[prof][:2]
    rng = np.random.default_rng(seed)
    keys = ("cost", "mis", "pass", "cost_v1_025", "mis_v1_025", "pass_v1_025", "cost_v1_05", "mis_v1_05",
            "pass_v1_05")
    out = dict.fromkeys(keys, 0)
    out["ties"] = 0
    for _ in range(n):
        K, N = simulate(rng, mu, sd_v, prof)
        ids = np.arange(P)
        bt = H.bootstrap(K, N, np.arange(C), ids, B=B, R=R, seed=int(rng.integers(1 << 31)))
        out["ties"] += H.point(K, N, np.arange(C), ids, R=R, seed=int(rng.integers(1 << 31)))["ties"]
        for tag, ax, am in (("", LEVEL_X, LEVEL_M), ("_v1_025", 0.025, 0.025), ("_v1_05", 0.05, 0.05)):
            dd = H.decide(bt["Xb"], bt["Mb"], ax, am)
            out["cost" + tag] += dd["cost_ok"]; out["mis" + tag] += dd["mis_ok"]; out["pass" + tag] += dd["pass"]
    return out


def _rcheck(args):
    entry, d, n, seed, B = args
    mu, sd_v, prof = _scen(entry, d)
    P, C = PROFILES[prof][:2]
    rng = np.random.default_rng(seed)
    diff, dx, dm = 0, [], []
    for _ in range(n):
        K, N = simulate(rng, mu, sd_v, prof)
        ids, s = np.arange(P), int(rng.integers(1 << 31))
        dec = [H.decide(*(lambda b: (b["Xb"], b["Mb"]))(H.bootstrap(K, N, np.arange(C), ids, B=B, R=R, seed=s)),
                        LEVEL_X, LEVEL_M)["pass"] for R in (100, 400)]
        diff += dec[0] != dec[1]
        p1, p4 = H.point(K, N, np.arange(C), ids, R=100), H.point(K, N, np.arange(C), ids, R=400)
        dx.append(abs(p1["X"] - p4["X"])); dm.append(abs(p1["M"] - p4["M"]))
    return diff, dx, dm


def cp_upper(x, n, conf=0.95):
    return 1.0 if x >= n else float(beta.ppf(conf, x + 1, n - x))


def split(n, k):
    return [n // k + (1 if i < n % k else 0) for i in range(k)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--sims", type=int, default=2000)
    ap.add_argument("--power-sims", type=int, default=500)
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--R", type=int, default=100)
    ap.add_argument("--n-tune", type=int, default=4000)
    ap.add_argument("--n-truth", type=int, default=20000)
    ap.add_argument("--rcheck", type=int, default=300)
    ap.add_argument("--only", default="")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    if a.smoke:
        a.sims, a.power_sims, a.B, a.n_tune, a.n_truth, a.rcheck = 8, 4, 200, 200, 400, 4
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = "_smoke" if a.smoke else ""
    t0 = time.time()
    lines = [f"h1 calibration v2: levels a_X={LEVEL_X}, a_M={LEVEL_M}; sims={a.sims} (power {a.power_sims}), B={a.B}, "
             f"R={a.R}, truth runs={a.n_truth}; criterion: CP 95% upper bound of PASS rejection <= {TARGET} "
             f"for every null scenario"]
    rows = []
    pool = Pool(a.workers) if a.workers > 1 else None
    mapper = pool.map if pool else map
    tuned = {}
    for k, entry in enumerate(SCENARIOS):
        if a.only and a.only not in entry[0]:
            continue
        d, tx, sx, tm, sm, ok = tune(entry, a.n_tune, a.n_truth, BASE + 1000 * k)
        tuned[entry[0]] = d
        n = a.sims if entry[5] else a.power_sims
        seeds = np.random.SeedSequence([BASE, k]).spawn(max(1, a.workers))
        jobs = [(entry, d, m, int(s.generate_state(1)[0]), a.B, a.R) for m, s in zip(split(n, len(seeds)), seeds)]
        res = list(mapper(_chunk, jobs))
        tot = {key: sum(r[key] for r in res) for key in res[0]}
        ub = cp_upper(tot["pass"], n)
        ub_mis = cp_upper(tot["mis"], n) if entry[3] and entry[3][0] == "M" else None
        ub_cost = cp_upper(tot["cost"], n) if entry[3] and entry[3][0] == "X" else None
        row = dict(scenario=entry[0], null=entry[5], d=round(d, 4), truth_X=tx, se_X=sx, truth_M=tm, se_M=sm,
                   tuned_within_2se=ok, n=n, ties=tot["ties"],
                   **{f"rate_{key}": tot[key] / n for key in tot if key != "ties"}, pass_cp_upper95=ub, component_cp_upper95=ub_mis if ub_mis is not None else ub_cost,
                   criterion_met=(ub <= TARGET) if entry[5] else None)
        rows.append(row)
        lines.append(f"{entry[0]}: d={d:.3f}, truth X={tx:.3f} (se {sx:.3f}), M={tm:.3f} (se {sm:.3f}), "
                     f"tuned={'yes' if ok else 'NO'}; PASS {tot['pass']}/{n} = {tot['pass'] / n:.4f}, CP upper "
                     f"{ub:.4f}; cost {tot['cost'] / n:.4f}, mis {tot['mis'] / n:.4f}, null-component CP upper "
                     f"{(ub_mis if ub_mis is not None else ub_cost) or float('nan'):.4f}; v1 0.025 PASS "
                     f"{tot['pass_v1_025'] / n:.4f}; v1 0.05 PASS {tot['pass_v1_05'] / n:.4f}; ties {tot['ties']}"
                     + ("" if not entry[5] else f"; criterion {'MET' if ub <= TARGET else 'NOT MET'}"))
        print(lines[-1], flush=True)
    # number of halvings
    for name in ("b_X_unst_hapt", "d_M_pos_hapt_sd3"):
        if a.only and a.only not in name:
            continue
        entry = next(e for e in SCENARIOS if e[0] == name)
        k = SCENARIOS.index(entry)
        seeds = np.random.SeedSequence([BASE + 1, k]).spawn(max(1, a.workers))
        jobs = [(entry, tuned[name], m, int(s.generate_state(1)[0]), a.B) for m, s in zip(split(a.rcheck, len(seeds)),
                                                                                           seeds)]
        res = list(mapper(_rcheck, jobs))
        diff = sum(r[0] for r in res); dx = sum((r[1] for r in res), []); dm = sum((r[2] for r in res), [])
        ub = cp_upper(diff, a.rcheck)
        lines.append(f"R check {name}: PASS differs R=100 vs 400 in {diff}/{a.rcheck}, CP upper {ub:.4f} -> "
                     f"{'keep R=100' if ub <= 0.02 else 'adopt R=400'}; point |dX| max {max(dx):.3f} mean "
                     f"{np.mean(dx):.3f}; |dM| max {max(dm):.3f}")
        print(lines[-1], flush=True)
    if pool:
        pool.close()
    nulls = [r for r in rows if r["null"]]
    if nulls:
        allmet = all(r["criterion_met"] for r in nulls) and all(r["tuned_within_2se"] for r in nulls)
        lines.append(f"OVERALL: {'criterion MET for every null scenario' if allmet else 'criterion NOT met'} "
                     f"({sum(bool(r['criterion_met']) for r in nulls)}/{len(nulls)} met)")
    lines.append(f"elapsed {time.time() - t0:.0f} s")
    import pandas as pd
    pd.DataFrame(rows).to_csv(out / f"h1_calibration_v2{tag}.csv", index=False)
    (out / f"h1_calibration_v2{tag}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[-2:]))


if __name__ == "__main__":
    main()
