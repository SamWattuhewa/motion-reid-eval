"""Synthetic checks for h1_crossfit (PHASE2_PROTOCOL.md section 10). Synthetic counts only; no real outcomes.

Generator: P participants, 5 seeds, n windows per participant and seed; accuracy of participant p for candidate c
under regime g is mu[c, g] + u_p + v[c, g, p] (points), u ~ N(0, sd_u) shared by all candidates (positive
correlation, as paired real estimates), v ~ N(0, sd_v) interaction; counts are binomial per seed.
The "true" value of a scenario is the expectation of the cross-fitted point statistic at this sample size,
estimated by simulation (n_truth datasets), because selection on half-samples makes it depend on n.

Scenarios: X_null (E[mean X] tuned to 2, M large), M_null (X = 0, M = 5), M_null_het (sd_v = 8), tie (X_null with an
exact duplicate candidate), power (X = 0, M = 10). Reports rejection frequencies of each component and of PASS at
a = 0.025 and 0.05, with Monte Carlo standard errors, and the R = 100 vs R = 400 point difference.
Usage: py -I code/h1_calibration.py [--sims 200] [--B 300]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h1_crossfit as H  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "synthetic"


def simulate(rng, mu, P=30, S=5, n=150, sd_u=8.0, sd_v=3.0, dup=None):
    C = mu.shape[0]
    u = rng.normal(0, sd_u, P)
    v = rng.normal(0, sd_v, (C, 2, P))
    p = np.clip(mu[:, :, None] + u[None, None, :] + v, 1, 99) / 100
    K = rng.binomial(n, np.broadcast_to(p[:, :, None, :], (C, 2, S, P))).astype(float)
    if dup is not None:                       # exact duplicate of candidate dup[0] at index dup[1]
        K[dup[1]] = K[dup[0]]
    N = np.full_like(K, n)
    return K, N


def scenario(name, d=2.0):
    if name in ("X_null", "tie"):
        mu = np.array([[30, 50 + d], [45, 50], [45, 60], [45, 60]], float)
        return mu, ({"dup": (0, 3)} if name == "tie" else {})
    if name == "M_null":
        return np.array([[40, 45], [55, 60], [55, 60], [55, 60]], float), {}
    if name == "M_null_het":
        return np.array([[40, 45], [55, 60], [55, 60], [55, 60]], float), {"sd_v": 8.0}
    if name == "power":
        return np.array([[30, 40], [50, 55], [50, 55], [50, 55]], float), {}
    raise ValueError(name)


def truth(name, d, n_truth, seed):
    rng = np.random.default_rng(seed)
    mu, kw = scenario(name, d)
    xs, ms = [], []
    for _ in range(n_truth):
        K, N = simulate(rng, mu, **kw)
        r = H.point(K, N, np.arange(4), np.arange(K.shape[-1]), R=20, seed=int(rng.integers(1 << 31)))
        xs.append(r["X"]); ms.append(r["M"])
    return np.mean(xs), np.mean(ms)


def tune_d(n_truth=400):
    """d such that E[mean X] = 2 in the X_null scenario (linear interpolation on a grid)."""
    grid = [2.0, 2.4, 2.8, 3.2]
    ex = [truth("X_null", d, n_truth, 1000 + i)[0] for i, d in enumerate(grid)]
    d = float(np.interp(2.0, ex, grid))
    return d, list(zip(grid, ex))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=200)
    ap.add_argument("--B", type=int, default=300)
    ap.add_argument("--R", type=int, default=100)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [f"h1_crossfit synthetic calibration: sims={a.sims}, B={a.B} (protocol B=1000), "
             f"R={a.R}, P=30, 5 seeds, 150 windows/participant/seed"]
    t0 = time.time()
    d, grid = tune_d()
    lines.append(f"X_null tuning: E[mean X] by d: {[(g, round(e, 3)) for g, e in grid]} -> d = {d:.3f}")
    for name in ("X_null", "tie", "M_null", "M_null_het", "power"):
        mu, kw = scenario(name, d)
        tx, tm = truth(name, d, 1000, 7)
        rng = np.random.default_rng(20261208)
        rec = {k: 0 for k in ("cost025", "mis025", "pass025", "cost05", "mis05", "pass05")}
        ties = 0
        for _ in range(a.sims):
            K, N = simulate(rng, mu, **kw)
            ids = np.arange(K.shape[-1])
            bt = H.bootstrap(K, N, np.arange(4), ids, B=a.B, R=a.R, seed=int(rng.integers(1 << 31)))
            ties += H.point(K, N, np.arange(4), ids, R=a.R)["ties"]
            for lev, tag in ((0.025, "025"), (0.05, "05")):
                dd = H.decide(bt["Xb"], bt["Mb"], lev)
                rec["cost" + tag] += dd["cost_ok"]; rec["mis" + tag] += dd["mis_ok"]; rec["pass" + tag] += dd["pass"]
        fr = {k: v / a.sims for k, v in rec.items()}
        se = {k: np.sqrt(max(f, 1e-9) * (1 - f) / a.sims) for k, f in fr.items()}
        lines.append(f"{name}: true E[mean X]={tx:.3f}, E[mean M]={tm:.3f}; ties in point runs={ties}; "
                     + ", ".join(f"{k}={fr[k]:.3f} (se {se[k]:.3f})" for k in fr))
    # Monte Carlo accuracy of the point statistic: R = 100 vs R = 400
    rng = np.random.default_rng(99)
    mu, kw = scenario("X_null", d)
    diffs = []
    for _ in range(20):
        K, N = simulate(rng, mu, **kw)
        ids = np.arange(K.shape[-1])
        r1, r4 = H.point(K, N, np.arange(4), ids, R=100), H.point(K, N, np.arange(4), ids, R=400, seed=7)
        diffs.append((abs(r1["X"] - r4["X"]), abs(r1["M"] - r4["M"])))
    diffs = np.array(diffs)
    lines.append(f"R=100 vs R=400 (20 datasets, X_null): max |dX|={diffs[:, 0].max():.3f}, max |dM|="
                 f"{diffs[:, 1].max():.3f}, mean |dX|={diffs[:, 0].mean():.3f}")
    lines.append(f"elapsed {time.time() - t0:.0f} s")
    txt = "\n".join(lines)
    (OUT / "h1_calibration.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
