"""Phase 2 H1 analysis (PHASE2_PROTOCOL.md sections 6-7): cross-fitted selection excess X and misstatement M with
selection inside every fold, a paired participant-cluster bootstrap that repeats the whole statistic, per-dataset
PASS(a) decisions and the overall verdict.

Inputs per dataset, candidates in the FIXED tie order of protocol section 3:
  K[c, g, s, p]  correct windows    (g = 0: A1-random, g = 1: A2-held)
  N[c, g, s, p]  windows
  elig           indices of the frozen eligible candidates (subset of range(C), in fixed order)
  ids            participant ids (participants are sorted by id, so input order cannot change results)
Accuracies are window-micro per seed (weighted sums), then the mean over seeds, in percentage points.
Light computation only (numpy on per-participant counts); no model training.
"""
from __future__ import annotations

import numpy as np

TIE = 1e-9
A1R, A2H = 0, 1
DELTA_X, DELTA_M = 2.0, 5.0
R_POINT, SEED_POINT = 100, 20261206
B_BOOT, SEED_BOOT = 1000, 20261207


def _acc(K, N, W):
    """W (H, P) weights -> seed-mean accuracy (H, C, G) in points (matrix products over participants)."""
    C, G, S, P = K.shape
    num = W @ K.reshape(-1, P).T
    den = W @ N.reshape(-1, P).T
    return 100 * (num / den).reshape(len(W), C, G, S).mean(-1)


def _pick(a):
    """a (H, E) accuracies over eligible candidates -> first index within TIE of the minimum, and a tie flag."""
    m = a.min(1, keepdims=True)
    hit = a <= m + TIE
    return hit.argmax(1), hit.sum(1) > 1


def halvings(rng, present: np.ndarray, R: int) -> np.ndarray:
    """R random halvings of the participants with present=True: boolean (R, P), True = half A (size floor(U/2)).
    Absent participants (weight 0) belong to neither half."""
    return halvings_batch(rng, present[None, :], R)[0]


def halvings_batch(rng, present: np.ndarray, R: int) -> np.ndarray:
    """present (B, P) -> masks (B, R, P): each row's present participants are ranked by uniform keys; the floor(U/2)
    with the lowest keys form half A. Copies of a participant share one column, so they always stay together."""
    B, P = present.shape
    keys = rng.random((B, R, P))
    keys[~np.broadcast_to(present[:, None, :], keys.shape)] = np.inf
    half = present.sum(1) // 2
    thr = np.take_along_axis(np.sort(keys, -1), np.broadcast_to((half - 1)[:, None, None], (B, R, 1)), -1)
    return keys <= thr


def _stats(K, N, elig, W, masks):
    """W (B, P) weights, masks (B, R, P) -> per-replicate mean X, mean M, share |M| > 5, tie count (arrays of B)."""
    elig = np.asarray(elig)
    B, R, P = masks.shape
    present = (W > 0)[:, None, :]
    WA = (masks * W[:, None, :]).reshape(B * R, P)
    WB = ((~masks & present) * W[:, None, :]).reshape(B * R, P)
    accA, accB = _acc(K, N, WA), _acc(K, N, WB)
    X, M, T = [], [], []
    h = np.arange(B * R)
    for S, E in ((accA, accB), (accB, accA)):
        jn, tn = _pick(S[:, elig, A1R])
        jr, tr = _pick(S[:, elig, A2H])
        cn, cr = elig[jn], elig[jr]
        X.append((E[h, cn, A2H] - E[h, cr, A2H]).reshape(B, R))
        M.append((E[h, cn, A2H] - E[h, cn, A1R]).reshape(B, R))
        T.append((tn.astype(int) + tr).reshape(B, R))
    X, M, T = np.concatenate(X, 1), np.concatenate(M, 1), np.concatenate(T, 1)
    return X.mean(1), M.mean(1), (np.abs(M) > DELTA_M).mean(1), T.sum(1), X, M


def crossfit(K, N, elig, w, masks) -> dict:
    """Cross-fitted statistic for participant weights w (P,) and halvings masks (R, P)."""
    x, m, s, t, X, M = _stats(K, N, elig, w[None, :], masks[None])
    return {"X": x[0], "M": m[0], "share_absM_gt5": s[0], "ties": int(t[0]),
            "X_sd_folds": X.std(), "M_sd_folds": M.std()}


def _sorted(K, N, ids):
    o = np.argsort(np.asarray(ids), kind="stable")
    return K[..., o], N[..., o]


def point(K, N, elig, ids, R=R_POINT, seed=SEED_POINT) -> dict:
    K, N = _sorted(K, N, ids)
    P = K.shape[-1]
    w = np.ones(P)
    return crossfit(K, N, elig, w, halvings(np.random.default_rng(seed), w > 0, R))


def bootstrap(K, N, elig, ids, B=B_BOOT, R=R_POINT, seed=SEED_BOOT, chunk=100) -> dict:
    """Paired participant-cluster bootstrap, statistic recomputed in full (R halvings, both folds) per replicate.
    A replicate with fewer than 4 distinct participants is redrawn and counted."""
    K, N = _sorted(K, N, ids)
    P = K.shape[-1]
    rng = np.random.default_rng(seed)
    W = rng.multinomial(P, np.full(P, 1 / P), size=B).astype(float)
    redrawn = 0
    for b in range(B):
        while (W[b] > 0).sum() < 4:
            W[b] = rng.multinomial(P, np.full(P, 1 / P))
            redrawn += 1
    Xb, Mb = np.empty(B), np.empty(B)
    for i in range(0, B, chunk):
        Wc = W[i:i + chunk]
        x, m, *_ = _stats(K, N, elig, Wc, halvings_batch(rng, Wc > 0, R))
        Xb[i:i + chunk], Mb[i:i + chunk] = x, m
    return {"Xb": Xb, "Mb": Mb, "redrawn": redrawn}


A_X, A_M = 0.0125, 0.025     # component levels, FROZEN v2 (protocol sections 6 and 10; descriptive decision rule)


def decide(Xb, Mb, a_x: float = A_X, a_m: float | None = None) -> dict:
    """PASS if the (1 - a_x) quantile of mean X < 2 and the (a_m/2, 1 - a_m/2) interval of mean M excludes [-5, 5].
    With one level given, both components use it."""
    a_m = a_x if a_m is None else a_m
    ub = np.quantile(Xb, 1 - a_x)
    lo, hi = np.quantile(Mb, [a_m / 2, 1 - a_m / 2])
    cost_ok = bool(ub < DELTA_X)
    mis_ok = bool(lo > DELTA_M or hi < -DELTA_M)
    cat = ("PASS" if cost_ok and mis_ok else "COST NOT SHOWN SMALL" if mis_ok
           else "MISSTATEMENT NOT SHOWN LARGE" if cost_ok else "BOTH")
    return {"X_upper": ub, "M_lo": lo, "M_hi": hi, "cost_ok": cost_ok, "mis_ok": mis_ok, "pass": cost_ok and mis_ok,
            "category": cat}


def verdict(status: dict) -> str:
    """status: dataset -> 'PASS', 'FAIL' or 'INCOMPLETE' (per-dataset level 0.025). Protocol section 7."""
    v = list(status.values())
    n_pass, n_inc = v.count("PASS"), v.count("INCOMPLETE")
    if n_pass >= 2:
        return "SUPPORTED"
    if n_pass + n_inc < 2:
        return "NOT SUPPORTED"
    return "INCONCLUSIVE"
