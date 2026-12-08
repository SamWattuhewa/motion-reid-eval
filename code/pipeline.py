"""Windowing, splits, features and the two classifiers (re-identification and activity).

Splits (see README, "Evaluation regimes"):
  random   : windows shuffled, 70/30 stratified by subject. Windows from one recording fall on both sides
             (the protocol of most prior work).
  heldout  : re-identification enrolment/test separated in time or session.
             - session : a whole session/trial is held out for each subject (MotionSense, HAPT)
             - temporal: last third of every recording is the test block, with a one-window buffer removed (WISDM etc.)
  lso      : leave-subjects-out (activity utility): 30% of subjects held out.
"""
from __future__ import annotations

import pickle
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loaders import Segment  # noqa: E402,F401  (needed to unpickle)

WIN_SEC = 2.56
OVERLAP = 0.5

# held-out session per dataset: function (segment) -> True if it belongs to the test side
HELDOUT = {
    # Malekzadeh et al. 2019 "Trial" setting: the long trials 11-16 (one per activity) are the test sessions
    "motionsense": ("session", lambda s, last: int(s.session) >= 11),
    # each subject's last experiment is the test session
    "hapt": ("session", lambda s, last: s.session == last[s.subject]),
}


@dataclass
class Windows:
    X: list            # list of (L, C) arrays
    subject: np.ndarray
    activity: np.ndarray
    session: np.ndarray
    seg: np.ndarray    # index of the source segment
    start: np.ndarray  # start sample within the segment
    frac: np.ndarray   # position of the window end within the segment, 0..1
    fs: float


def load(name: str, processed: Path) -> list:
    """Load a processed dataset: the local pickle, or the portable .npz made by export_portable.py (Kaggle)."""
    pkl = processed / f"{name}.pkl"
    if pkl.exists():
        with open(pkl, "rb") as fh:
            return pickle.load(fh)
    z = np.load(processed / f"{name}.npz")
    # read each array once: NpzFile decompresses on every z[key] access
    data, off, subj, sess, act, fs = (z[k] for k in ("data", "offsets", "subject", "session", "activity", "fs"))
    return [Segment(int(subj[i]), str(sess[i]), str(act[i]), float(fs[i]), data[off[i]:off[i + 1]].copy())
            for i in range(len(off) - 1)]


def make_windows(segs: list, fs_override: float | None = None) -> Windows:
    fs = segs[0].fs if fs_override is None else fs_override
    L = int(round(WIN_SEC * fs))
    step = max(1, int(round(L * (1 - OVERLAP))))
    X, subj, act, sess, seg, start, frac = [], [], [], [], [], [], []
    for i, s in enumerate(segs):
        n = len(s.data)
        for st in range(0, n - L + 1, step):
            X.append(s.data[st:st + L])
            subj.append(s.subject); act.append(s.activity); sess.append(s.session)
            seg.append(i); start.append(st); frac.append((st + L) / n)
    return Windows(X, np.array(subj), np.array(act), np.array(sess), np.array(seg), np.array(start),
                   np.array(frac), fs)


# ------------------------------------------------------------------ splits
def split_random(w: Windows, seed: int, test_size: float = 0.3):
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for u in np.unique(w.subject):
        idx = rng.permutation(np.flatnonzero(w.subject == u))
        k = int(round(len(idx) * test_size))
        te.extend(idx[:k]); tr.extend(idx[k:])
    return np.array(sorted(tr)), np.array(sorted(te))


def split_heldout(w: Windows, name: str, segs: list):
    """Return (train_idx, test_idx, kind)."""
    if name in HELDOUT:
        kind, rule = HELDOUT[name]
        last = {}
        for s in segs:
            last[s.subject] = max(last.get(s.subject, s.session), s.session)
        is_test_seg = np.array([rule(s, last) for s in segs])
        te = np.flatnonzero(is_test_seg[w.seg])
        tr = np.flatnonzero(~is_test_seg[w.seg])
        return tr, te, kind
    return (*split_temporal(w, segs), "temporal")


def split_temporal(w: Windows, segs: list, guard: int = 1):
    """Temporal block within every segment: windows starting at or after two-thirds of the segment are test;
    training windows end at least `guard` windows before that point; windows crossing it are dropped. Deterministic.
    (The temporal branch of split_heldout with guard 1, as Phase 1; Step B control B2; Phase 2 PAMAP2/MHEALTH use
    guard 4, protocol section 2.1.)"""
    L = len(w.X[0])
    seg_len = np.array([len(s.data) for s in segs])[w.seg]
    boundary = np.floor(seg_len * 2 / 3).astype(int)
    end = w.start + L
    tr = np.flatnonzero(end <= boundary - guard * L)   # guard buffer before the boundary
    te = np.flatnonzero(w.start >= boundary)
    return tr, te


def split_lso(w: Windows, seed: int, test_frac: float = 0.3):
    rng = np.random.default_rng(seed)
    subs = rng.permutation(np.unique(w.subject))
    k = max(1, int(round(len(subs) * test_frac)))
    test_subs = set(subs[:k].tolist())
    m = np.array([u in test_subs for u in w.subject])
    return np.flatnonzero(~m), np.flatnonzero(m)


def purge_overlap(w: Windows, tr: np.ndarray, te: np.ndarray):
    """Random split with overlap removed: drop TRAIN windows that share any sample with a
    test window from the same segment. Test set unchanged, so test windows stay comparable with the plain
    random split; training shrinks (about half at 50% overlap and a 30% test share)."""
    L = len(w.X[0])
    te_by_seg: dict = {}
    for i in te:
        te_by_seg.setdefault(int(w.seg[i]), []).append(int(w.start[i]))
    te_by_seg = {k: np.sort(np.asarray(v)) for k, v in te_by_seg.items()}
    keep = np.ones(len(tr), bool)
    for j, i in enumerate(tr):
        s = te_by_seg.get(int(w.seg[i]))
        if s is None:
            continue
        k = np.searchsorted(s, w.start[i])
        if any(abs(int(s[x]) - int(w.start[i])) < L for x in (k - 1, k) if 0 <= x < len(s)):
            keep[j] = False
    return tr[keep], te


def check_no_overlap(w: Windows, tr: np.ndarray, te: np.ndarray) -> int:
    """Count test windows whose samples overlap a train window from the same segment (should be 0 for heldout)."""
    L = len(w.X[0])
    bad = 0
    tr_by_seg: dict[int, np.ndarray] = {}
    for i in tr:
        tr_by_seg.setdefault(w.seg[i], []).append(w.start[i])
    for i in te:
        starts = tr_by_seg.get(w.seg[i])
        if starts is None:
            continue
        starts = np.asarray(starts)
        if np.any(np.abs(starts - w.start[i]) < L):
            bad += 1
    return bad


# ------------------------------------------------------------------ features
def _feat_channel(x: np.ndarray, fs: float) -> list[float]:
    q = np.percentile(x, [10, 25, 50, 75, 90])
    xc = x - x.mean()
    spec = np.abs(np.fft.rfft(xc)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / fs)
    tot = spec.sum() + 1e-12
    bands = [spec[(freqs >= lo) & (freqs < hi)].sum() / tot for lo, hi in ((0, 1), (1, 3), (3, 6), (6, 12))]
    zc = np.mean(np.diff(np.sign(xc)) != 0)
    return [x.mean(), x.std(), x.min(), x.max(), *q, stats.skew(x), stats.kurtosis(x),
            np.mean(x ** 2), zc, freqs[np.argmax(spec)], *bands]


def features_loop(X: list, fs: float) -> np.ndarray:
    """Reference (slow) implementation; features_fast() matches it exactly (tested 2026-12-03 on 3000 HAPT windows)."""
    out = []
    for w in X:
        f = []
        C = w.shape[1]
        for c in range(C):
            f.extend(_feat_channel(w[:, c].astype(np.float64), fs))
        if C > 1:
            cc = np.corrcoef(w.T)
            f.extend(np.nan_to_num(cc[np.triu_indices(C, 1)]).tolist())
        out.append(f)
    return np.nan_to_num(np.asarray(out, dtype=np.float32))


def features_fast(X: list, fs: float, chunk: int = 20000) -> np.ndarray:
    """Vectorised equivalent of features() for equal-length windows (same columns, same order)."""
    out = []
    for i in range(0, len(X), chunk):
        W = np.stack(X[i:i + chunk]).astype(np.float64)          # (N, L, C)
        N, L, C = W.shape
        mean, sd = W.mean(1), W.std(1)
        q = np.percentile(W, [10, 25, 50, 75, 90], axis=1)        # (5, N, C)
        sk, ku = stats.skew(W, axis=1), stats.kurtosis(W, axis=1)
        Wc = W - mean[:, None, :]
        spec = np.abs(np.fft.rfft(Wc, axis=1)) ** 2               # (N, F, C)
        freqs = np.fft.rfftfreq(L, 1 / fs)
        tot = spec.sum(1) + 1e-12
        bands = [spec[:, (freqs >= lo) & (freqs < hi), :].sum(1) / tot for lo, hi in ((0, 1), (1, 3), (3, 6), (6, 12))]
        zc = (np.diff(np.sign(Wc), axis=1) != 0).mean(1)
        per = [mean, sd, W.min(1), W.max(1), *q, sk, ku, (W ** 2).mean(1), zc, freqs[spec.argmax(1)], *bands]
        Fc = np.stack(per, axis=2).reshape(N, C * len(per))       # channel-major, like features()
        if C > 1:
            Z = Wc / (Wc.std(1, keepdims=True) + 0.0)
            with np.errstate(invalid="ignore", divide="ignore"):
                cc = np.einsum("nlc,nld->ncd", Z, Z) / L
            iu = np.triu_indices(C, 1)
            Fc = np.hstack([Fc, cc[:, iu[0], iu[1]]])
        out.append(Fc)
    return np.nan_to_num(np.vstack(out).astype(np.float32), posinf=0.0, neginf=0.0)


features = features_fast


# ------------------------------------------------------------------ models
def rf(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed, min_samples_leaf=1)


def eval_reid(Ftr, ytr, Fte, yte, group_te, seed: int, return_preds: bool = False) -> dict:
    """Per-window top-1/top-5 accuracy and recording-level accuracy (probabilities pooled over the test windows of
    one recording: subject x session x activity, passed in as group_te)."""
    m = rf(seed).fit(Ftr, ytr)
    P = m.predict_proba(Fte)
    cls = m.classes_
    pred = cls[P.argmax(1)]
    top5 = np.mean([yte[i] in cls[np.argsort(P[i])[-5:]] for i in range(len(yte))])
    # session-level: pool probabilities over the windows of one recording of one person
    keys = np.asarray(group_te)
    agg, rec_keys, rec_true, rec_pred = [], [], [], []
    for k in np.unique(keys):
        idx = keys == k
        rp = cls[P[idx].mean(0).argmax()]
        agg.append(rp == yte[idx][0])
        rec_keys.append(k); rec_true.append(yte[idx][0]); rec_pred.append(rp)
    out = {"top1": accuracy_score(yte, pred), "top5": float(top5), "recording_acc": float(np.mean(agg)),
           "chance": 1 / len(np.unique(ytr))}
    if return_preds:  # per-window and per-recording predictions, for participant-cluster bootstrap
        pos = np.minimum(np.searchsorted(cls, yte), len(cls) - 1)
        top5hit = (np.argsort(P, 1)[:, -5:] == pos[:, None]).any(1) & (cls[pos] == yte)
        out["_preds"] = {"y_true": np.asarray(yte), "y_pred": pred, "top5hit": top5hit,
                         "rec_key": np.asarray(rec_keys), "rec_true": np.asarray(rec_true),
                         "rec_pred": np.asarray(rec_pred)}
    return out


def eval_activity(Ftr, ytr, Fte, yte, seed: int, subject_te=None) -> dict:
    m = rf(seed).fit(Ftr, ytr)
    pred = m.predict(Fte)
    out = {"macro_f1": f1_score(yte, pred, average="macro"), "acc": accuracy_score(yte, pred)}
    if subject_te is not None:
        out["_preds"] = {"y_true": np.asarray(yte), "y_pred": pred, "subject": np.asarray(subject_te)}
    return out
