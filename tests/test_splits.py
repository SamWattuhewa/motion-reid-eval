"""Split-integrity checks. No training.

1. Synthetic segments (always run): an independent brute-force check that
   - random-purged and held-out training windows share no sample with any test window of the same segment;
   - random and held-out splits are disjoint, and every test identity is enrolled (appears in training);
   - leave-subjects-out activity folds share no participant.
2. Real data (run when processed data are given): the same checks on the study's datasets and five seeds.

Usage: python tests/test_splits.py [processed_dir]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import pipeline as P  # noqa: E402
from loaders import Segment  # noqa: E402

SEEDS = range(5)


def shared_samples(w, tr, te) -> int:
    """Brute force: number of (train, test) window pairs from one segment whose sample ranges intersect."""
    L = len(w.X[0])
    bad = 0
    te_set = {}
    for i in te:
        te_set.setdefault(int(w.seg[i]), []).append(int(w.start[i]))
    for i in tr:
        for s in te_set.get(int(w.seg[i]), ()):
            if int(w.start[i]) < s + L and s < int(w.start[i]) + L:
                bad += 1
    return bad


def check(name, segs, w, kind_expected=None):
    out = []
    for seed in SEEDS:
        tr, te = P.split_random(w, seed)
        assert not set(tr) & set(te), f"{name}: random split overlaps in indices"
        assert set(w.subject[te]) <= set(w.subject[tr]), f"{name}: random test identity not enrolled"
        assert shared_samples(w, tr, te) > 0 or len(te) == 0, f"{name}: expected shared samples in plain random"
        ptr, pte = P.purge_overlap(w, tr, te)
        assert np.array_equal(pte, te), f"{name}: purging changed the test windows"
        assert shared_samples(w, ptr, pte) == 0, f"{name}: random-purged shares samples"
        assert set(w.subject[pte]) <= set(w.subject[ptr]), f"{name}: purged test identity not enrolled"
        atr, ate = P.split_lso(w, seed)
        assert not set(w.subject[atr]) & set(w.subject[ate]), f"{name}: activity fold shares a participant"
        out.append((len(tr), len(ptr), len(te)))
    htr, hte, kind = P.split_heldout(w, name, segs)
    if kind_expected:
        assert kind == kind_expected, (name, kind)
    assert not set(htr) & set(hte), f"{name}: held-out split overlaps in indices"
    assert shared_samples(w, htr, hte) == 0, f"{name}: held-out shares samples"
    missing = set(w.subject[hte]) - set(w.subject[htr])
    assert not missing, f"{name}: held-out test identities not enrolled: {sorted(missing)}"
    print(f"{name}: OK ({kind}; held-out train/test windows {len(htr)}/{len(hte)}; "
          f"random train/purged train/test seed 0 = {out[0]})")


def synthetic():
    rng = np.random.default_rng(0)
    segs = []
    for u in range(6):
        for sess in ("1", "2"):
            for a in ("walk", "sit"):
                segs.append(Segment(u, sess, a, 50.0, rng.normal(size=(int(rng.integers(600, 900)), 6))
                                    .astype(np.float32)))
    w = P.make_windows(segs)
    check("synthetic-temporal", segs, w, "temporal")
    P.HELDOUT["synthetic-session"] = ("session", lambda s, last: s.session == last[s.subject])
    check("synthetic-session", segs, w, "session")


if __name__ == "__main__":
    synthetic()
    if len(sys.argv) > 1:
        for name in ("hapt", "motionsense", "wisdm_watch"):
            segs = P.load(name, Path(sys.argv[1]))
            check(name, segs, P.make_windows(segs))
