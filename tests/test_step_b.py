"""Unit tests for code/run_step_b.py on synthetic segments (STEP_B_CONTROLS.md, Common). No model is trained:
the end-to-end tests replace pipeline.eval_reid with a stub that returns fixed predictions, so they test the
plumbing (pools, splits, checks, resume, outputs), not accuracy.
Run: py -I tests/test_step_b.py
"""
import json
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import pipeline as P  # noqa: E402
import protections as R  # noqa: E402
import run_step_b as S  # noqa: E402
from loaders import Segment  # noqa: E402


def segs_synthetic(n_subj=6, sessions=("01", "02"), acts=("walk", "sit"), lo=600, hi=900, seed=0, short_subject=None):
    rng = np.random.default_rng(seed)
    out = []
    for u in range(n_subj):
        for s in sessions:
            for a in acts:
                n = 200 if u == short_subject else int(rng.integers(lo, hi))   # 200 samples = 2 windows at 50 Hz
                out.append(Segment(u, s, a, 50.0, (rng.normal(size=(n, 6)) * (1 + u)).astype(np.float32)))
    return out


def test_size_matched_equal_counts_per_stratum():
    segs = segs_synthetic()
    w = P.make_windows(segs)
    tr, te = P.split_random(w, 0)
    ptr, _ = P.purge_overlap(w, tr, te)
    a = S.size_matched(w, tr, ptr, np.random.default_rng(10_000 * 0 + 1))
    b = S.size_matched(w, tr, ptr, np.random.default_rng(10_000 * 0 + 1))
    c = S.size_matched(w, tr, ptr, np.random.default_rng(10_000 * 0 + 2))
    assert S.strata_counts(w, a) == S.strata_counts(w, ptr)
    assert set(a) <= set(tr) and len(set(a)) == len(a) and len(a) == len(ptr)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert P.check_no_overlap(w, a, te) > 0          # unlike the purged arm, overlap stays (matched size only)


def segs_one_short():
    """Subject 2 has a single 200-sample segment: two overlapping windows, so no purged training window."""
    return [s for s in segs_synthetic(short_subject=2) if not (s.subject == 2 and (s.session, s.activity) != ("01", "walk"))]


def test_preflight_removes_participant_without_purged_training():
    segs = segs_one_short()
    w = P.make_windows(segs)
    assert (w.subject == 2).sum() == 2               # two overlapping windows: one test, one train, purged away
    pre = S.preflight_b1(w, range(5))
    assert pre["removed"] == [2] and pre["n_pool"] == 5 and abs(pre["chance"] - 0.2) < 1e-12


def test_temporal_arm_checks():
    segs = segs_synthetic()
    w = P.make_windows(segs)
    tr, te = P.split_temporal(w, segs)
    assert P.check_no_overlap(w, tr, te) == 0 and S.chronology_violations(w, tr, te) == 0
    # split_temporal is exactly the temporal branch of split_heldout
    htr, hte, kind = P.split_heldout(w, "not-a-session-dataset", segs)
    assert kind == "temporal" and np.array_equal(htr, tr) and np.array_equal(hte, te)
    # a training window placed after a test window in its segment is detected
    g = w.seg[te[0]]
    late = np.flatnonzero((w.seg == g) & (w.start >= w.start[te[0]]))[0]
    assert S.chronology_violations(w, np.append(tr, late), te) >= 1
    # random arm: overlap is present and measured
    rtr, rte = P.split_random(w, 0)
    assert 0 < S.overlap_share(w, rtr, rte) <= 1


def test_b2_pool_lowest_experiment_numeric():
    segs = segs_synthetic(sessions=("10", "02", "33"))
    pool = S.b2_pool(segs, "hapt")
    assert {s.session for s in pool} == {"02"}
    assert len(S.b2_pool(segs, "motionsense")) == len(segs)
    try:
        S.b2_pool(segs, "wisdm_watch")
        raise AssertionError("B2 must refuse other datasets")
    except ValueError:
        pass


def test_b2_closed_set_removes_participant_without_test_window():
    segs = segs_synthetic(short_subject=3)           # subject 3: 200-sample segments, no temporal test window
    pool, removed = S.b2_closed_set(segs)
    assert removed == [3] and {s.subject for s in pool} == {0, 1, 2, 4, 5}


def test_training_support_scale():
    segs = segs_synthetic()
    w = P.make_windows(segs)
    tr, te, kind = P.split_heldout(w, "not-a-session-dataset", segs)   # temporal: guard region excluded
    sc, n = S.train_support_scale(segs, w, tr)
    L = len(w.X[0])
    brute = []
    for i, s in enumerate(segs):
        starts = w.start[tr][w.seg[tr] == i]
        if len(starts):
            brute.append(s.data[: starts.max() + L])     # training windows tile the segment from 0 contiguously
    x = np.concatenate(brute)
    assert n == len(x) and np.allclose(sc["sd"], x.std(0)) and np.allclose(sc["lo"], np.percentile(x, 0.5, 0))
    assert n < sum(len(s.data) for s in segs)
    full = R.fit_scale(segs)
    assert np.allclose(S.scale_from(np.concatenate([s.data for s in segs]))["hi"], full["hi"])
    assert not np.allclose(sc["sd"], full["sd"])


def test_cache_keys_unique_and_complete():
    keys = set()
    n = 0
    for ds in ("hapt", "motionsense", "wisdm_watch"):
        for pool in ("all", "b2"):
            keys.add(S.cache_key(dataset=ds, pool=pool, split_arm="all", seed="all", condition="P0_raw",
                                 scale_arm="none")); n += 1
        for seed in range(5):
            for cond, params in S.B3_CONDS:
                for arm in ("transductive", "training_only"):
                    keys.add(S.cache_key(dataset=ds, pool="all", split_arm="heldout", seed=seed,
                                         condition=S.label_of(cond, params), scale_arm=arm)); n += 1
    assert len(keys) == n == 3 * (2 + 5 * 7 * 2)
    for bad in (dict(dataset="hapt", pool="all", split_arm="all", seed="all", condition="P0_raw"),):
        try:
            S.cache_key(**bad)
            raise AssertionError("missing field accepted")
        except TypeError:
            pass
    try:
        S.cache_key(dataset="hapt", pool="", split_arm="all", seed=0, condition="x", scale_arm="none")
        raise AssertionError("empty field accepted")
    except ValueError:
        pass


def test_participant_rows_sum_to_totals():
    preds = {"y_true": np.array([1, 1, 2, 2, 2]), "y_pred": np.array([1, 2, 2, 2, 1]),
             "top5hit": np.array([True, True, True, False, True]),
             "rec_key": np.array(["1|a", "2|a", "2|b"]), "rec_true": np.array([1, 2, 2]),
             "rec_pred": np.array([1, 2, 1])}
    rows = {r["subject"]: r for r in S.participant_rows(preds)}
    assert rows[1] == {"subject": 1, "n_windows": 2, "n_top1_correct": 1, "n_top5_hit": 2, "n_groups": 1,
                       "n_groups_correct": 1}
    assert rows[2]["n_windows"] == 3 and rows[2]["n_top1_correct"] == 2 and rows[2]["n_groups_correct"] == 1


# ------------------------------------------------------------------ end to end with a stub classifier
def _stub(calls, fail_first=0):
    def eval_reid(Ftr, ytr, Fte, yte, gte, seed, return_preds=False):
        calls.append(len(ytr))
        if len(calls) <= fail_first:
            raise RuntimeError("stub failure")
        pred = np.where(np.arange(len(yte)) % 2 == 0, yte, ytr[0])
        keys = np.unique(gte)
        rt = np.array([yte[gte == k][0] for k in keys])
        out = {"top1": float(np.mean(pred == yte)), "top5": 1.0, "recording_acc": 1.0, "chance": 1 / len(set(ytr))}
        out["_preds"] = {"y_true": yte, "y_pred": pred, "top5hit": np.ones(len(yte), bool), "rec_key": keys,
                         "rec_true": rt, "rec_pred": rt}
        return out
    return eval_reid


def _run(name, segs, control, seeds="0,1"):
    d = Path(tempfile.mkdtemp())
    (d / "proc").mkdir()
    with open(d / "proc" / f"{name}.pkl", "wb") as fh:
        pickle.dump(segs, fh)
    S.main([str(d / "proc"), str(d / "out"), control, name, seeds])
    return d / "out"


def test_end_to_end_b1_b2_b3_with_stub_and_resume():
    real = P.eval_reid
    calls = []
    P.eval_reid = _stub(calls)
    try:
        out = _run("hapt", segs_one_short(), "b1")
        f = pd.read_csv(out / "b1_hapt_fits.csv")
        assert len(f) == 2 * (2 + S.B1_DRAWS) and (f.status == "ok").all()
        assert json.loads((out / "b1_hapt_checks.json").read_text())["preflight"]["removed"] == [2]
        p = pd.read_csv(out / "b1_hapt_participants.csv")
        assert 2 not in set(p.subject) and p.groupby(["arm", "seed", "draw"]).n_windows.sum().eq(
            f.set_index(["arm", "seed", "draw"]).n_test).all()
        st = pd.read_csv(out / "b1_hapt_strata.csv")
        piv = st.pivot_table(index=["seed", "subject", "activity"], columns=["arm", "draw"], values="n_train")
        assert (piv[("size_matched", 0)] == piv[("purged", 0)]).all()
        n = len(calls)
        S.main([str(out.parent / "proc"), str(out), "b1", "hapt", "0,1"])     # resume: nothing refitted
        assert len(calls) == n

        out2 = _run("hapt", segs_synthetic(sessions=("05", "02")), "b2")
        c = json.loads((out2 / "b2_hapt_checks.json").read_text())
        assert c["temporal"]["overlap_windows"] == 0 and c["temporal"]["chronology_violations"] == 0
        assert c["pool_segments"] == 6 * 2 and all(v["overlap_share"] > 0 for v in c["random"].values())
        f2 = pd.read_csv(out2 / "b2_hapt_fits.csv")
        assert sorted(f2.arm.unique()) == ["random", "temporal"] and len(f2) == 4

        out3 = _run("motionsense", segs_synthetic(sessions=("1", "11")), "b3", "0")
        f3 = pd.read_csv(out3 / "b3_motionsense_fits.csv")
        assert len(f3) == 7 * 2 and set(f3.arm) == {"transductive", "training_only"}
        assert (f3.split == "heldout-session").all()
        c3 = json.loads((out3 / "b3_motionsense_checks.json").read_text())
        assert c3["training_support_samples"] < c3["all_samples"]
    finally:
        P.eval_reid = real


def test_failed_fit_retried_twice_then_recorded():
    real = P.eval_reid
    calls = []
    P.eval_reid = _stub(calls, fail_first=3)        # first fit fails 3 times (1 + 2 retries)
    try:
        out = _run("hapt", segs_synthetic(sessions=("05", "02")), "b2", "0")
        f = pd.read_csv(out / "b2_hapt_fits.csv")
        assert f.status.tolist() == ["failed", "ok"] and f.attempts.tolist() == [3, 1]
        assert len(pd.read_csv(out / "b2_hapt_participants.csv").query("arm == 'temporal'")) == 0
    finally:
        P.eval_reid = real


if __name__ == "__main__":
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            fn()
            print("ok", k)
