"""Unit tests for code/run_cnn.py on synthetic data. No model is trained: architecture tests are forward passes, and
the end-to-end tests replace train_cnn with an untrained model, so they test the plumbing only.
Run: py -I tests/test_cnn.py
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
import run_cnn as Cn  # noqa: E402
from loaders import Segment  # noqa: E402


def segs_synthetic(fs=50.0, n_subj=5, sessions=("01", "02"), acts=("walk", "sit"), lo=700, hi=1000, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for u in range(n_subj):
        for s in sessions:
            for a in acts:
                n = int(rng.integers(lo, hi) * fs / 50)
                out.append(Segment(u, s, a, fs, (rng.normal(size=(n, 6)) * (1 + u)).astype(np.float32)))
    return out


def test_architecture_shapes_and_pooling():
    import torch
    m = Cn.build_model(6, 7)
    convs = [l for l in m if isinstance(l, torch.nn.Conv1d)]
    pools = [l for l in m if isinstance(l, torch.nn.MaxPool1d)]
    assert len(convs) == 8 and all(c.out_channels == 100 and c.kernel_size == (8,) for c in convs)
    assert len(pools) == 3 and all(p.ceil_mode for p in pools)
    assert any(isinstance(l, torch.nn.Dropout) and l.p == 0.5 for l in m)
    m.eval()
    for L in (128, 51, 151):
        assert m(torch.zeros(2, 6, L)).shape == (2, 7)
    lens, x = [], torch.zeros(1, 3, 151)
    m3 = Cn.build_model(3, 4)
    for layer in m3:
        x = layer(x)
        if isinstance(layer, torch.nn.MaxPool1d):
            lens.append(x.shape[-1])
    assert lens == [76, 38, 19]                      # Aquino Fig 4: 151 -> 76 -> 38 -> 19


def test_early_stop_rule():
    assert Cn.early_stop_trace([0.1, 0.5, 0.5, 0.4] + [0.3] * 20) == (2, 17)       # tie keeps the earlier epoch
    assert Cn.early_stop_trace([0.1 * i for i in range(1, 200)]) == (100, 100)     # capped at 100 epochs
    assert Cn.early_stop_trace([0.2, 0.3]) == (2, 2)


def test_validation_random_regime():
    w = P.make_windows(segs_synthetic())
    tr, te = P.split_random(w, 0)
    a = Cn.validation_split(w, tr, "random", Cn.streams(0)[0])
    b = Cn.validation_split(w, tr, "random", Cn.streams(0)[0])
    fit, val, dropped = a
    assert np.array_equal(a[1], b[1]) and len(dropped) == 0
    assert set(fit) | set(val) == set(tr) and not set(fit) & set(val)
    for u in np.unique(w.subject[tr]):
        n = (w.subject[tr] == u).sum()
        assert (w.subject[val] == u).sum() == max(1, round(0.15 * n))
    assert Cn._k(1) == 0 and Cn._k(2) == 1


def test_validation_heldout_regime_is_last_in_time_and_purged():
    segs = segs_synthetic()
    w = P.make_windows(segs)
    tr, te, _ = P.split_heldout(w, "not-a-session-dataset", segs)
    fit, val, dropped = Cn.validation_split(w, tr, "heldout", None)
    assert P.check_no_overlap(w, fit, val) == 0 and len(dropped) > 0
    for g in np.unique(w.seg[val]):
        assert w.start[val][w.seg[val] == g].min() > w.start[fit][w.seg[fit] == g].max()
    assert set(np.unique(w.subject[val])) == set(np.unique(w.subject[tr]))


def test_standardiser_constant_channel():
    X = np.random.default_rng(0).normal(size=(50, 16, 3)).astype(np.float32)
    X[:, :, 2] = 4.0
    mu, sd = Cn.standardiser(X)
    assert sd[2] == 1.0 and abs(mu[2] - 4) < 1e-6 and np.allclose(sd[:2], X[:, :, :2].std((0, 1)))


def test_native_grid_identity_and_noop():
    for fs in (50.0, 20.0):
        segs = segs_synthetic(fs=fs)
        sc = R.fit_scale(segs)
        w = P.make_windows(segs)
        for cond, params in Cn.CANDIDATES:
            wn = P.make_windows(Cn.native_release(segs, cond, params, sc, 0))
            assert Cn.same_grid(w, wn), (fs, cond, params)
        noop = [Cn.label_of(c, p) for c, p in Cn.CANDIDATES if Cn.is_noop(segs, c, p, sc, 0)]
        assert noop == (["P1_downsample_25"] if fs == 20.0 else []), (fs, noop)


def test_prepare_pamap2_and_extra_guard():
    segs = segs_synthetic(fs=100.0)
    p = Cn.prepare(segs, "pamap2")
    assert all(s.fs == 50.0 for s in p) and abs(len(p[0].data) - len(segs[0].data) / 2) <= 1
    assert Cn.prepare(segs, "mhealth") is segs
    w = P.make_windows(p)
    tr, te = Cn.splits_for(w, p, "pamap2", 0)["heldout"]
    L = len(w.X[0])
    seg_len = np.array([len(s.data) for s in p])[w.seg]
    assert ((w.start[tr] + L) <= np.floor(seg_len[tr] * 2 / 3) - 4 * L).all()
    gap = [w.start[te][w.seg[te] == g].min() - (w.start[tr][w.seg[tr] == g] + L).max()
           for g in np.intersect1d(w.seg[tr], w.seg[te])]
    assert min(gap) >= 4 * L - (L // 2)              # at least the 4-window guard, up to the window step


def test_participant_counts():
    classes = np.array([3, 7])
    Pm = np.array([[0.9, 0.1], [0.2, 0.8], [0.4, 0.6], [0.3, 0.7]])
    y = np.array([3, 3, 7, 7])
    g = np.array(["a", "a", "b", "c"])
    rows = {r["subject"]: r for r in Cn.participant_counts(Pm, classes, y, g)}
    assert rows[3] == {"subject": 3, "n_windows": 2, "n_top1_correct": 1, "n_top5_hit": 2, "n_groups": 1,
                       "n_groups_correct": 1}
    assert rows[7]["n_top1_correct"] == 2 and rows[7]["n_groups"] == 2 and rows[7]["n_groups_correct"] == 2


def _untrained(fail_first=0):
    calls = []

    def train(Xf, yf, Xv, yv, n_classes, tseed, max_epochs=Cn.MAX_EPOCHS, device=None):
        calls.append(len(yf))
        if len(calls) <= fail_first:
            raise FloatingPointError("stub non-finite loss")
        import torch
        torch.manual_seed(tseed)
        return Cn.build_model(Xf.shape[2], n_classes), {"epochs_run": 0, "best_epoch": 0, "best_val_top1": 0.0,
                                                        "train_loss": [], "device": "cpu"}
    return train, calls


def _run(name, segs, seeds="0", extra=()):
    d = Path(tempfile.mkdtemp())
    (d / "proc").mkdir()
    with open(d / "proc" / f"{name}.pkl", "wb") as fh:
        pickle.dump(segs, fh)
    Cn.main([str(d / "proc"), str(d / "out"), name, seeds, *extra])
    return d / "out"


def test_end_to_end_with_untrained_model_and_resume():
    real = Cn.train_cnn
    Cn.train_cnn, calls = _untrained()
    try:
        segs = segs_synthetic(fs=20.0, sessions=("0",))
        out = _run("wisdm_watch", segs)
        f = pd.read_csv(out / "cnn_wisdm_watch_fits.csv")
        c = json.loads((out / "cnn_wisdm_watch_checks.json").read_text())
        assert c["noop"]["P1_downsample_25"] is True
        n_cand = 10                                   # 11 candidates minus the no-op
        assert len(f) == 2 * (1 + n_cand) and (f.status == "ok").all()
        p = pd.read_csv(out / "cnn_wisdm_watch_participants.csv")
        a1 = p[p.who == "A1"]
        assert set(a1.condition) == {"P0_raw"} | set(f[f.who == "A2"].condition)        # A1 scores every condition
        assert "P1_downsample_25" not in set(p.condition)
        tot = p.groupby(["who", "condition", "regime"]).n_windows.sum()
        assert tot.nunique() == 2                     # one test-set size per regime: shared raw grid
        n = len(calls)
        Cn.main([str(out.parent / "proc"), str(out), "wisdm_watch", "0"])          # resume
        assert len(calls) == n
        out2 = _run("hapt", segs_synthetic(), "0", ("--regimes", "heldout"))
        f2 = pd.read_csv(out2 / "cnn_hapt_fits.csv")
        assert set(f2.regime) == {"heldout"} and len(f2) == 1 + 11
    finally:
        Cn.train_cnn = real


def test_failed_training_retried_then_missing():
    real = Cn.train_cnn
    Cn.train_cnn, calls = _untrained(fail_first=3)
    try:
        out = _run("hapt", segs_synthetic(), "0", ("--regimes", "random"))
        f = pd.read_csv(out / "cnn_hapt_fits.csv")
        first = f.iloc[0]
        assert first.who == "A1" and first.status == "failed" and first.attempts == 3
        p = pd.read_csv(out / "cnn_hapt_participants.csv")
        assert "A1" not in set(p.who) and (f.iloc[1:].status == "ok").all()
    finally:
        Cn.train_cnn = real


def test_single_condition_shard_and_orphan_recovery():
    real = Cn.train_cnn
    Cn.train_cnn, calls = _untrained()
    try:
        flags = ("--regimes", "random", "--attackers", "A2", "--conditions", "P3_quantise_16")
        out = _run("wisdm_watch", segs_synthetic(fs=20.0, sessions=("0",)), "0", flags)
        fits = out / "cnn_wisdm_watch_fits.csv"
        parts = out / "cnn_wisdm_watch_participants.csv"
        f = pd.read_csv(fits)
        assert len(f) == 1 and f.iloc[0].condition == "P3_quantise_16" and f.iloc[0].who == "A2"
        expected = pd.read_csv(parts)
        args = [str(out.parent / "proc"), str(out), "wisdm_watch", "0", *flags]
        Cn.main(args)
        assert len(calls) == 1
        # Simulate interruption after writing predictions but before completion.
        fits.unlink()
        Cn.main(args)
        assert len(calls) == 2
        pd.testing.assert_frame_equal(pd.read_csv(parts), expected)
        try:
            Cn.main([str(out.parent / "proc"), str(out), "wisdm_watch", "1", *flags])
            assert False, "scope mismatch must fail"
        except ValueError as e:
            assert "different shard" in str(e)
    finally:
        Cn.train_cnn = real


if __name__ == "__main__":
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            fn()
            print("ok", k)
