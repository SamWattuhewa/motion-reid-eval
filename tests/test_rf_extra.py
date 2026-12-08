"""Synthetic tests for the PAMAP2/MHEALTH RF grid changes (code/run_grid.py) and code/extra_eligible.py.
No real data, nothing trained. Run: py -I tests/test_rf_extra.py"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import extra_eligible as E  # noqa: E402
import pipeline as P  # noqa: E402
import run_grid as G  # noqa: E402
from h1_phase1_exploratory import ORDER  # noqa: E402


def segs(fs=50.0, lens=None, seed=0):
    rng = np.random.default_rng(seed)
    lens = lens or {1: 3000, 2: 3000, 3: 3000}
    return [P.Segment(u, "s1", "walk", fs, rng.normal(size=(n, 6)).astype(np.float32)) for u, n in lens.items()]


def test_pamap2_resampled_others_unchanged():
    s = segs(fs=100.0)
    out = G.prepare_extra(s, "pamap2")
    assert all(o.fs == 50.0 and len(o.data) == len(i.data) // 2 for o, i in zip(out, s))
    assert np.allclose(out[0].data, signal.resample_poly(s[0].data, 1, 2, axis=0).astype(np.float32))
    m = segs()
    assert G.prepare_extra(m, "mhealth") is m and G.prepare_extra(m, "hapt") is m


def test_extra_heldout_guard_is_four_windows_in_seconds():
    for fs in (50.0, 25.0, 10.0):                          # native and released grids
        s = segs(fs=fs, lens={1: int(300 * fs), 2: int(300 * fs)})
        w = P.make_windows(s)
        tr, te, kind = G.heldout(w, "mhealth", s)
        assert kind == "temporal"
        L = len(w.X[0])
        boundary = np.floor(np.array([len(x.data) for x in s])[w.seg] * 2 / 3)
        gap_s = (boundary[tr] - (w.start[tr] + L)).min() / fs
        assert gap_s >= 4 * 2.56 - 1 / fs, gap_s           # >= 10.24 s (window length rounded to samples)
        assert (w.start[te] >= boundary[te]).all()


def test_core_heldout_unchanged():
    s = segs()
    w = P.make_windows(s)
    for a, b in zip(G.heldout(w, "wisdm_watch", s), P.split_heldout(w, "wisdm_watch", s)):
        assert np.array_equal(a, b) if not isinstance(a, str) else a == b
    assert G.removed_participants(w, s, "hapt") == []


def test_participant_without_test_window_is_removed():
    # participant 3 has a recording too short for any window after the two-thirds boundary
    s = segs(lens={1: 3000, 2: 3000, 3: 200})
    assert G.removed_participants(P.make_windows(s), s, "pamap2") == [3]
    s2 = segs()
    assert G.removed_participants(P.make_windows(s2), s2, "mhealth") == []


def test_extra_condition_list_is_raw_plus_the_eleven_candidates():
    assert G.EXTRA_CONDS == {"P0_raw", *ORDER}


def grid(f1):
    rows = [dict(dataset="pamap2", condition=c, seed=s, who="activity", split="lso", macro_f1=f1(c, s))
            for c in ["P0_raw"] + ORDER for s in range(5)]
    return pd.DataFrame(rows)


def test_eligibility_rule_margins_noops_and_missing():
    def f1(c, s):
        if c == "P1_downsample_2":
            return 0.80 - 0.04                            # 4 points below raw: eligible at 5, not at 3
        if c == "P3_quantise_4" and s == 3:
            return 0.80 - 0.031                           # one seed just outside 3 points
        return 0.80
    noop = {"P1_downsample_25"}
    e3, n3 = E.eligible(grid(f1), "pamap2", noop, 3)
    e5, _ = E.eligible(grid(f1), "pamap2", noop, 5)
    assert "P1_downsample_2" not in e3 and "P1_downsample_2" in e5
    assert "P3_quantise_4" not in e3 and "seeds [3]" in n3["P3_quantise_4"]
    assert "P1_downsample_25" not in e5 and "no-op" in n3["P1_downsample_25"]
    assert e5 == [c for c in ORDER if c != "P1_downsample_25"]                  # kept in the fixed order
    g = grid(f1)
    assert E.eligible(g[~((g.condition == "P4_noise_1.0") & (g.seed == 4))], "pamap2", noop, 3)[0] is None


def test_main_writes_json_for_descriptive_script():
    d = Path(tempfile.mkdtemp())
    grid(lambda c, s: 0.8).to_csv(d / "g.csv", index=False)
    (d / "c.json").write_text(json.dumps({"dataset": "pamap2", "noop": {"P1_downsample_25": True}}))
    res = E.main([str(d / "out"), str(d / "g.csv"), "--checks", str(d / "c.json")])
    assert json.loads((d / "out" / "eligible.json").read_text()) == res
    assert len(res["pamap2"]["3"]) == 10 and "mhealth" not in res


def test_end_to_end_tiny_pamap2_grid_and_summaries():
    """Tiny synthetic PAMAP2 (100 Hz, 4 participants, 2 activities): the grid runs only raw + 11 candidates, writes the
    pool record, uses heldout-temporal and exports per-participant summaries."""
    import pickle
    import export_summaries as X
    d = Path(tempfile.mkdtemp())
    rng = np.random.default_rng(1)
    s = [P.Segment(u, "s1", a, 100.0, (rng.normal(size=(6000, 6)) + u).astype(np.float32))
         for u in (1, 2, 3, 4) for a in ("walk", "sit")]
    (d / "proc").mkdir()
    with open(d / "proc" / "pamap2.pkl", "wb") as fh:
        pickle.dump(s, fh)
    argv = sys.argv
    sys.argv = ["run_grid.py", str(d / "proc"), str(d / "grid.csv"), "pamap2", "0,", "--preds", str(d / "preds")]
    try:
        G.main()
    finally:
        sys.argv = argv
    g = pd.read_csv(d / "grid.csv")
    assert set(g.condition) == G.EXTRA_CONDS
    assert set(g.split) == {"random", "random-purged", "heldout-temporal", "lso"}
    assert json.loads((d / "grid.csv.pool.json").read_text()) == {"dataset": "pamap2", "removed": []}
    assert (g[g.condition == "P0_raw"].fs_released == 50.0).all()
    X.export(d / "preds", "pamap2", d / "summ")
    r = pd.read_csv(d / "summ" / "pamap2_reid.csv")
    assert set(r.subject) == {1, 2, 3, 4} and set(r.who) == {"A1", "A2"}


if __name__ == "__main__":
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            fn()
            print("ok", k)
