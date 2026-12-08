"""Synthetic tests for code/h1_phase2.py (no real outcome; nothing is trained). Run: py -I tests/test_h1_phase2.py"""
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import h1_crossfit as H  # noqa: E402
import h1_phase2 as P2  # noqa: E402


def frame(ds, m_shift=0.0, n=24, drop=None):
    """Constant accuracies: under A2-held the first eligible candidate is lowest (30), the second is 31, others 45;
    under A1-random the second is lowest (20 + m_shift). So c_ref = 1st, c_naive = 2nd: X = 1, M = 11 - m_shift."""
    el = P2.ELIG5[ds]
    rows = []
    for s in P2.SEEDS:
        for i, c in enumerate(el):
            a2 = 30 if i == 0 else 31 if i == 1 else 45
            a1 = 20 + m_shift if i == 1 else 40
            for who, reg, acc in (("A1", "random", a1), ("A2", "heldout", a2), ("A2", "random", 50)):
                if drop and drop(c, who, reg, s):
                    continue
                for u in range(n):
                    rows.append(dict(dataset=ds, condition=c, who=who, regime=reg, seed=s, subject=u + 1,
                                     n_windows=100, n_top1_correct=acc, n_top5_hit=100, n_groups=4,
                                     n_groups_correct=4))
    return pd.DataFrame(rows)


def write(d, frames, states):
    d.mkdir(parents=True, exist_ok=True)
    for ds, f in frames.items():
        f.to_csv(d / f"cnn_{ds}_participants.csv", index=False)
    (d / "merge_report.txt").write_text("\n".join(f"{ds}: 120 fit rows (...); {st}" for ds, st in states.items()) + "\n")


def run(frames, states):
    d = Path(tempfile.mkdtemp())
    write(d / "merged", frames, states)
    return P2.main([str(d / "merged"), str(d / "out.txt")]), (d / "out.txt").read_text()


def test_known_values_levels_and_supported():
    calls = []
    real = H.decide

    def spy(Xb, Mb, a_x=H.A_X, a_m=None):
        calls.append((a_x, a_m))
        return real(Xb, Mb, a_x, a_m)
    H.decide = spy
    try:
        rec, txt = run({ds: frame(ds) for ds in P2.CORE}, {ds: "COMPLETE" for ds in P2.CORE})
    finally:
        H.decide = real
    for ds in P2.CORE:
        r = rec[f"3-point (primary)|{ds}"]
        assert r["status"] == "PASS" and abs(r["point"]["X"] - 1) < 1e-9 and abs(r["point"]["M"] - 11) < 1e-9
    assert rec["verdict"] == "SUPPORTED" and "DESCRIPTIVE decision rule" in txt
    assert (0.0125, 0.025) in calls and (0.05, 0.05) in calls and all(a_m is not None for _, a_m in calls)


def test_incomplete_and_inconclusive():
    gone = P2.ELIG3["wisdm_watch"][2]
    frames = {"hapt": frame("hapt"), "motionsense": frame("motionsense", m_shift=8),     # M = 3: not large -> FAIL
              "wisdm_watch": frame("wisdm_watch", drop=lambda c, w, r, s: c == gone and w == "A2" and r == "heldout"
                                   and s == 3)}
    rec, txt = run(frames, {ds: "COMPLETE WITH MISSING OUTCOMES" for ds in P2.CORE})
    assert rec["3-point (primary)|motionsense"]["status"] == "FAIL"
    assert rec["3-point (primary)|motionsense"]["primary"]["category"] == "MISSTATEMENT NOT SHOWN LARGE"
    w = rec["3-point (primary)|wisdm_watch"]
    assert w["status"] == "INCOMPLETE" and w["missing"] == [(gone, "A2held", 3)]
    assert rec["verdict"] == "INCONCLUSIVE"                       # 1 PASS + 1 incomplete could still reach 2


def test_missing_descriptive_cells_do_not_affect_primary_and_merge_gate():
    only5 = [c for c in P2.ELIG5["hapt"] if c not in P2.ELIG3["hapt"]][0]
    frames = {ds: frame(ds, drop=lambda c, w, r, s: r == "random" and w == "A2" or c == only5) for ds in P2.CORE}
    rec, _ = run(frames, {"hapt": "COMPLETE", "motionsense": "COMPLETE", "wisdm_watch": "INCOMPLETE"})
    assert rec["3-point (primary)|hapt"]["status"] == "PASS"     # A2-random and a 5-point-only candidate absent
    assert rec["5-point (descriptive, no verdict)|hapt"]["status"] == "INCOMPLETE"
    assert rec["3-point (primary)|wisdm_watch"]["status"] == "INCOMPLETE"   # merge not complete: not analysed
    assert rec["verdict"] == "SUPPORTED"
    rec2, _ = run({ds: frame(ds, m_shift=8) for ds in P2.CORE},
                  {"hapt": "COMPLETE", "motionsense": "COMPLETE", "wisdm_watch": "COMPLETE"})
    assert rec2["verdict"] == "NOT SUPPORTED"


if __name__ == "__main__":
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            fn()
            print("ok", k)
