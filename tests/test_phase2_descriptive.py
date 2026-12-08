"""Synthetic tests for code/phase2_descriptive.py (no real outcome; nothing trained).
Run: py -I tests/test_phase2_descriptive.py"""
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import phase2_descriptive as D  # noqa: E402

N_SUBJ = 24


def frame(ds, cands, acc, raw=None, drop=None):
    """acc[(procedure, i)] -> constant accuracy of candidate index i (default 60); raw[(regime, seed)] raw accuracy."""
    rows = []
    for s in D.SEEDS:
        for proc, (who, reg) in D.PROC.items():
            for i, c in enumerate(cands):
                if drop and drop(proc, c, s):
                    continue
                a = acc.get((proc, i), 60)
                for u in range(N_SUBJ):
                    rows.append(dict(dataset=ds, condition=c, who=who, regime=reg, seed=s, subject=u + 1,
                                     n_windows=100, n_top1_correct=a, n_top5_hit=min(100, a + 20), n_groups=4,
                                     n_groups_correct=4))
        for reg in ("random", "heldout"):
            a = (raw or {}).get((reg, s), 50)
            for u in range(N_SUBJ):
                rows.append(dict(dataset=ds, condition="P0_raw", who="A1", regime=reg, seed=s, subject=u + 1,
                                 n_windows=100, n_top1_correct=a, n_top5_hit=100, n_groups=4, n_groups_correct=4))
    return pd.DataFrame(rows)


def test_fixed_selection_known_values_and_ties():
    c = D.ELIG3["hapt"]
    acc = {("A2-held", 0): 30, ("A2-held", 1): 31, ("A2-held", 2): 30,       # 0 and 2 tie under the reference
           ("A1-random", 1): 20, ("A2-random", 2): 10, ("A1-held", 0): 25}
    rows = {q["procedure"]: q for q in D.fixed_selection(frame("hapt", c, acc), c, "CNN")}
    assert rows["A1-random"]["choice"] == c[1] and rows["A1-random"]["ref_best"] in (c[0], c[2])
    assert abs(rows["A1-random"]["cost"]["est"] - 1) < 1e-9 and abs(rows["A1-random"]["misstatement"]["est"] - 11) < 1e-9
    assert rows["A2-random"]["choice"] == c[2] and abs(rows["A2-random"]["misstatement"]["est"] - 20) < 1e-9
    assert rows["A1-held"]["choice"] == c[0] and abs(rows["A1-held"]["cost"]["est"]) < 1e-9
    # constant accuracies: every bootstrap replicate equals the point value
    assert rows["A1-random"]["cost"]["lo"] == rows["A1-random"]["cost"]["hi"] == rows["A1-random"]["cost"]["est"]


def test_tie_resolves_to_highest_reference_risk():
    c = D.ELIG3["hapt"]
    acc = {("A1-random", 0): 20, ("A1-random", 1): 20, ("A2-held", 0): 30, ("A2-held", 1): 40}
    rows = {q["procedure"]: q for q in D.fixed_selection(frame("hapt", c, acc), c, "CNN")}
    assert rows["A1-random"]["choice"] == c[1]                              # tied on A1-random; higher A2-held


def test_missing_cells_reported_not_imputed():
    c = D.ELIG3["hapt"]
    f = frame("hapt", c, {}, drop=lambda proc, cand, s: proc == "A1-held" and cand == c[3] and s == 2)
    rows = {q["procedure"]: q for q in D.fixed_selection(f, c, "CNN")}
    assert rows["A1-held"]["status"] == "missing cells" and rows["A1-random"]["status"] == "ok"
    f2 = frame("hapt", c, {}, drop=lambda proc, cand, s: proc == "A2-held" and cand == c[0] and s == 0)
    assert D.fixed_selection(f2, c, "CNN")[0]["status"].startswith("missing A2-held")


def test_raw_strength_four_of_five_rule():
    c = D.ELIG3["hapt"]
    cnn = frame("hapt", c, {}, raw={("heldout", s): (60 if s < 4 else 40) for s in D.SEEDS})
    rf = frame("hapt", c, {}, raw={("heldout", s): 50 for s in D.SEEDS})
    r = D.raw_strength(cnn, rf)
    assert r["heldout"]["seeds_cnn_higher"] == 4 and r["heldout"]["may_say_cnn_higher"] is True
    cnn3 = frame("hapt", c, {}, raw={("heldout", s): (60 if s < 3 else 40) for s in D.SEEDS})
    assert D.raw_strength(cnn3, rf)["heldout"]["may_say_cnn_higher"] is False
    assert "rf" not in D.raw_strength(cnn, None)["heldout"]


def test_main_end_to_end_core_and_extra_without_eligible_sets():
    d = Path(tempfile.mkdtemp())
    acc = {("A2-held", 0): 30, ("A1-random", 1): 20}
    frame("hapt", D.ORDER, acc).to_csv(d / "cnn_hapt_participants.csv", index=False)
    frame("pamap2", D.ORDER, {}).to_csv(d / "cnn_pamap2_participants.csv", index=False)
    rec = D.main([str(d), "--out", str(d / "desc.txt")])
    assert rec["motionsense"]["status"] == "no merged CNN table"
    h = rec["hapt"]["margin_3"]
    assert {q["procedure"] for q in h["fixed_selection"]} == {"A1-random", "A1-held", "A2-random"}
    assert h["crossfit"]["A2-random"]["status"] == "ok" and "top-5" in h["metric_sensitivity"]
    assert "rf" in rec["hapt"]["raw_strength"]["heldout"]                  # Phase 1 RF summaries exist for HAPT
    assert "pending" in rec["pamap2"]["note"] and "rf" not in rec["pamap2"]["raw_strength"]["heldout"]
    assert json.loads((d / "desc.json").read_text())["hapt"]["margin_5"]["candidates"] == D.ELIG5["hapt"]
    assert "NO verdict" in (d / "desc.txt").read_text()


if __name__ == "__main__":
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            fn()
            print("ok", k)
