"""Synthetic test for code/merge_cnn_shards.py. Shards are produced by run_cnn.main with the untrained-model stub
from test_cnn (nothing is trained). Run: py -I tests/test_merge_cnn.py"""
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import import_cnn_fit as I  # noqa: E402
import merge_cnn_shards as M  # noqa: E402
import run_cnn as Cn  # noqa: E402
import test_cnn as T  # noqa: E402


def _shards(name, segs, seeds, regimes):
    d = Path(tempfile.mkdtemp())
    (d / "proc").mkdir()
    import pickle
    with open(d / "proc" / f"{name}.pkl", "wb") as fh:
        pickle.dump(segs, fh)
    for s in seeds:
        for g in regimes:
            Cn.main([str(d / "proc"), str(d / "root" / name / f"seed{s}_{g}"), name, str(s), "--regimes", g])
    return d / "root"


def test_merge_complete_incomplete_and_failed():
    real = Cn.train_cnn
    Cn.train_cnn, _ = T._untrained()
    try:
        root = _shards("wisdm_watch", T.segs_synthetic(fs=20.0, sessions=("0",)), (0, 1), M.REGIMES)
        F, Pt, problems, failed, _ = M.merge_dataset(root, "wisdm_watch", seeds=(0, 1))
        assert problems == [] and len(failed) == 0
        assert len(F) == 2 * 2 * (1 + 10)                              # no-op downsample 25 excluded
        assert set(F.seed) == {0, 1} and set(F.regime) == {"random", "heldout"}
        assert len(Pt) and set(Pt.who) == {"A1", "A2"}
        # a missing shard and a duplicated fit row are both reported
        _, _, p2, _, _ = M.merge_dataset(root, "wisdm_watch", seeds=(0, 1, 2))
        assert any("seed 2" in x and "missing" in x for x in p2)
        fp = root / "wisdm_watch" / "seed0_random" / "cnn_wisdm_watch_fits.csv"
        f = pd.read_csv(fp)
        pd.concat([f, f.iloc[[1]]]).to_csv(fp, index=False)
        _, _, p3, _, _ = M.merge_dataset(root, "wisdm_watch", seeds=(0, 1))
        assert any("duplicated" in x for x in p3)
        out = root.parent / "merged"
        assert M.main([str(root), str(out), "wisdm_watch"]) == 1 and not (out / "cnn_wisdm_watch_fits.csv").exists()
    finally:
        Cn.train_cnn = real
    Cn.train_cnn, _ = T._untrained(fail_first=3)                       # first fit (A1) fails 3 times: terminal
    try:
        root = _shards("hapt", T.segs_synthetic(), (0,), ("random",))
        F, Pt, problems, failed, _ = M.merge_dataset(root, "hapt", seeds=(0,), regimes=("random",))
        assert problems == [] and list(failed.who) == ["A1"] and "A1" not in set(Pt.who)
    finally:
        Cn.train_cnn = real
    calls = []
    def never(*a, **k):
        calls.append(1)
        raise AssertionError("a recorded fit was retrained")
    Cn.train_cnn = never
    try:
        Cn.main([str(root.parent / "proc"), str(root / "hapt" / "seed0_random"), "hapt", "0", "--regimes", "random"])
        assert calls == []
        f = pd.read_csv(root / "hapt" / "seed0_random" / "cnn_hapt_fits.csv")
        assert (f.who == "A1").sum() == 1 and f[f.who == "A1"].status.item() == "failed"
        out = root.parent / "merged"
        assert M.main([str(root), str(out), "hapt"]) == 1                 # other seeds/regimes missing: INCOMPLETE
        assert "INCOMPLETE" in (out / "merge_report.txt").read_text()
    finally:
        Cn.train_cnn = real


def test_import_timing_fit_then_full_shard_skips_it():
    real = Cn.train_cnn
    Cn.train_cnn, calls = T._untrained()
    try:
        segs = T.segs_synthetic(fs=20.0, sessions=("0",))
        d = Path(tempfile.mkdtemp())
        (d / "proc").mkdir()
        import pickle
        with open(d / "proc" / "wisdm_watch.pkl", "wb") as fh:
            pickle.dump(segs, fh)
        timing = d / "timing"
        Cn.main([str(d / "proc"), str(timing), "wisdm_watch", "0", "--regimes", "random", "--attackers", "A2",
                 "--conditions", "P3_quantise_16"])
        assert len(calls) == 1
        target = d / "root" / "wisdm_watch" / "seed0_random"
        prov = I.import_fit(timing, target, None, "", "", check_env=False)
        before = pd.read_csv(target / "cnn_wisdm_watch_participants.csv")
        try:
            I.import_fit(timing, target, None, "", "", check_env=False)
            raise AssertionError("second import accepted")
        except ValueError:
            pass
        Cn.main([str(d / "proc"), str(target), "wisdm_watch", "0", "--regimes", "random"])
        f = pd.read_csv(target / "cnn_wisdm_watch_fits.csv")
        assert len(calls) == 1 + 10                                   # A1 + 9 other A2; quantise 16 not retrained
        assert ((f.who == "A2") & (f.condition == "P3_quantise_16")).sum() == 1 and len(f) == 11
        after = pd.read_csv(target / "cnn_wisdm_watch_participants.csv")
        kept = after[(after.who == "A2") & (after.condition == "P3_quantise_16")]
        assert kept.reset_index(drop=True).equals(before)            # imported rows retained unchanged
        F, Pt, problems, failed, imported = M.merge_dataset(d / "root", "wisdm_watch", seeds=(0,), regimes=("random",))
        assert problems == [] and len(failed) == 0 and len(imported) == 1 and prov["key"]["condition"] in imported[0]
        # a wrong scope is refused
        bad = d / "timing_bad"
        Cn.main([str(d / "proc"), str(bad), "wisdm_watch", "0", "--regimes", "random", "--attackers", "A2",
                 "--conditions", "P4_noise_0.1"])
        try:
            I.import_fit(bad, d / "x", None, "", "", check_env=False)
            raise AssertionError("wrong scope accepted")
        except ValueError:
            pass
    finally:
        Cn.train_cnn = real


def test_code_identity_allows_line_endings_only():
    import hashlib
    import json
    real = Cn.train_cnn
    Cn.train_cnn, _ = T._untrained()
    try:
        d = Path(tempfile.mkdtemp())
        (d / "proc").mkdir()
        import pickle
        with open(d / "proc" / "wisdm_watch.pkl", "wb") as fh:
            pickle.dump(T.segs_synthetic(fs=20.0, sessions=("0",)), fh)
        timing = d / "timing"
        Cn.main([str(d / "proc"), str(timing), "wisdm_watch", "0", "--regimes", "random", "--attackers", "A2",
                 "--conditions", "P3_quantise_16"])
    finally:
        Cn.train_cnn = real
    staged, checkout = d / "staged", d / "checkout"
    files = {}
    for c in I.CODE:
        body = (f"# {c}\nx = 1\n" * 3).encode()
        crlf = body.replace(b"\n", b"\r\n")
        for root, b in ((staged, crlf if c == "code/run_cnn.py" else body), (checkout, body)):
            (root / c).parent.mkdir(parents=True, exist_ok=True)
            (root / c).write_bytes(b)
        files[c] = hashlib.sha256((staged / c).read_bytes()).hexdigest()
    man = d / "manifest.json"
    man.write_text(json.dumps({"files": files}))
    prov = I.import_fit(timing, d / "t1", man, "", "", check_env=False, rel=checkout, staged=staged)
    assert prov["code_sha256"]["code/run_cnn.py"]["identical_bytes"] is False
    assert prov["code_sha256"]["code/pipeline.py"]["identical_bytes"] is True
    (checkout / "code/run_cnn.py").write_bytes(b"x = 2\n")                   # a real content change is refused
    try:
        I.import_fit(timing, d / "t2", man, "", "", check_env=False, rel=checkout, staged=staged)
        raise AssertionError("changed code accepted")
    except ValueError as e:
        assert "differs" in str(e)
    (checkout / "code/run_cnn.py").write_bytes((staged / "code/run_cnn.py").read_bytes())
    (staged / "code/pipeline.py").write_bytes(b"tampered\n")                 # staged source altered after the run
    try:
        I.import_fit(timing, d / "t3", man, "", "", check_env=False, rel=checkout, staged=staged)
        raise AssertionError("altered staged source accepted")
    except ValueError as e:
        assert "manifest" in str(e)
    assert not (d / "t2" / "cnn_wisdm_watch_fits.csv").exists() and not (d / "t3" / "cnn_wisdm_watch_fits.csv").exists()


if __name__ == "__main__":
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            fn()
            print("ok", k)
