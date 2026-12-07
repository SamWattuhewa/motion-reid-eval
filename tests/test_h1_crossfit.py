"""Unit tests for code/h1_crossfit.py on synthetic counts (PHASE2_PROTOCOL.md section 10, checks 1-2)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import h1_crossfit as H  # noqa: E402


def exact(acc, P=20, S=5, n=100):
    """Deterministic counts: every participant has accuracy acc[c, g] (points) in every seed."""
    acc = np.asarray(acc, float)
    K = np.broadcast_to((acc * n / 100)[:, :, None, None], acc.shape + (S, P)).copy()
    return K, np.full_like(K, n)


def test_known_values():
    # naive (A1-random) picks 0, reference (A2-held) picks 1: X = 53 - 50 = 3, M = 53 - 30 = 23
    K, N = exact([[30, 53], [45, 50], [45, 60]])
    r = H.point(K, N, [0, 1, 2], np.arange(20))
    assert abs(r["X"] - 3) < 1e-9 and abs(r["M"] - 23) < 1e-9


def test_eligibility_restricts_choice():
    K, N = exact([[30, 53], [45, 50], [45, 60]])
    r = H.point(K, N, [0, 2], np.arange(20))           # candidate 1 not eligible: reference picks 0, X = 0
    assert abs(r["X"]) < 1e-9 and abs(r["M"] - 23) < 1e-9


def test_tie_uses_fixed_order_and_is_counted():
    # candidates 0 and 1 tie under A1-random; 0 comes first in the fixed order
    K, N = exact([[30, 55], [30, 52], [45, 50]])
    r = H.point(K, N, [0, 1, 2], np.arange(20), R=10)
    assert abs(r["X"] - 5) < 1e-9 and abs(r["M"] - 25) < 1e-9 and r["ties"] == 2 * 10


def test_participant_order_does_not_matter():
    rng = np.random.default_rng(0)
    K = rng.integers(20, 80, (3, 2, 5, 24)).astype(float)
    N = np.full_like(K, 100)
    ids = np.arange(24)
    o = rng.permutation(24)
    a = H.point(K, N, [0, 1, 2], ids)
    b = H.point(K[..., o], N[..., o], [0, 1, 2], ids[o])
    assert a == b


def test_weights_equal_duplication():
    # a participant with weight 2 equals that participant duplicated (window-micro sums)
    rng = np.random.default_rng(1)
    K = rng.integers(20, 80, (2, 2, 5, 6)).astype(float)
    N = rng.integers(90, 110, (2, 2, 5, 6)).astype(float)
    w = np.array([2, 1, 1, 1, 1, 0], float)
    W = w[None, :]
    Kd = np.concatenate([K[..., :5], K[..., :1]], -1)
    Nd = np.concatenate([N[..., :5], N[..., :1]], -1)
    assert np.allclose(H._acc(K, N, W), H._acc(Kd, Nd, np.ones((1, 6))))


def test_copies_stay_together_and_halves_nonempty():
    rng = np.random.default_rng(2)
    present = np.array([True, False, True, True, True, False, True])
    m = H.halvings(rng, present, 50)
    assert m.shape == (50, 7)
    assert not m[:, ~present].any()
    assert (m.sum(1) == 2).all()                      # floor(5 / 2)


def test_decide_and_verdict():
    Xb = np.linspace(-1, 1.5, 1000)
    Mb = np.linspace(6, 12, 1000)
    assert H.decide(Xb, Mb, 0.025)["pass"]
    assert H.decide(Xb + 1, Mb, 0.025)["category"] == "COST NOT SHOWN SMALL"
    assert H.decide(Xb, -Mb + 8, 0.025)["category"] == "MISSTATEMENT NOT SHOWN LARGE"
    assert H.verdict({"a": "PASS", "b": "PASS", "c": "INCOMPLETE"}) == "SUPPORTED"
    assert H.verdict({"a": "PASS", "b": "FAIL", "c": "INCOMPLETE"}) == "INCONCLUSIVE"
    assert H.verdict({"a": "PASS", "b": "FAIL", "c": "FAIL"}) == "NOT SUPPORTED"
    assert H.verdict({"a": "FAIL", "b": "INCOMPLETE", "c": "INCOMPLETE"}) == "INCONCLUSIVE"
