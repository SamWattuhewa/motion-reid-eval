"""Release-time protections P1-P6. Each takes a segment array (T, 6) at rate fs and returns
(array, new_fs). They are applied to whole recordings BEFORE windowing, as a data publisher would.
Channel order in: [acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z].

Parameters that depend on data scale (noise SD, quantisation range) are fitted on the publisher's own data
(`fit_scale`) and passed in, so every subject gets the same transform.
"""
from __future__ import annotations

import numpy as np
from scipy import signal


def fit_scale(segs) -> dict:
    """Per-channel SD and 0.5/99.5 percentiles over all data of a dataset (publisher-side statistics)."""
    allx = np.concatenate([s.data for s in segs])
    return {"sd": allx.std(0), "lo": np.percentile(allx, 0.5, 0), "hi": np.percentile(allx, 99.5, 0)}


# P1 downsampling: polyphase resampling with its anti-aliasing filter
def downsample(x: np.ndarray, fs: float, target_hz: float, **_) -> tuple[np.ndarray, float]:
    if target_hz >= fs:
        return x, fs
    from fractions import Fraction
    fr = Fraction(target_hz / fs).limit_denominator(100)
    y = signal.resample_poly(x, fr.numerator, fr.denominator, axis=0)
    return y.astype(np.float32), fs * fr.numerator / fr.denominator


# P2 magnitude only
def magnitude(x: np.ndarray, fs: float, **_) -> tuple[np.ndarray, float]:
    return np.stack([np.linalg.norm(x[:, :3], axis=1), np.linalg.norm(x[:, 3:6], axis=1)], 1).astype(np.float32), fs


# P3 quantisation: uniform levels between the publisher's 0.5/99.5 percentiles, values clipped to that range
def quantise(x: np.ndarray, fs: float, levels: int, scale: dict, **_) -> tuple[np.ndarray, float]:
    lo, hi = scale["lo"][: x.shape[1]], scale["hi"][: x.shape[1]]
    step = (hi - lo) / (levels - 1)
    q = np.round((np.clip(x, lo, hi) - lo) / step) * step + lo
    return q.astype(np.float32), fs


# P4 Gaussian noise, sigma as a multiple of each channel's SD; rng seeded per recording by the caller
def noise(x: np.ndarray, fs: float, sigma: float, scale: dict, rng: np.random.Generator, **_):
    return (x + rng.normal(0, 1, x.shape) * sigma * scale["sd"][: x.shape[1]]).astype(np.float32), fs


# P5 channel reduction
def channels(x: np.ndarray, fs: float, keep: str, **_) -> tuple[np.ndarray, float]:
    if keep == "acc":
        return x[:, :3].copy(), fs
    if keep == "gyro":
        return x[:, 3:6].copy(), fs
    if keep == "accz+mag":  # one axis plus acceleration magnitude
        return np.stack([x[:, 2], np.linalg.norm(x[:, :3], axis=1)], 1).astype(np.float32), fs
    raise ValueError(keep)


# P6 (release summary features only) is applied at window level in the runner: the released record per window is
# mean, SD, min, max and energy per channel, and both attacker and activity model see only those.
SUMMARY_STATS = ("mean", "sd", "min", "max", "energy")


def summary_features(X: list) -> np.ndarray:
    out = [np.concatenate([w.mean(0), w.std(0), w.min(0), w.max(0), (w ** 2).mean(0)]) for w in X]
    return np.asarray(out, dtype=np.float32)


GRID = {
    "P0_raw": [{}],
    "P1_downsample": [{"target_hz": h} for h in (25, 10, 5, 2)],
    "P2_magnitude": [{}],
    "P3_quantise": [{"levels": k} for k in (64, 16, 4)],
    "P4_noise": [{"sigma": s} for s in (0.1, 0.25, 0.5, 1.0)],
    "P5_channels": [{"keep": k} for k in ("acc", "gyro", "accz+mag")],
    "P6_summary": [{}],
}

FUNCS = {"P1_downsample": downsample, "P2_magnitude": magnitude, "P3_quantise": quantise, "P4_noise": noise,
         "P5_channels": channels}


def apply(name: str, params: dict, x: np.ndarray, fs: float, scale: dict, rng: np.random.Generator):
    if name in ("P0_raw", "P6_summary"):
        return x, fs
    return FUNCS[name](x, fs, scale=scale, rng=rng, **params)


if __name__ == "__main__":  # unit tests on synthetic signals
    rng = np.random.default_rng(0)
    t = np.arange(0, 10, 1 / 50)
    x = np.stack([np.sin(2 * np.pi * f * t) for f in (1, 2, 3, 0.5, 4, 8)], 1).astype(np.float32)
    sc = {"sd": x.std(0), "lo": np.percentile(x, 0.5, 0), "hi": np.percentile(x, 99.5, 0)}
    y, f = downsample(x, 50, 10); assert f == 10 and abs(len(y) - len(x) / 5) <= 1
    # 8 Hz component must be removed by the anti-aliasing filter at 10 Hz (Nyquist 5 Hz)
    assert y[:, 5].std() < 0.1, y[:, 5].std()
    assert abs(y[:, 0].std() - x[:, 0].std()) < 0.05  # 1 Hz kept
    y, f = magnitude(x, 50); assert y.shape == (len(x), 2) and np.all(y >= 0)
    y, _ = quantise(x, 50, levels=4, scale=sc); assert all(len(np.unique(y[:, c])) <= 4 for c in range(6))
    y, _ = noise(x, 50, sigma=0.5, scale=sc, rng=rng)
    assert np.allclose((y - x).std(0) / sc["sd"], 0.5, atol=0.05)
    assert channels(x, 50, keep="acc")[0].shape[1] == 3 and channels(x, 50, keep="accz+mag")[0].shape[1] == 2
    assert summary_features([x[:128], x[128:256]]).shape == (2, 30)
    print("protections: all unit tests passed")
