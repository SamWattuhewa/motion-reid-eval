"""Load each dataset into one common format.

A dataset becomes a list of Segment records: one continuous recording of one subject doing one activity in one
session, with a (T, 6) float32 array [acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z] at the native sampling rate.

  subject   int    subject id as given by the dataset
  session   str    session / trial / experiment id ('0' when the dataset has a single session)
  activity  str    activity label
  fs        float  sampling rate in Hz
  data      ndarray (T, 6)

Usage:  py -I code/loaders.py <raw_dir> <out_dir> [name ...]
Writes <out_dir>/<name>.pkl. Raw data is untrusted input: parsed as numbers only, nothing executed.
"""
from __future__ import annotations

import pickle
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Segment:
    subject: int
    session: str
    activity: str
    fs: float
    data: np.ndarray


MIN_SAMPLES = 128  # drop fragments shorter than one 2.56 s window at 50 Hz


# ---------------------------------------------------------------- MotionSense
# iPhone 6s in the front trouser pocket, 50 Hz, 24 subjects, 15 trials (2-3 per activity per subject).
# acc = userAcceleration + gravity (total acceleration, in g); gyro = rotationRate (rad/s).
def load_motionsense(raw: Path) -> list[Segment]:
    base = raw / "motionsense" / "A_DeviceMotion_data"
    segs = []
    for trial_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        m = re.fullmatch(r"([a-z]+)_(\d+)", trial_dir.name)
        if not m:
            continue
        act, trial = m.group(1), m.group(2)
        for f in sorted(trial_dir.glob("sub_*.csv")):
            subj = int(f.stem.split("_")[1])
            df = pd.read_csv(f)
            acc = df[["userAcceleration.x", "userAcceleration.y", "userAcceleration.z"]].to_numpy() + \
                df[["gravity.x", "gravity.y", "gravity.z"]].to_numpy()
            gyr = df[["rotationRate.x", "rotationRate.y", "rotationRate.z"]].to_numpy()
            x = np.hstack([acc, gyr]).astype(np.float32)
            if len(x) >= MIN_SAMPLES:
                segs.append(Segment(subj, trial, act, 50.0, x))
    return segs


# ---------------------------------------------------------------- UCI HAPT (raw signals of UCI HAR)
# Samsung Galaxy S II on the waist, 50 Hz, 30 subjects, 2 experiments per subject (one subject has 3).
# Basic activities 1-6 only; postural transitions (7-12) dropped.
HAPT_ACTS = {1: "walk", 2: "ups", 3: "dws", 4: "sit", 5: "std", 6: "lay"}


def load_hapt(raw: Path) -> list[Segment]:
    base = raw / "ucihapt" / "RawData"
    labels = np.loadtxt(base / "labels.txt", dtype=int)
    cache: dict[tuple[int, int], np.ndarray] = {}
    segs = []
    for exp, user, act, start, end in labels:
        if act not in HAPT_ACTS:
            continue
        key = (exp, user)
        if key not in cache:
            a = np.loadtxt(base / f"acc_exp{exp:02d}_user{user:02d}.txt")
            g = np.loadtxt(base / f"gyro_exp{exp:02d}_user{user:02d}.txt")
            n = min(len(a), len(g))
            cache[key] = np.hstack([a[:n], g[:n]]).astype(np.float32)
        x = cache[key][start - 1:end]  # labels are 1-based inclusive
        if len(x) >= MIN_SAMPLES:
            segs.append(Segment(int(user), f"{exp:02d}", HAPT_ACTS[act], 50.0, x))
    return segs


# ---------------------------------------------------------------- WISDM 2019
# 51 subjects, 18 activities x 3 min, 20 Hz; separate phone (pocket) and watch (wrist) recordings.
# Accel and gyro are separate files with their own timestamps. The nominal rate is 20 Hz, but some devices log at
# ~25 Hz (e.g. phone 1601: ~4510 rows in 180 s). Both streams are linearly interpolated onto one uniform 20 Hz grid
# over their common time span, so every segment is truly 20 Hz.
WISDM_FS = 20.0


def _read_wisdm(f: Path) -> pd.DataFrame:
    df = pd.read_csv(f, header=None, names=["subj", "act", "ts", "x", "y", "z"],
                     converters={"z": lambda s: float(s.rstrip(";"))})
    return df.dropna()


def load_wisdm(raw: Path, device: str = "watch") -> list[Segment]:
    base = raw / "wisdm" / "wisdm-dataset" / "raw" / device
    segs = []
    for fa in sorted((base / "accel").glob(f"data_*_accel_{device}.txt")):
        subj = int(fa.name.split("_")[1])
        fg = base / "gyro" / f"data_{subj}_gyro_{device}.txt"
        if not fg.exists():
            continue
        a, g = _read_wisdm(fa), _read_wisdm(fg)
        for act in sorted(set(a.act) & set(g.act)):
            aa = a[a.act == act].sort_values("ts").drop_duplicates("ts")
            gg = g[g.act == act].sort_values("ts").drop_duplicates("ts")
            t0, t1 = max(aa.ts.iloc[0], gg.ts.iloc[0]), min(aa.ts.iloc[-1], gg.ts.iloc[-1])
            if t1 <= t0:
                continue
            grid = np.arange(t0, t1, 1e9 / WISDM_FS)
            cols = [np.interp(grid, s.ts.to_numpy(float), s[c].to_numpy(float))
                    for s in (aa, gg) for c in ("x", "y", "z")]
            x = np.stack(cols, axis=1).astype(np.float32)
            if len(x) >= MIN_SAMPLES:
                segs.append(Segment(subj, "0", act, WISDM_FS, x))
    return segs


# ---------------------------------------------------------------- PAMAP2 (extension)
# Colibri IMUs, 100 Hz; wrist IMU used (acc +-16g cols 4-6, gyro cols 10-12 of the hand block). 9 subjects.
# Sessions: 'protocol' and 'optional' files.
def load_pamap2(raw: Path) -> list[Segment]:
    base = raw / "pamap2" / "PAMAP2_Dataset"
    segs = []
    for sess in ("Protocol", "Optional"):
        for f in sorted((base / sess).glob("subject*.dat")):
            subj = int(f.stem.replace("subject", ""))
            d = np.loadtxt(f)
            act = d[:, 1].astype(int)
            hand = d[:, 3:20]
            x = np.hstack([hand[:, 1:4], hand[:, 7:10]]).astype(np.float32)
            ok = ~np.isnan(x).any(axis=1) & (act != 0)
            # contiguous runs of one activity with valid data
            change = np.flatnonzero(np.diff(np.r_[-1, act * ok, -1]) != 0)
            for s, e in zip(change[:-1], change[1:]):
                if ok[s] and e - s >= MIN_SAMPLES:
                    segs.append(Segment(subj, sess.lower(), str(act[s]), 100.0, x[s:e]))
    return segs


# ---------------------------------------------------------------- MHEALTH (extension)
# Shimmer2, 50 Hz, 10 subjects, one log each; right-wrist acc (cols 15-17) and gyro (cols 18-20), 1-based.
def load_mhealth(raw: Path) -> list[Segment]:
    base = raw / "mhealth" / "MHEALTHDATASET"
    segs = []
    for f in sorted(base.glob("mHealth_subject*.log")):
        subj = int(f.stem.replace("mHealth_subject", ""))
        d = np.loadtxt(f)
        act = d[:, 23].astype(int)
        x = d[:, [14, 15, 16, 17, 18, 19]].astype(np.float32)
        change = np.flatnonzero(np.diff(np.r_[-1, act, -1]) != 0)
        for s, e in zip(change[:-1], change[1:]):
            if act[s] != 0 and e - s >= MIN_SAMPLES:
                segs.append(Segment(subj, "0", str(act[s]), 50.0, x[s:e]))
    return segs


LOADERS = {
    "motionsense": load_motionsense,
    "hapt": load_hapt,
    "wisdm_watch": lambda r: load_wisdm(r, "watch"),
    "wisdm_phone": lambda r: load_wisdm(r, "phone"),
    "pamap2": load_pamap2,
    "mhealth": load_mhealth,
}


def summarise(name: str, segs: list[Segment]) -> str:
    subj = sorted({s.subject for s in segs})
    sess = {(s.subject, s.session) for s in segs}
    acts = sorted({s.activity for s in segs})
    hours = sum(len(s.data) / s.fs for s in segs) / 3600
    per_subj_sess = pd.Series([k[0] for k in sess]).value_counts()
    return (f"{name}: {len(segs)} segments, {len(subj)} subjects, {len(acts)} activities, {hours:.2f} h, "
            f"fs={sorted({s.fs for s in segs})}, sessions/subject min={per_subj_sess.min()} max={per_subj_sess.max()}")


if __name__ == "__main__":
    # import this file as the module 'loaders' so pickles reference loaders.Segment, not __main__.Segment
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import loaders as _mod

    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    names = sys.argv[3:] or list(_mod.LOADERS)
    for n in names:
        segs = _mod.LOADERS[n](raw)
        with open(out / f"{n}.pkl", "wb") as fh:
            pickle.dump(segs, fh)
        print(summarise(n, segs), flush=True)
