"""Convert processed pickles to portable .npz (no pickled objects), for Kaggle, and check the round trip.
Usage: py -I code/export_portable.py <processed_dir> <out_dir>
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as P  # noqa: E402

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
only = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None   # optional: subset of dataset names
for pkl in sorted(src.glob("*.pkl")):
    name = pkl.stem
    if only and name not in only:
        continue
    segs = P.load(name, src)
    lens = [len(s.data) for s in segs]
    np.savez_compressed(
        dst / f"{name}.npz",
        data=np.concatenate([s.data for s in segs]).astype(segs[0].data.dtype),
        offsets=np.concatenate([[0], np.cumsum(lens)]).astype(np.int64),
        subject=np.array([s.subject for s in segs], dtype=np.int64),
        session=np.array([str(s.session) for s in segs]),
        activity=np.array([str(s.activity) for s in segs]),
        fs=np.array([s.fs for s in segs], dtype=np.float64),
    )
    back = P.load(name, dst)
    assert len(back) == len(segs)
    for a, b in zip(segs, back):
        assert (a.subject, str(a.session), str(a.activity), a.fs) == (b.subject, b.session, b.activity, b.fs)
        assert np.array_equal(a.data, b.data)
    print(f"{name}: {len(segs)} segments, {sum(lens)} samples, round trip OK", flush=True)
