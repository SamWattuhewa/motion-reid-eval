"""Overlap control: separates sample overlap from session shift in the raw re-id gap.
  random-overlap   : 50%-overlapping windows, random split (Table 1 "random")
  random-nooverlap : non-overlapping windows, random split (same sessions on both sides, no shared samples)
  heldout          : as Table 1 (whole sessions / temporal block held out)
Raw data, A2 = A1 (no protection). Usage: py -I code/run_nooverlap.py <processed_dir> <out_csv> <dataset> [seeds]
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as P  # noqa: E402

proc, out, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
seeds = range(int(sys.argv[4]) if len(sys.argv) > 4 else 1)
segs = P.load(name, proc)
rows = []
for overlap in (0.5, 0.0):
    P.OVERLAP = overlap
    w = P.make_windows(segs)
    F = P.features(w.X, w.fs)
    g = np.array([f"{u}|{s}|{a}" for u, s, a in zip(w.subject, w.session, w.activity)])
    splits = {}
    for seed in seeds:
        splits[("random", seed)] = P.split_random(w, seed)
    if overlap == 0.5:
        tr, te, kind = P.split_heldout(w, name, segs)
        for seed in seeds:
            splits[(f"heldout-{kind}", seed)] = (tr, te)
    for (split, seed), (tr, te) in splits.items():
        r = P.eval_reid(F[tr], w.subject[tr], F[te], w.subject[te], g[te], seed)
        label = split if split != "random" else ("random-overlap" if overlap else "random-nooverlap")
        rows.append(dict(dataset=name, split=label, seed=seed, n_train=len(tr), n_test=len(te), **r))
        print(name, label, seed, f"{r['top1']:.3f}", flush=True)
pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
