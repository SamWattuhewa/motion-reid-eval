"""Reduce window-level predictions to per-participant summary tables (plain CSV). No training.

The Kaggle runs saved one prediction file per (condition, seed) with window-level predictions (about 671 MB
uncompressed for all runs). Every analysis in the paper needs only per-participant counts, so this script writes:

  results/confirm/summaries/<dataset>_reid.csv
      condition, seed, who, split, subject, n_windows, n_top1_correct, n_top5_hit, n_groups, n_groups_correct
      who   : A1 (raw-trained attacker) or A2 (attacker retrained on released data)
      split : random, random-purged, heldout-session or heldout-temporal
      groups: recording groups (subject|session|activity); class probabilities are averaged within a group
              before the arg-max (see pipeline.eval_reid)
  results/confirm/summaries/<dataset>_activity.csv
      condition, seed, subject, y_true, y_pred, count   (activity confusion counts per test participant of the
                                                         seed's leave-subjects-out fold; non-zero cells only)

The window-level prediction files are not part of this repository; this script documents how the summaries were
produced from them. Usage: python code/export_summaries.py <directory searched recursively for <dataset>/<condition>_s<seed>.npz> [out_dir]
[datasets, comma-separated; default the three core datasets]
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "results" / "confirm" / "summaries"
DATASETS = ["hapt", "motionsense", "wisdm_watch"]


def export(src: Path, ds: str, out: Path = OUT):
    reid, act = [], []
    files = sorted(glob.glob(str(src / "**" / ds / "*_s[0-9].npz"), recursive=True))
    assert files, f"no prediction files for {ds} under {src}"
    for f in files:
        cond, seed = Path(f).stem.rsplit("_s", 1)
        seed = int(seed)
        d = np.load(f)
        keys = sorted({k.rsplit("|", 1)[0] for k in d.files if not k.startswith("activity|")})
        for k in keys:
            who, split = k.split("|")
            yt, yp, t5 = d[k + "|y_true"], d[k + "|y_pred"], d[k + "|top5hit"]
            rt, rp = d[k + "|rec_true"], d[k + "|rec_pred"]
            for s in np.unique(yt):
                m, r = yt == s, rt == s
                reid.append((cond, seed, who, split, int(s), int(m.sum()), int((yp[m] == s).sum()),
                             int(t5[m].sum()), int(r.sum()), int((rp[r] == s).sum())))
        a = pd.DataFrame({"subject": d["activity|lso|subject"], "y_true": d["activity|lso|y_true"],
                          "y_pred": d["activity|lso|y_pred"]})
        c = a.groupby(["subject", "y_true", "y_pred"]).size().reset_index(name="count")
        c.insert(0, "seed", seed)
        c.insert(0, "condition", cond)
        act.append(c)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["condition", "seed", "who", "split", "subject", "n_windows", "n_top1_correct", "n_top5_hit",
            "n_groups", "n_groups_correct"]
    r = pd.DataFrame(reid, columns=cols).sort_values(cols[:5])
    r.to_csv(out / f"{ds}_reid.csv", index=False)
    a = pd.concat(act).sort_values(["condition", "seed", "subject", "y_true", "y_pred"])
    a.to_csv(out / f"{ds}_activity.csv", index=False)
    print(f"{ds}: {len(files)} files -> {len(r)} re-identification rows, {len(a)} activity rows")


if __name__ == "__main__":
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    for ds in (sys.argv[3].split(",") if len(sys.argv) > 3 else DATASETS):   # e.g. "pamap2,mhealth" (Phase 2)
        export(Path(sys.argv[1]), ds, dst)
