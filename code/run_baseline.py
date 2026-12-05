"""Table 1: raw (unprotected) re-identification and activity recognition, random vs held-out splits.
Usage: py -I code/run_baseline.py <processed_dir> <results_csv> [seeds]"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as P

CORE = ["motionsense", "hapt", "wisdm_watch"]
proc, out = Path(sys.argv[1]), Path(sys.argv[2])
seeds = range(int(sys.argv[3]) if len(sys.argv) > 3 else 1)
rows = []
for name in CORE:
    t = time.time()
    segs = P.load(name, proc)
    w = P.make_windows(segs)
    F = P.features(w.X, w.fs)
    groups = np.array([f"{u}|{s}|{a}" for u, s, a in zip(w.subject, w.session, w.activity)])
    tr_h, te_h, kind = P.split_heldout(w, name, segs)
    leak = P.check_no_overlap(w, tr_h, te_h)
    print(f"{name}: {len(w.X)} windows x {F.shape[1]} features, heldout={kind} train={len(tr_h)} test={len(te_h)} "
          f"overlap={leak}", flush=True)
    for seed in seeds:
        tr_r, te_r = P.split_random(w, seed)
        for split, (tr, te) in {"random": (tr_r, te_r), f"heldout-{kind}": (tr_h, te_h)}.items():
            r = P.eval_reid(F[tr], w.subject[tr], F[te], w.subject[te], groups[te], seed)
            rows.append(dict(dataset=name, task="reid", split=split, seed=seed, n_subjects=len(np.unique(w.subject)),
                             n_train=len(tr), n_test=len(te), **r))
        for split, (tr, te) in {"random": (tr_r, te_r), "lso": P.split_lso(w, seed)}.items():
            r = P.eval_activity(F[tr], w.activity[tr], F[te], w.activity[te], seed)
            rows.append(dict(dataset=name, task="activity", split=split, seed=seed, n_train=len(tr), n_test=len(te), **r))
    print(f"  done in {time.time()-t:.0f}s", flush=True)
df = pd.DataFrame(rows); out.parent.mkdir(parents=True, exist_ok=True); df.to_csv(out, index=False)
cols = [c for c in ["top1", "top5", "recording_acc", "chance", "macro_f1"] if c in df]
print(df.groupby(["dataset", "task", "split"])[cols].mean().round(3).to_string())
