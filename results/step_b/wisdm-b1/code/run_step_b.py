"""Step B controls (protocol/STEP_B_CONTROLS.md v2). Descriptive only: no pass/fail, no input to the Phase 2 test.
Random forest only (pipeline.rf, 300 trees, the Phase 1 123 features), raw-data windows of 2.56 s at 50% overlap.

  b1  size-matched control for the purged split (HAPT, MotionSense, WISDM watch)      25 fits per dataset
  b2  within-session temporal-block control (HAPT first experiment, MotionSense)     10 fits per dataset
  b3  training-only versus transductive protection scaling, A2-held                  70 fits per dataset

Every check of the specification is run and written BEFORE any fit, and a failed check stops the run.
Outputs in <out_dir>:
  <control>_<dataset>_checks.json        preflight / pool / overlap / chronology / coverage / scale checks
  <control>_<dataset>_fits.csv           one row per fit (status ok or failed, attempts, sizes, summary accuracies)
  <control>_<dataset>_participants.csv   per-participant counts (Phase 1 summary format) for the cluster bootstrap
  b1_<dataset>_strata.csv                training windows per arm, seed, draw and stratum (participant x activity)
Finished fits are skipped on restart. A fit is retried at most twice with identical settings; if it still fails it
is recorded as failed (missing) and never replaced.

Usage: python code/run_step_b.py <processed_dir> <out_dir> <b1|b2|b3> <dataset> [seeds, default "0,1,2,3,4"]
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as P  # noqa: E402
import protections as R  # noqa: E402
from run_grid import release  # noqa: E402

PREPROC = "w2.56-o0.5-f123-v1"          # windowing and feature version; part of every cache key
B1_DRAWS = 3
B2_DATASETS = ("hapt", "motionsense")
B3_CONDS = [("P3_quantise", {"levels": k}) for k in (64, 16, 4)] + \
           [("P4_noise", {"sigma": s}) for s in (0.1, 0.25, 0.5, 1.0)]
FIT_COLS = ["control", "dataset", "arm", "condition", "seed", "draw", "split", "status", "attempts", "n_train",
            "n_test", "n_subjects", "top1", "top5", "recording_acc", "chance", "seconds", "error"]
PART_COLS = ["control", "dataset", "arm", "condition", "seed", "draw", "split", "subject", "n_windows",
             "n_top1_correct", "n_top5_hit", "n_groups", "n_groups_correct"]


# ------------------------------------------------------------------ cache keys
def cache_key(*, dataset: str, pool: str, split_arm: str, seed, condition: str, scale_arm: str) -> tuple:
    """Feature-cache key: every field is required (keyword-only), so no cache entry can be keyed by
    dataset/seed/condition alone. seed='all' marks features that do not depend on the seed."""
    for k, v in dict(dataset=dataset, pool=pool, split_arm=split_arm, seed=seed, condition=condition,
                     scale_arm=scale_arm).items():
        if v is None or v == "":
            raise ValueError(f"cache key field {k} is empty")
    return (PREPROC, dataset, pool, split_arm, str(seed), condition, scale_arm)


class FeatureCache:
    def __init__(self):
        self.store: dict = {}

    def get(self, key: tuple, make):
        if key not in self.store:
            self.store[key] = make()
        return self.store[key]


def label_of(cond: str, params: dict) -> str:
    return cond + ("" if not params else "_" + "_".join(str(v) for v in params.values()))


# ------------------------------------------------------------------ B1 helpers
def keep_subjects(idx: np.ndarray, subject: np.ndarray, removed) -> np.ndarray:
    if not len(removed):
        return idx
    return idx[~np.isin(subject[idx], list(removed))]


def preflight_b1(w: P.Windows, seeds) -> dict:
    """Participants with zero purged training windows in any seed (removed from all arms and seeds)."""
    removed, per_seed = set(), {}
    for seed in seeds:
        tr, te = P.split_random(w, seed)
        ptr, _ = P.purge_overlap(w, tr, te)
        zero = sorted(set(np.unique(w.subject).tolist()) - set(np.unique(w.subject[ptr]).tolist()))
        per_seed[int(seed)] = zero
        removed |= set(zero)
    pool = sorted(set(np.unique(w.subject).tolist()) - removed)
    return {"removed": sorted(removed), "zero_purged_by_seed": per_seed, "n_pool": len(pool),
            "chance": 1 / len(pool) if pool else None}


def strata_counts(w: P.Windows, idx: np.ndarray) -> dict:
    keys, counts = np.unique(np.stack([w.subject[idx].astype(str), w.activity[idx].astype(str)], 1), axis=0,
                             return_counts=True) if len(idx) else (np.empty((0, 2)), np.empty(0))
    return {(k[0], k[1]): int(c) for k, c in zip(keys, counts)}


def size_matched(w: P.Windows, tr_full: np.ndarray, tr_purged: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """In every stratum (participant x activity), exactly the purged count drawn without replacement from the full
    training windows of that stratum. Strata are visited in sorted order, so the draw is reproducible."""
    target = strata_counts(w, tr_purged)
    s_full = w.subject[tr_full].astype(str)
    a_full = w.activity[tr_full].astype(str)
    out = []
    for (u, a) in sorted(target):
        pool = tr_full[(s_full == u) & (a_full == a)]
        if target[(u, a)] > len(pool):
            raise AssertionError(f"stratum {(u, a)}: purged count exceeds full count")
        out.append(rng.choice(pool, target[(u, a)], replace=False))
    return np.sort(np.concatenate(out)) if out else np.array([], int)


# ------------------------------------------------------------------ B2 helpers
def b2_pool(segs: list, name: str) -> list:
    """HAPT: each participant's lowest-numbered experiment (numeric order); MotionSense: all trials."""
    if name == "hapt":
        first = {}
        for s in segs:
            first[s.subject] = min(first.get(s.subject, int(s.session)), int(s.session))
        return [s for s in segs if int(s.session) == first[s.subject]]
    if name == "motionsense":
        return list(segs)
    raise ValueError(f"B2 is defined for {B2_DATASETS} only")


def b2_closed_set(segs: list):
    """Remove participants lacking a training or a test window under the temporal rule (before either split)."""
    w = P.make_windows(segs)
    tr, te = P.split_temporal(w, segs)
    subs = set(np.unique(w.subject).tolist())
    ok = set(np.unique(w.subject[tr]).tolist()) & set(np.unique(w.subject[te]).tolist())
    removed = sorted(subs - ok)
    return [s for s in segs if s.subject in ok], removed


def chronology_violations(w: P.Windows, tr: np.ndarray, te: np.ndarray) -> int:
    """Segments in which some training window does not end before every test window starts."""
    L = len(w.X[0])
    bad = 0
    for g in np.intersect1d(np.unique(w.seg[tr]), np.unique(w.seg[te])):
        if (w.start[tr][w.seg[tr] == g] + L).max() > w.start[te][w.seg[te] == g].min():
            bad += 1
    return bad


def overlap_share(w: P.Windows, tr: np.ndarray, te: np.ndarray) -> float:
    return P.check_no_overlap(w, tr, te) / max(1, len(te))


def coverage(w: P.Windows, tr: np.ndarray, te: np.ndarray, n_segs: int) -> dict:
    per = {}
    for u in np.unique(w.subject):
        mtr, mte = w.subject[tr] == u, w.subject[te] == u
        per[str(u)] = {"train_windows": int(mtr.sum()), "test_windows": int(mte.sum()),
                       "train_activities": sorted(map(str, np.unique(w.activity[tr][mtr]))),
                       "test_activities": sorted(map(str, np.unique(w.activity[te][mte])))}
    both = set(np.unique(w.seg[tr]).tolist()) & set(np.unique(w.seg[te]).tolist())
    return {"per_participant": per, "segments": n_segs, "segments_with_both_sides": len(both),
            "segments_without_both_sides": n_segs - len(both)}


# ------------------------------------------------------------------ B3 helpers
def scale_from(x: np.ndarray) -> dict:
    """Same statistics as protections.fit_scale, on a given sample array."""
    return {"sd": x.std(0), "lo": np.percentile(x, 0.5, 0), "hi": np.percentile(x, 99.5, 0)}


def train_support_scale(segs: list, w: P.Windows, tr: np.ndarray) -> tuple[dict, int]:
    """Scale fitted on the samples covered by the held-out split's training windows only (each sample once)."""
    L = len(w.X[0])
    cover = [np.zeros(len(s.data), bool) for s in segs]
    for i in tr:
        cover[int(w.seg[i])][int(w.start[i]):int(w.start[i]) + L] = True
    x = np.concatenate([s.data[c] for s, c in zip(segs, cover) if c.any()])
    return scale_from(x), len(x)


# ------------------------------------------------------------------ fitting and output
def participant_rows(preds: dict) -> list[dict]:
    yt = np.asarray(preds["y_true"])
    hit1 = yt == np.asarray(preds["y_pred"])
    hit5 = np.asarray(preds["top5hit"])
    rt = np.asarray(preds["rec_true"])
    rok = rt == np.asarray(preds["rec_pred"])
    rows = []
    for u in np.unique(yt):
        m, r = yt == u, rt == u
        rows.append({"subject": u, "n_windows": int(m.sum()), "n_top1_correct": int(hit1[m].sum()),
                     "n_top5_hit": int(hit5[m].sum()), "n_groups": int(r.sum()), "n_groups_correct": int(rok[r].sum())})
    return rows


class Writer:
    def __init__(self, out_dir: Path, control: str, dataset: str):
        self.fits = out_dir / f"{control}_{dataset}_fits.csv"
        self.parts = out_dir / f"{control}_{dataset}_participants.csv"
        self.control, self.dataset = control, dataset
        self.done = set()
        if self.fits.exists():
            d = pd.read_csv(self.fits)
            self.done = {(a, c, int(s), int(r)) for a, c, s, r in zip(d.arm, d.condition, d.seed, d.draw)}

    def is_done(self, arm, cond, seed, draw) -> bool:
        return (arm, cond, int(seed), int(draw)) in self.done

    def fit(self, arm, cond, seed, draw, split, Ftr, ytr, Fte, yte, gte, retries=2):
        base = dict(control=self.control, dataset=self.dataset, arm=arm, condition=cond, seed=int(seed),
                    draw=int(draw), split=split, n_train=len(ytr), n_test=len(yte),
                    n_subjects=len(np.unique(ytr)))
        t, err = time.time(), ""
        for attempt in range(1, retries + 2):
            try:
                r = P.eval_reid(Ftr, ytr, Fte, yte, gte, int(seed), return_preds=True)
                break
            except Exception as e:  # noqa: BLE001  (any failure is recorded, never replaced)
                err, r = f"{type(e).__name__}: {e}", None
        row = dict(base, attempts=attempt, seconds=round(time.time() - t, 1), error=err[:300],
                   status="ok" if r is not None else "failed")
        if r is not None:
            preds = r.pop("_preds")
            row.update({k: r[k] for k in ("top1", "top5", "recording_acc", "chance")})
            pr = pd.DataFrame([dict(base, **x) for x in participant_rows(preds)]).reindex(columns=PART_COLS)
            pr.to_csv(self.parts, mode="a", header=not self.parts.exists(), index=False)
        pd.DataFrame([row]).reindex(columns=FIT_COLS).to_csv(self.fits, mode="a", header=not self.fits.exists(),
                                                              index=False)
        self.done.add((arm, cond, int(seed), int(draw)))
        print(f"{self.control} {self.dataset} {arm} {cond} seed{seed} draw{draw}: {row['status']} "
              f"{row.get('top1', float('nan')):.4f} ({row['seconds']}s)", flush=True)


def _json(obj):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    return json.dumps(obj, indent=1, default=conv)


def groups_of(w: P.Windows) -> np.ndarray:
    return np.array([f"{u}|{s}|{a}" for u, s, a in zip(w.subject, w.session, w.activity)])


# ------------------------------------------------------------------ controls
def run_b1(segs, name, out_dir, seeds, cache):
    w = P.make_windows(segs)
    pre = preflight_b1(w, seeds)
    checks = {"control": "b1", "dataset": name, "preflight": pre, "seeds": list(map(int, seeds))}
    plan, strata_rows = [], []
    for seed in seeds:
        tr, te = P.split_random(w, seed)
        ptr, _ = P.purge_overlap(w, tr, te)
        tr, ptr, te = (keep_subjects(x, w.subject, pre["removed"]) for x in (tr, ptr, te))
        assert P.check_no_overlap(w, ptr, te) == 0
        arms = [("full", 0, tr), ("purged", 0, ptr)]
        for k in range(B1_DRAWS):
            sm = size_matched(w, tr, ptr, np.random.default_rng(10_000 * int(seed) + k))
            assert strata_counts(w, sm) == strata_counts(w, ptr)
            arms.append(("size_matched", k, sm))
        for arm, draw, idx in arms:
            for (u, a), c in strata_counts(w, idx).items():
                strata_rows.append(dict(dataset=name, seed=int(seed), arm=arm, draw=draw, subject=u, activity=a,
                                        n_train=c))
            plan.append((arm, draw, seed, idx, te))
    (out_dir / f"b1_{name}_checks.json").write_text(_json(checks), encoding="utf-8")
    pd.DataFrame(strata_rows).to_csv(out_dir / f"b1_{name}_strata.csv", index=False)
    F = cache.get(cache_key(dataset=name, pool="all", split_arm="all", seed="all", condition="P0_raw",
                            scale_arm="none"), lambda: P.features(w.X, w.fs))
    g = groups_of(w)
    wr = Writer(out_dir, "b1", name)
    for arm, draw, seed, idx, te in plan:
        if not wr.is_done(arm, "P0_raw", seed, draw):
            wr.fit(arm, "P0_raw", seed, draw, "random", F[idx], w.subject[idx], F[te], w.subject[te], g[te])


def run_b2(segs, name, out_dir, seeds, cache):
    pool0 = b2_pool(segs, name)
    pool, removed = b2_closed_set(pool0)
    w = P.make_windows(pool)
    ttr, tte = P.split_temporal(w, pool)
    checks = {"control": "b2", "dataset": name, "pool_segments_before": len(pool0), "pool_segments": len(pool),
              "removed_participants": removed, "n_pool": int(len(np.unique(w.subject))),
              "temporal": {"overlap_windows": P.check_no_overlap(w, ttr, tte),
                           "chronology_violations": chronology_violations(w, ttr, tte),
                           "coverage": coverage(w, ttr, tte, len(pool))},
              "random": {}}
    if name == "hapt":
        checks["pool_rule"] = ("each participant's lowest-numbered experiment; assumed to be the first trial "
                               "(belt placement), stated as an assumption")
    if checks["temporal"]["overlap_windows"] or checks["temporal"]["chronology_violations"]:
        (out_dir / f"b2_{name}_checks.json").write_text(_json(checks), encoding="utf-8")
        raise AssertionError(f"B2 {name}: temporal arm fails the overlap or chronology check; no fit run")
    splits = [("temporal", seed, ttr, tte) for seed in seeds]
    for seed in seeds:
        rtr, rte = P.split_random(w, seed)
        checks["random"][int(seed)] = {"overlap_share": overlap_share(w, rtr, rte),
                                       "coverage": coverage(w, rtr, rte, len(pool))}
        splits.append(("random", seed, rtr, rte))
    (out_dir / f"b2_{name}_checks.json").write_text(_json(checks), encoding="utf-8")
    F = cache.get(cache_key(dataset=name, pool="b2", split_arm="all", seed="all", condition="P0_raw",
                            scale_arm="none"), lambda: P.features(w.X, w.fs))
    g = groups_of(w)
    wr = Writer(out_dir, "b2", name)
    for arm, seed, tr, te in splits:
        if not wr.is_done(arm, "P0_raw", seed, 0):
            wr.fit(arm, "P0_raw", seed, 0, arm, F[tr], w.subject[tr], F[te], w.subject[te], g[te])


def run_b3(segs, name, out_dir, seeds, cache):
    w = P.make_windows(segs)
    tr_h, te_h, kind = P.split_heldout(w, name, segs)
    assert P.check_no_overlap(w, tr_h, te_h) == 0
    scales = {"transductive": R.fit_scale(segs)}
    scales["training_only"], n_support = train_support_scale(segs, w, tr_h)
    checks = {"control": "b3", "dataset": name, "heldout_kind": kind, "training_support_samples": n_support,
              "all_samples": int(sum(len(s.data) for s in segs)),
              "scales": {a: {k: v.tolist() for k, v in s.items()} for a, s in scales.items()}}
    (out_dir / f"b3_{name}_checks.json").write_text(_json(checks), encoding="utf-8")
    wr = Writer(out_dir, "b3", name)
    split = f"heldout-{kind}"
    for seed in seeds:
        for cond, params in B3_CONDS:
            label = label_of(cond, params)
            for arm in ("transductive", "training_only"):
                if wr.is_done(arm, label, seed, 0):
                    continue
                rel = release(segs, cond, params, scales[arm], int(seed))
                w_rel = P.make_windows(rel)
                F = P.features(w_rel.X, w_rel.fs)   # used once: keyed for the record, not kept
                _ = cache_key(dataset=name, pool="all", split_arm=split, seed=seed, condition=label, scale_arm=arm)
                tr, te, _k = P.split_heldout(w_rel, name, rel)
                g = groups_of(w_rel)
                wr.fit(arm, label, seed, 0, split, F[tr], w_rel.subject[tr], F[te], w_rel.subject[te], g[te])


CONTROLS = {"b1": run_b1, "b2": run_b2, "b3": run_b3}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    proc, out_dir, control, name = Path(argv[0]), Path(argv[1]), argv[2], argv[3]
    seeds = [int(s) for s in (argv[4] if len(argv) > 4 else "0,1,2,3,4").split(",") if s]
    out_dir.mkdir(parents=True, exist_ok=True)
    segs = P.load(name, proc)
    CONTROLS[control](segs, name, out_dir, seeds, FeatureCache())


if __name__ == "__main__":
    main()
