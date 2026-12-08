"""Main grid (RQ1, RQ3): every protection x strength, attackers A1 and A2, plus activity utility.

  A2 (retraining attacker): trained on RELEASED enrolment windows, tested on released test windows.
  A1 (raw-trained attacker): trained on RAW enrolment windows, tested on released test windows. Defined only for
     protections that keep the raw data format (P1 downsampling, mapped back to the native rate; P3 quantisation;
     P4 noise). For P2/P5/P6 the released format differs, so an attacker must be built for that format, and A1 is
     the same as A2. These are reported as A1 = n/a.
  Utility: activity classifier retrained on released data, leave-subjects-out.

Protections are applied to whole recordings before windowing (publisher view). Re-id splits: random and held-out.
Splits: random (prior-work protocol, 50%-overlapping windows on both sides), random-purged (same test windows,
train windows sharing samples with any test window dropped: overlap sensitivity) and held-out.
PAMAP2 / MHEALTH (Phase 2, PHASE2_PROTOCOL.md sections 2, 2.1, 3; descriptive): PAMAP2 is resampled 100 -> 50 Hz
(polyphase) before any protection; the held-out split is the temporal block per segment with a 4-window guard (10.24 s)
on every grid; only raw and the 11 candidate settings are run; participants without a training or a test window under
either split in any of seeds 0-4 are removed from every split before any outcome (listed in <results_csv>.pool.json).
Core datasets are unchanged.
Usage: py -I code/run_grid.py <processed_dir> <results_csv> <dataset> [seeds=1 | "0,2,4"] [--preds <dir>]
Appends one row per (condition, seed, split, attacker/task); finished rows are skipped on restart.
--preds: also save per-window/per-recording predictions, one .npz per (dataset, condition, seed), keys
"<who>|<split>|<field>", for participant-cluster uncertainty (rows already done are not re-predicted).
"""
import sys
import time
from pathlib import Path

import warnings

import numpy as np
import pandas as pd

# Flat windows (heavy quantisation) give NaN skew/kurtosis/correlation; features() maps these to 0 like the
# reference extractor, so the warnings are expected and only flood the log.
warnings.filterwarnings("ignore", category=RuntimeWarning)
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as P  # noqa: E402
import protections as R  # noqa: E402

FORMAT_KEEPING = {"P1_downsample", "P3_quantise", "P4_noise"}
EXTRA = ("pamap2", "mhealth")
GUARD_EXTRA = 4
EXTRA_CONDS = {"P0_raw", "P1_downsample_25", "P1_downsample_10", "P1_downsample_5", "P1_downsample_2",
               "P3_quantise_64", "P3_quantise_16", "P3_quantise_4", "P4_noise_0.1", "P4_noise_0.25", "P4_noise_0.5",
               "P4_noise_1.0"}
# Fixed column order: batches differ in which keys they carry (A1 n/a rows add `note`), so every append is
# reindexed to this list or the CSV becomes ragged.
COLS = ["dataset", "condition", "protection", "seed", "fs_released", "n_features", "who", "split", "n_train",
        "n_test", "top1", "top5", "recording_acc", "chance", "macro_f1", "acc", "note"]


def back_to_native(y: np.ndarray, fs_new: float, fs: float, n: int) -> np.ndarray:
    """Map a downsampled recording back to the native rate and length (what a raw-trained attacker would do)."""
    if fs_new == fs:
        return y
    from fractions import Fraction
    fr = Fraction(fs / fs_new).limit_denominator(100)
    z = signal.resample_poly(y, fr.numerator, fr.denominator, axis=0)
    if len(z) >= n:
        return z[:n].astype(np.float32)
    return np.vstack([z, np.repeat(z[-1:], n - len(z), 0)]).astype(np.float32)


def release(segs, name, params, scale, seed):
    out = []
    for i, s in enumerate(segs):
        rng = np.random.default_rng([seed, i])
        y, fs_new = R.apply(name, params, s.data, s.fs, scale, rng)
        out.append(P.Segment(s.subject, s.session, s.activity, fs_new, y))
    return out


def prepare_extra(segs, name):
    """PAMAP2: 100 -> 50 Hz polyphase before any protection (as run_cnn.prepare). Others unchanged."""
    if name != "pamap2":
        return segs
    out = []
    for s in segs:
        assert s.fs == 100.0, s.fs
        out.append(P.Segment(s.subject, s.session, s.activity, 50.0,
                             signal.resample_poly(s.data, 1, 2, axis=0).astype(np.float32)))
    return out


def heldout(w, name, segs):
    """Held-out split: core datasets as Phase 1; PAMAP2/MHEALTH temporal with the 4-window guard."""
    if name in EXTRA:
        return (*P.split_temporal(w, segs, guard=GUARD_EXTRA), "temporal")
    return P.split_heldout(w, name, segs)


def removed_participants(w_raw, segs, name, seeds=range(5)) -> list:
    """PAMAP2/MHEALTH pool: no training or no test window under either split in any seed (section 2)."""
    if name not in EXTRA:
        return []
    subs, out = set(np.unique(w_raw.subject).tolist()), set()
    tr_h, te_h, _ = heldout(w_raw, name, segs)
    for seed in seeds:
        for tr, te in (P.split_random(w_raw, seed), (tr_h, te_h)):
            out |= subs - (set(np.unique(w_raw.subject[tr]).tolist()) & set(np.unique(w_raw.subject[te]).tolist()))
    return sorted(out)


def main():
    proc, out_csv, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    # seeds: a count ("5" -> 0..4) or an explicit list ("2" alone means count; use "2," for seed 2 only)
    arg = sys.argv[4] if len(sys.argv) > 4 else "1"
    seeds = [int(s) for s in arg.split(",") if s] if "," in arg else range(int(arg))
    preds_dir = Path(sys.argv[sys.argv.index("--preds") + 1]) if "--preds" in sys.argv else None
    done = set()
    if out_csv.exists():
        d = pd.read_csv(out_csv)
        done = set(zip(d.dataset, d.condition, d.seed, d.split, d.who))
    segs = prepare_extra(P.load(name, proc), name)
    removed = removed_participants(P.make_windows(segs), segs, name)
    if name in EXTRA:
        import json
        Path(str(out_csv) + ".pool.json").write_text(json.dumps({"dataset": name, "removed": removed}))

    def drop(idx, subj):
        idx = np.asarray(idx)
        return idx[~np.isin(subj[idx], removed)] if removed else idx
    scale = R.fit_scale(segs)
    w_raw = P.make_windows(segs)
    F_raw = P.features(w_raw.X, w_raw.fs)
    groups = np.array([f"{u}|{s}|{a}" for u, s, a in zip(w_raw.subject, w_raw.session, w_raw.activity)])
    tr_h, te_h, kind = heldout(w_raw, name, segs)
    tr_h, te_h = drop(tr_h, w_raw.subject), drop(te_h, w_raw.subject)
    assert P.check_no_overlap(w_raw, tr_h, te_h) == 0

    for seed in seeds:
        tr_r, te_r = (drop(x, w_raw.subject) for x in P.split_random(w_raw, seed))
        tr_p, te_p = P.purge_overlap(w_raw, tr_r, te_r)
        assert P.check_no_overlap(w_raw, tr_p, te_p) == 0
        splits = {"random": (tr_r, te_r), "random-purged": (tr_p, te_p), f"heldout-{kind}": (tr_h, te_h)}
        for cond, plist in R.GRID.items():
            for params in plist:
                label = cond + ("" if not params else "_" + "_".join(str(v) for v in params.values()))
                if name in EXTRA and label not in EXTRA_CONDS:
                    continue
                t = time.time()
                rel = release(segs, cond, params, scale, seed)
                rows, pred_store = [], {}

                def keep_preds(who, split, r, te):
                    pr = r.pop("_preds", None)
                    if pr is not None:
                        pred_store[f"{who}|{split}|test_idx"] = np.asarray(te)
                        for k, v in pr.items():
                            pred_store[f"{who}|{split}|{k}"] = np.asarray(v).astype(str) if v.dtype == object else v
                # ---- released windows, in the released format (A2 and utility)
                if cond == "P6_summary":
                    w_rel = w_raw
                    F_rel = R.summary_features(w_raw.X)
                else:
                    w_rel = P.make_windows(rel)
                    F_rel = P.features(w_rel.X, w_rel.fs)
                g_rel = np.array([f"{u}|{s}|{a}" for u, s, a in zip(w_rel.subject, w_rel.session, w_rel.activity)])
                rel_segs_for_split = rel if cond != "P6_summary" else segs
                tr_rh, te_rh, _ = heldout(w_rel, name, rel_segs_for_split)
                tr_rh, te_rh = drop(tr_rh, w_rel.subject), drop(te_rh, w_rel.subject)
                tr_rr, te_rr = (drop(x, w_rel.subject) for x in P.split_random(w_rel, seed))
                rel_splits = {"random": (tr_rr, te_rr), "random-purged": P.purge_overlap(w_rel, tr_rr, te_rr),
                              f"heldout-{kind}": (tr_rh, te_rh)}
                for split, (tr, te) in rel_splits.items():
                    if (name, label, seed, split, "A2") in done:
                        continue
                    r = P.eval_reid(F_rel[tr], w_rel.subject[tr], F_rel[te], w_rel.subject[te], g_rel[te], seed,
                                    return_preds=preds_dir is not None)
                    keep_preds("A2", split, r, te)
                    rows.append(dict(who="A2", split=split, n_train=len(tr), n_test=len(te), **r))
                # ---- A1: raw-trained attacker on released test windows mapped to the raw format
                w_nat = None
                for split, (tr, te) in splits.items():
                    if (name, label, seed, split, "A1") in done:
                        continue
                    if cond == "P0_raw" or cond in FORMAT_KEEPING:
                        if w_nat is None:
                            native = [P.Segment(s.subject, s.session, s.activity, s.fs,
                                                back_to_native(r_.data, r_.fs, s.fs, len(s.data)))
                                      for s, r_ in zip(segs, rel)]
                            w_nat = P.make_windows(native)
                            assert len(w_nat.X) == len(w_raw.X)
                        F_nat = P.features([w_nat.X[i] for i in te], w_raw.fs)
                        r = P.eval_reid(F_raw[tr], w_raw.subject[tr], F_nat, w_raw.subject[te], groups[te], seed,
                                        return_preds=preds_dir is not None)
                        keep_preds("A1", split, r, te)
                        rows.append(dict(who="A1", split=split, n_train=len(tr), n_test=len(te), **r))
                    else:
                        rows.append(dict(who="A1", split=split, note="n/a: format changed, A1 = A2"))
                # ---- utility: activity, retrained on released data, leave-subjects-out
                if (name, label, seed, "lso", "activity") not in done:
                    tr, te = (drop(x, w_rel.subject) for x in P.split_lso(w_rel, seed))
                    r = P.eval_activity(F_rel[tr], w_rel.activity[tr], F_rel[te], w_rel.activity[te], seed,
                                        subject_te=w_rel.subject[te] if preds_dir is not None else None)
                    keep_preds("activity", "lso", r, te)
                    rows.append(dict(who="activity", split="lso", n_train=len(tr), n_test=len(te), **r))
                if rows:
                    df = pd.DataFrame([dict(dataset=name, condition=label, protection=cond, seed=seed,
                                            fs_released=rel[0].fs, n_features=F_rel.shape[1], **x) for x in rows])
                    df = df.reindex(columns=COLS)
                    if pred_store:  # write predictions before the CSV rows, so a resumed row always has them
                        pf = preds_dir / name / f"{label}_s{seed}.npz"
                        pf.parent.mkdir(parents=True, exist_ok=True)
                        if pf.exists():
                            old = dict(np.load(pf, allow_pickle=False))
                            pred_store = {**old, **pred_store}
                        np.savez_compressed(pf, **pred_store)
                    df.to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
                print(f"{name} seed{seed} {label}: {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
