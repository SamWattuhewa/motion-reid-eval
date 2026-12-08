"""Phase 2 CNN attacker runner (PHASE2_PROTOCOL.md FROZEN v2, sections 2-5; public commit 3d25a50).

An additional learned-feature attack pipeline adapted from Aquino et al. 2022 CNN1 (section 4 table):
4 blocks x (2 Conv1d, 100 maps, kernel 8, 'same' padding, ReLU); MaxPool1d(2, ceil_mode=True) after blocks 1-3;
global average pooling, dropout 0.5, linear to the enrolled participants (softmax inside the cross-entropy).
Adam lr 1e-3, betas (0.9, 0.999), no weight decay; batch 256; at most 100 epochs; early stop after 15 epochs without a
new best validation window top-1; checkpoint = best epoch (ties -> earliest); no refit.

Pipeline: every released recording is mapped back to the native rate and length with Phase 1's back_to_native BEFORE
windowing, for A1 and A2 alike, so all conditions share the raw window grid (asserted) and the raw splits.
  A1: one CNN per (regime, seed) on raw training windows, applied to every condition's test windows (raw: A1 = A2).
  A2: one CNN per (condition, regime, seed) on that condition's training windows.
Regimes: random (split_random) and held-out (core: split_heldout; PAMAP2/MHEALTH: temporal, guard 4 windows).
Validation from training data only (section 4); standardisation from the fit indices of the attacker's own data.
Random streams: SeedSequence([20261206, seed]).spawn(2) -> (1) validation draw, (2) PyTorch init and batch order.

Outputs in <out_dir> (frozen aggregations only):
  cnn_<dataset>_participants.csv  per participant x condition x who x regime x seed: windows, top-1 correct, top-5 hits,
                                  recording groups, recording-level correct (Phase 1 summary format)
  cnn_<dataset>_fits.csv          per training: status, attempts, epochs run, best epoch, best validation top-1, sizes
  cnn_<dataset>_checks.json       no-op check, grid identity, validation sizes, participant pool, versions
Failures (section 5): an error, a non-finite loss or no checkpoint -> retried at most twice with identical settings;
then recorded as failed (missing), never replaced. Finished trainings are skipped on restart.

Usage:
  python code/run_cnn.py <processed_dir> <out_dir> <dataset> [seeds "0,1,2,3,4"] [--regimes random,heldout]
  python code/run_cnn.py <processed_dir> <out_dir> hapt --smoke   (section 4 engineering smoke test: HAPT raw, seed 0,
                                                                   A2-random, 3 epochs; no test outputs)
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

warnings.filterwarnings("ignore", category=RuntimeWarning)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as P  # noqa: E402
import protections as R  # noqa: E402
from run_grid import back_to_native, release  # noqa: E402

CORE = ("hapt", "motionsense", "wisdm_watch")
EXTRA = ("pamap2", "mhealth")
CANDIDATES = [("P1_downsample", {"target_hz": h}) for h in (25, 10, 5, 2)] + \
             [("P3_quantise", {"levels": k}) for k in (64, 16, 4)] + \
             [("P4_noise", {"sigma": s}) for s in (0.1, 0.25, 0.5, 1.0)]
SS_BASE = 20261206
GUARD_EXTRA = 4
VAL_FRAC = 0.15
MAPS, KERNEL, BLOCKS = 100, 8, 4
LR, BATCH, MAX_EPOCHS, PATIENCE, DROPOUT = 1e-3, 256, 100, 15, 0.5
FIT_COLS = ["dataset", "who", "condition", "regime", "seed", "status", "attempts", "error", "n_fit", "n_val",
            "n_val_participants", "n_test", "n_classes", "epochs_run", "best_epoch", "best_val_top1", "seconds",
            "device"]
PART_COLS = ["dataset", "condition", "who", "regime", "seed", "subject", "n_windows", "n_top1_correct", "n_top5_hit",
             "n_groups", "n_groups_correct"]


def label_of(cond, params):
    return cond + ("" if not params else "_" + "_".join(str(v) for v in params.values()))


# ------------------------------------------------------------------ data preparation
def prepare(segs: list, name: str) -> list:
    """PAMAP2: 100 -> 50 Hz polyphase before any protection (section 2). Others unchanged."""
    if name != "pamap2":
        return segs
    out = []
    for s in segs:
        assert s.fs == 100.0, s.fs
        out.append(P.Segment(s.subject, s.session, s.activity, 50.0,
                             signal.resample_poly(s.data, 1, 2, axis=0).astype(np.float32)))
    return out


def splits_for(w, segs, name, seed) -> dict:
    """Raw-grid splits: {'random': (tr, te), 'heldout': (tr, te)}."""
    out = {"random": P.split_random(w, seed)}
    if name in CORE:
        tr, te, _ = P.split_heldout(w, name, segs)
    else:
        tr, te = P.split_temporal(w, segs, guard=GUARD_EXTRA)
    out["heldout"] = (tr, te)
    return out


def native_release(segs, cond, params, scale, seed):
    """Released recordings mapped back to the native rate and length (section 4 pipeline)."""
    rel = release(segs, cond, params, scale, seed)
    return [P.Segment(s.subject, s.session, s.activity, s.fs, back_to_native(r.data, r.fs, s.fs, len(s.data)))
            for s, r in zip(segs, rel)]


def is_noop(segs, cond, params, scale, seed) -> bool:
    """Released arrays identical to raw (checked on the released data, before any training; section 3)."""
    rel = release(segs, cond, params, scale, seed)
    return all(r.fs == s.fs and r.data.shape == s.data.shape and np.array_equal(r.data, s.data)
               for s, r in zip(segs, rel))


def same_grid(w_a, w_b) -> bool:
    return np.array_equal(w_a.seg, w_b.seg) and np.array_equal(w_a.start, w_b.start)


# ------------------------------------------------------------------ validation and standardisation
def _k(n: int) -> int:
    return 0 if n < 2 else max(1, int(round(VAL_FRAC * n)))


def validation_split(w, tr: np.ndarray, regime: str, rng: np.random.Generator):
    """-> (fit_idx, val_idx, dropped_idx). Random regimes: a random 15% of each participant's training windows
    (overlap with fit windows allowed, as in that regime). Held-out regimes: the last 15% in time of each participant's
    training windows within each training segment (at least one per participant with >= 2 training windows), and fit
    windows sharing samples with a validation window are dropped."""
    L = len(w.X[0])
    tr = np.sort(np.asarray(tr))
    val = []
    for u in np.unique(w.subject[tr]):
        idx = tr[w.subject[tr] == u]
        k = _k(len(idx))
        if k == 0:
            continue
        if regime == "random":
            val.extend(rng.choice(idx, k, replace=False).tolist())
            continue
        chosen = []
        for g in np.unique(w.seg[idx]):
            gi = idx[w.seg[idx] == g]
            gi = gi[np.argsort(w.start[gi], kind="stable")]
            kg = int(round(VAL_FRAC * len(gi)))
            if kg:
                chosen.extend(gi[-kg:].tolist())
        if not chosen:                        # participant total must be >= 1: last window of the longest segment
            segs_u, counts = np.unique(w.seg[idx], return_counts=True)
            g = segs_u[np.argmax(counts)]
            gi = idx[w.seg[idx] == g]
            chosen = [int(gi[np.argmax(w.start[gi])])]
        val.extend(chosen)
    val = np.array(sorted(val), dtype=int)
    rest = np.setdiff1d(tr, val)
    if regime == "random" or len(val) == 0:
        return rest, val, np.array([], int)
    vs = {}
    for i in val:
        vs.setdefault(int(w.seg[i]), []).append(int(w.start[i]))
    keep = np.array([not any(abs(int(w.start[i]) - s) < L for s in vs.get(int(w.seg[i]), ())) for i in rest], bool)
    return rest[keep], val, rest[~keep]


def standardiser(X: np.ndarray):
    """X (n, L, C) fit windows -> per-channel mean and SD (SD < 1e-8 -> 1, centring only)."""
    mu = X.mean((0, 1))
    sd = X.std((0, 1))
    sd = np.where(sd < 1e-8, 1.0, sd)
    return mu.astype(np.float32), sd.astype(np.float32)


# ------------------------------------------------------------------ model and training
def build_model(n_channels: int, n_classes: int):
    import torch.nn as nn
    layers, c = [], n_channels
    for b in range(BLOCKS):
        layers += [nn.Conv1d(c, MAPS, KERNEL, padding="same"), nn.ReLU(),
                   nn.Conv1d(MAPS, MAPS, KERNEL, padding="same"), nn.ReLU()]
        if b < BLOCKS - 1:
            layers.append(nn.MaxPool1d(2, 2, ceil_mode=True))
        c = MAPS
    layers += [nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(DROPOUT), nn.Linear(MAPS, n_classes)]
    return nn.Sequential(*layers)


def early_stop_trace(val_acc: list[float], patience: int = PATIENCE, max_epochs: int = MAX_EPOCHS):
    """Checkpoint rule on a sequence of per-epoch validation accuracies -> (best_epoch (1-based), epochs_run).
    A new best must be strictly greater (ties -> earliest epoch); stop after `patience` epochs without one."""
    best, best_ep, since = -np.inf, 0, 0
    for ep, a in enumerate(val_acc[:max_epochs], 1):
        if a > best:
            best, best_ep, since = a, ep, 0
        else:
            since += 1
        if since >= patience:
            return best_ep, ep
    return best_ep, min(len(val_acc), max_epochs)


def _set_determinism(torch):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_cnn(Xfit, yfit, Xval, yval, n_classes, torch_seed: int, max_epochs=MAX_EPOCHS, device=None):
    """-> (model at best epoch, log dict). Raises on a non-finite loss or when no checkpoint is saved."""
    import torch
    _set_determinism(torch)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(torch_seed)
    gen = torch.Generator().manual_seed(torch_seed)
    C = Xfit.shape[2]
    model = build_model(C, n_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, betas=(0.9, 0.999), weight_decay=0.0)
    lossf = torch.nn.CrossEntropyLoss()
    Xf = torch.from_numpy(np.ascontiguousarray(Xfit.transpose(0, 2, 1)))
    yf = torch.from_numpy(yfit.astype(np.int64))
    Xv = torch.from_numpy(np.ascontiguousarray(Xval.transpose(0, 2, 1)))
    best, best_ep, since, state, losses, ep = -np.inf, 0, 0, None, [], 0
    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(Xf), generator=gen)
        tot = 0.0
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            loss = lossf(model(Xf[b].to(device)), yf[b].to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {ep}")
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
        losses.append(tot / len(Xf))
        acc = float((predict_proba(model, Xv, device).argmax(1) == yval).mean()) if len(yval) else np.nan
        if acc > best:
            best, best_ep, since = acc, ep, 0
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            since += 1
        if since >= PATIENCE:
            break
    if state is None:
        raise RuntimeError("no checkpoint saved")
    model.load_state_dict(state)
    return model, {"epochs_run": ep, "best_epoch": best_ep, "best_val_top1": best, "train_loss": losses,
                   "device": device}


def predict_proba(model, X, device, batch=1024):
    import torch
    model.eval()
    if isinstance(X, np.ndarray):
        X = torch.from_numpy(np.ascontiguousarray(X.transpose(0, 2, 1)))
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(torch.softmax(model(X[i:i + batch].to(device)), 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 1))


def participant_counts(P_, classes, y_true, groups) -> list[dict]:
    """Per-participant window and recording-level counts from probabilities P_ (n, K) over `classes`."""
    pred = classes[P_.argmax(1)]
    top5 = np.argsort(P_, 1)[:, -5:]
    pos = np.searchsorted(classes, y_true)
    hit5 = (top5 == pos[:, None]).any(1)
    rows = []
    for u in np.unique(y_true):
        m = y_true == u
        gk = np.unique(groups[m])
        rc = sum(int(classes[P_[groups == g].mean(0).argmax()] == u) for g in gk)
        rows.append({"subject": u, "n_windows": int(m.sum()), "n_top1_correct": int((pred[m] == u).sum()),
                     "n_top5_hit": int(hit5[m].sum()), "n_groups": len(gk), "n_groups_correct": rc})
    return rows


# ------------------------------------------------------------------ runner
def streams(seed: int):
    v, t = np.random.SeedSequence([SS_BASE, int(seed)]).spawn(2)
    return np.random.default_rng(v), int(t.generate_state(1)[0])


class Out:
    def __init__(self, out_dir: Path, name: str):
        self.fits = out_dir / f"cnn_{name}_fits.csv"
        self.parts = out_dir / f"cnn_{name}_participants.csv"
        self.name = name
        self.done = set()
        if self.fits.exists():
            d = pd.read_csv(self.fits)
            self.done = {(a, b, c, int(s)) for a, b, c, s in zip(d.who, d.condition, d.regime, d.seed)}
        # Prediction rows are committed before the completion row. Discard orphan rows
        # from an interrupted fit before restarting it; exhausted failures remain terminal.
        if self.parts.exists():
            parts = pd.read_csv(self.parts)
            keep = [(who, "P0_raw" if who == "A1" else cond, regime, int(seed)) in self.done
                    for who, cond, regime, seed in zip(parts.who, parts.condition, parts.regime, parts.seed)]
            if not all(keep):
                self.atomic_csv(parts.loc[keep], self.parts)


    @staticmethod
    def atomic_csv(frame, path):
        tmp = path.with_suffix(".tmp")
        frame.to_csv(tmp, index=False)
        tmp.replace(path)

    def fit_row(self, row):
        new = pd.DataFrame([row]).reindex(columns=FIT_COLS)
        old = pd.read_csv(self.fits) if self.fits.exists() else new.iloc[:0]
        self.atomic_csv(pd.concat([old, new], ignore_index=True), self.fits)
        self.done.add((row["who"], row["condition"], row["regime"], int(row["seed"])))

    def part_rows(self, rows):
        new = pd.DataFrame(rows).reindex(columns=PART_COLS)
        old = pd.read_csv(self.parts) if self.parts.exists() else new.iloc[:0]
        self.atomic_csv(pd.concat([old, new], ignore_index=True), self.parts)


def _stack(w, idx, mu, sd):
    return ((np.stack([w.X[i] for i in idx]).astype(np.float32) - mu) / sd).astype(np.float32)


def fit_with_retries(Xfit, yfit, Xval, yval, n_classes, tseed, retries=2):
    err = ""
    for attempt in range(1, retries + 2):
        try:
            model, log = train_cnn(Xfit, yfit, Xval, yval, n_classes, tseed)
            return model, log, attempt, ""
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
    return None, None, retries + 1, err


def run_dataset(proc: Path, out_dir: Path, name: str, seeds, regimes=("random", "heldout"),
                conditions=None, attackers=("A1", "A2")):
    import torch
    if not set(attackers) <= {"A1", "A2"} or not attackers:
        raise ValueError("attackers must be A1 and/or A2")
    if not set(regimes) <= {"random", "heldout"} or not regimes:
        raise ValueError("regimes must be random and/or heldout")
    known = {label_of(c, p) for c, p in CANDIDATES}
    if conditions is not None and (not conditions or not set(conditions) <= known):
        raise ValueError("unknown or empty condition selection")
    out_dir.mkdir(parents=True, exist_ok=True)
    scope = {"dataset": name, "seeds": list(seeds), "regimes": list(regimes),
             "conditions": sorted(conditions) if conditions is not None else None, "attackers": list(attackers)}
    scope_path = out_dir / "shard_scope.json"
    if scope_path.exists() and json.loads(scope_path.read_text()) != scope:
        raise ValueError("output directory belongs to a different shard")
    scope_path.write_text(json.dumps(scope, indent=2))
    segs = prepare(P.load(name, proc), name)
    scale = R.fit_scale(segs)
    w_raw = P.make_windows(segs)
    groups = np.array([f"{u}|{s}|{a}" for u, s, a in zip(w_raw.subject, w_raw.session, w_raw.activity)])
    o = Out(out_dir, name)
    checks = {"dataset": name, "torch": torch.__version__, "cuda": torch.cuda.is_available(), "seeds": list(seeds),
              "regimes": list(regimes), "fs": w_raw.fs, "window_len": len(w_raw.X[0]), "noop": {}, "seed_checks": {}}
    # participant pool (PAMAP2/MHEALTH: removed if no training or test window under either split in any seed)
    removed = set()
    if name in EXTRA:
        for seed in seeds:
            for tr, te in splits_for(w_raw, segs, name, seed).values():
                subs = set(np.unique(w_raw.subject).tolist())
                removed |= subs - (set(np.unique(w_raw.subject[tr]).tolist()) & set(np.unique(w_raw.subject[te]).tolist()))
    checks["removed_participants"] = sorted(removed)
    keep = ~np.isin(w_raw.subject, list(removed)) if removed else np.ones(len(w_raw.subject), bool)
    classes = np.unique(w_raw.subject[keep])
    checks["n_participants"], checks["chance"] = len(classes), 1 / len(classes)
    # no-op check on the released data (seed 0 and every seed for noise is unnecessary: noise is never a no-op unless
    # sigma = 0; checked per seed anyway for the record)
    cands = []
    for cond, params in CANDIDATES:
        lab = label_of(cond, params)
        noop = any(is_noop(segs, cond, params, scale, s) for s in seeds)
        checks["noop"][lab] = noop
        if not noop:
            cands.append((cond, params, lab))
    if conditions is not None and not set(conditions) <= {lab for _, _, lab in cands}:
        raise ValueError("selected condition is a no-op on this dataset")
    (out_dir / f"cnn_{name}_checks.json").write_text(json.dumps(checks, indent=1, default=str), encoding="utf-8")

    for seed in seeds:
        sp = {k: tuple(np.asarray(x)[keep[np.asarray(x)]] for x in v)
              for k, v in splits_for(w_raw, segs, name, seed).items() if k in regimes}
        if name in CORE and "heldout" in sp:
            assert P.check_no_overlap(w_raw, *sp["heldout"]) == 0
        # native-grid windows of every candidate (identity of the window grid asserted)
        nat = {}
        for cond, params, lab in cands:
            if "A1" not in attackers and conditions is not None and lab not in conditions:
                continue
            w_n = P.make_windows(native_release(segs, cond, params, scale, seed))
            assert same_grid(w_raw, w_n), f"{name} {lab} seed {seed}: window grid differs from raw"
            nat[lab] = w_n
        sc = {}
        for regime, (tr, te) in sp.items():
            # stream 1 (validation draw) is used only by the random regime; held-out validation is deterministic.
            # A fresh stream per (seed, regime) keeps the draw independent of which regimes a kernel runs.
            vrng, tseed = streams(seed)
            fit, val, dropped = validation_split(w_raw, tr, regime, vrng)
            sc[regime] = {"n_fit": len(fit), "n_val": len(val), "n_dropped": len(dropped),
                          "val_participants": int(len(np.unique(w_raw.subject[val]))),
                          "no_val_participants": sorted(set(classes.tolist()) - set(np.unique(w_raw.subject[val]).tolist()))}
            yidx = np.searchsorted(classes, w_raw.subject)
            jobs = ([("A1", "P0_raw", w_raw)] if "A1" in attackers else []) + [
                ("A2", lab, nat[lab]) for _, _, lab in cands
                if "A2" in attackers and (conditions is None or lab in conditions)]
            a1_model = None
            for who, lab, w_train in jobs:
                # A1 trains once on raw and evaluates every condition (raw included); A2 trains per condition
                need_eval = [(lab, w_train)] if who == "A2" else [("P0_raw", w_raw)] + [(l, nat[l]) for _, _, l in cands]
                if who == "A2" and (who, lab, regime, seed) in o.done:
                    continue
                if who == "A1" and ("A1", "P0_raw", regime, seed) in o.done:
                    continue
                t = time.time()
                mu, sd = standardiser(np.stack([w_train.X[i] for i in fit]).astype(np.float32))
                Xf, Xv = _stack(w_train, fit, mu, sd), _stack(w_train, val, mu, sd) if len(val) else \
                    np.zeros((0,) + np.asarray(w_train.X[0]).shape, np.float32)
                model, log, attempts, err = fit_with_retries(Xf, yidx[fit], Xv, yidx[val], len(classes), tseed)
                row = dict(dataset=name, who=who, condition=lab, regime=regime, seed=int(seed), attempts=attempts,
                           error=err[:300], n_fit=len(fit), n_val=len(val), n_val_participants=sc[regime]["val_participants"],
                           n_test=len(te), n_classes=len(classes), status="ok" if model is not None else "failed")
                if model is not None:
                    prows = []
                    for elab, w_eval in need_eval:
                        Pt = predict_proba(model, _stack(w_eval, te, mu, sd), log["device"])
                        for r in participant_counts(Pt, classes, w_raw.subject[te], groups[te]):
                            prows.append(dict(dataset=name, condition=elab, who=who, regime=regime, seed=int(seed), **r))
                    o.part_rows(prows)
                    row.update(epochs_run=log["epochs_run"], best_epoch=log["best_epoch"],
                               best_val_top1=log["best_val_top1"], device=log["device"])
                row["seconds"] = round(time.time() - t, 1)
                o.fit_row(row)
                print(f"cnn {name} {who} {lab} {regime} seed{seed}: {row['status']} epochs {row.get('epochs_run')} "
                      f"best {row.get('best_epoch')} val {row.get('best_val_top1')} ({row['seconds']}s)", flush=True)
        checks["seed_checks"][int(seed)] = sc
        (out_dir / f"cnn_{name}_checks.json").write_text(json.dumps(checks, indent=1, default=str), encoding="utf-8")


def smoke(proc: Path, out_dir: Path):
    """Section 4 engineering smoke test: HAPT raw, seed 0, A2-random, 3 epochs; shapes, memory, loss decrease.
    Computes no test outputs."""
    import torch
    segs = P.load("hapt", proc)
    w = P.make_windows(segs)
    tr, te = P.split_random(w, 0)
    vrng, tseed = streams(0)
    fit, val, _ = validation_split(w, tr, "random", vrng)
    classes = np.unique(w.subject)
    y = np.searchsorted(classes, w.subject)
    mu, sd = standardiser(np.stack([w.X[i] for i in fit]).astype(np.float32))
    t = time.time()
    _, log = train_cnn(_stack(w, fit, mu, sd), y[fit], _stack(w, val, mu, sd), y[val], len(classes), tseed,
                       max_epochs=3)
    rep = {"device": log["device"], "torch": torch.__version__, "n_fit": len(fit), "n_val": len(val),
           "train_loss": log["train_loss"], "loss_decreased": log["train_loss"][-1] < log["train_loss"][0],
           "seconds": round(time.time() - t, 1),
           "max_gpu_mem_mb": (torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cnn_smoke.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(rep, flush=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    proc, out_dir = Path(argv[0]), Path(argv[1])
    if "--smoke" in argv:
        return smoke(proc, out_dir)
    name = argv[2]
    flags = ("--regimes", "--conditions", "--attackers")
    skip = {argv.index(flag) + 1 for flag in flags if flag in argv}
    pos = [a for i, a in enumerate(argv) if i >= 3 and i not in skip and not a.startswith("--")]
    seeds = [int(s) for s in (pos[0] if pos else "0,1,2,3,4").split(",") if s]
    regimes = argv[argv.index("--regimes") + 1].split(",") if "--regimes" in argv else ["random", "heldout"]
    conditions = argv[argv.index("--conditions") + 1].split(",") if "--conditions" in argv else None
    attackers = argv[argv.index("--attackers") + 1].split(",") if "--attackers" in argv else ["A1", "A2"]
    run_dataset(proc, out_dir, name, seeds, regimes, conditions, attackers)


if __name__ == "__main__":
    main()
