"""Phase 2 H1 analysis on the CNN pipeline (PHASE2_PROTOCOL.md FROZEN v2, sections 3, 5, 6, 7; execution notes).

Written and tested on synthetic data only, before any production CNN outcome existed (2026-12-07). Uses the frozen
code unchanged: h1_crossfit (point R = 100, seed 20261206; bootstrap B = 1000, seed 20261207; decide; verdict) with
BOTH component levels passed explicitly (a_X = 0.0125, a_M = 0.025; h1_crossfit.decide would otherwise apply a_X to
M as well). Frozen eligible sets and tie order from section 3 (the same constants as h1_phase1_exploratory).

Steps per core dataset (HAPT, MotionSense, WISDM watch):
1. The merge report must be COMPLETE or COMPLETE WITH MISSING OUTCOMES (code/merge_cnn_shards.py); otherwise the
   analysis refuses to run (outputs not final).
2. Primary completeness (s5): for every 3-point eligible candidate and every seed, A1-random and A2-held participant
   rows exist. Otherwise the dataset is INCOMPLETE (no imputation; A1 never filled with A2).
3. Counts K, N [candidate, regime, seed, participant] for the eligible set in the fixed order (A1-random, A2-held),
   then the cross-fitted point statistic and the bootstrap.
4. PASS at (a_X, a_M) = (0.0125, 0.025) and, descriptively, at (0.05, 0.05); category; descriptive 2-of-3 rule (s7).
5. The 5-point sets: same statistic, reported, no verdict.
Wording (s7, frozen interpretation): the 2-of-3 rule is a prespecified DESCRIPTIVE decision rule with no formal 5%
error-control claim; bootstrap bounds are approximate, model-conditional summaries; not meeting the rule means the
pattern was not demonstrated, not that it is absent.
Not here (descriptive, separate): section 8 analyses, the raw CNN-versus-RF attacker comparison, PAMAP2/MHEALTH.
Usage: py -I code/h1_phase2.py <merged_dir> [out_txt]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h1_crossfit as H  # noqa: E402
from h1_phase1_exploratory import ELIG3, ELIG5, ORDER  # noqa: E402

CORE = ("hapt", "motionsense", "wisdm_watch")
SEEDS = (0, 1, 2, 3, 4)
REGIMES = {"A1random": ("A1", "random"), "A2held": ("A2", "heldout")}
LEVELS_PRIMARY = (H.A_X, H.A_M)
LEVELS_DESCRIPTIVE = (0.05, 0.05)
OK_STATES = ("COMPLETE", "COMPLETE WITH MISSING OUTCOMES")


def merge_state(merged: Path, ds: str) -> str:
    rep = (merged / "merge_report.txt").read_text(encoding="utf-8").splitlines()
    line = next((l for l in rep if l.startswith(f"{ds}:")), "")
    for st in ("COMPLETE WITH MISSING OUTCOMES", "INCOMPLETE", "COMPLETE"):
        if line.rstrip().endswith(st):
            return st
    return "NOT MERGED"


def counts(parts: pd.DataFrame, cands: list[str], seeds=SEEDS):
    """-> participant ids, K, N [c, g, s, p], and the list of missing (candidate, regime, seed) cells."""
    order = [c for c in ORDER if c in cands]
    assert order == list(cands), "eligible set must be in the fixed tie order"
    sel = []
    for g, (who, sp) in enumerate(REGIMES.values()):
        x = parts[(parts.who == who) & (parts.regime == sp) & parts.condition.isin(order)]
        sel.append(x.assign(g=g))
    r = pd.concat(sel)
    ids = np.array(sorted(r.loc[r.n_windows > 0, "subject"].unique()))
    K = np.zeros((len(order), len(REGIMES), len(seeds), len(ids)))
    N = np.zeros_like(K)
    ci, si = {c: i for i, c in enumerate(order)}, {s: k for k, s in enumerate(seeds)}
    seen = set()
    for row in r.itertuples(index=False):
        if row.seed not in si or row.subject not in set(ids):
            continue
        p = int(np.searchsorted(ids, row.subject))
        K[ci[row.condition], row.g, si[row.seed], p] = row.n_top1_correct
        N[ci[row.condition], row.g, si[row.seed], p] = row.n_windows
        seen.add((row.condition, row.g, row.seed))
    names = list(REGIMES)
    missing = [(c, names[g], s) for c in order for g in range(len(REGIMES)) for s in seeds if (c, g, s) not in seen]
    return ids, K, N, missing


def analyse(parts: pd.DataFrame, cands: list[str]) -> dict:
    ids, K, N, missing = counts(parts, cands)
    if not cands:
        return {"status": "NO EFFECTIVE PROTECTION ELIGIBLE", "missing": []}
    if missing:
        return {"status": "INCOMPLETE", "missing": missing, "n": len(ids)}
    pt = H.point(K, N, np.arange(len(cands)), ids)
    bt = H.bootstrap(K, N, np.arange(len(cands)), ids)
    prim = H.decide(bt["Xb"], bt["Mb"], *LEVELS_PRIMARY)
    desc = H.decide(bt["Xb"], bt["Mb"], *LEVELS_DESCRIPTIVE)
    return {"status": "PASS" if prim["pass"] else "FAIL", "n": len(ids), "point": pt, "redrawn": bt["redrawn"],
            "primary": prim, "descriptive_005": desc, "missing": []}


def fmt(ds, cands, a):
    if a["status"] in ("INCOMPLETE", "NO EFFECTIVE PROTECTION ELIGIBLE", "NOT MERGED"):
        miss = "; ".join(f"{c} {g} seed {s}" for c, g, s in a.get("missing", [])[:20])
        return f"{ds}: {a['status']}" + (f" (missing: {miss})" if miss else "")
    pt, p, d = a["point"], a["primary"], a["descriptive_005"]
    return (f"{ds}: n={a['n']}, candidates={len(cands)}; mean X={pt['X']:.3f} (fold SD {pt['X_sd_folds']:.3f}), "
            f"upper {1 - LEVELS_PRIMARY[0]:.4f} bound {p['X_upper']:.3f}; mean M={pt['M']:.3f} (fold SD "
            f"{pt['M_sd_folds']:.3f}), {100 * (1 - LEVELS_PRIMARY[1]):.1f}% interval [{p['M_lo']:.3f}, "
            f"{p['M_hi']:.3f}]; share |M|>5 {pt['share_absM_gt5']:.3f}; ties {pt['ties']}; redrawn {a['redrawn']}; "
            f"{p['category']}; at 0.05: {'PASS' if d['pass'] else d['category']}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    merged = Path(argv[0])
    out = Path(argv[1]) if len(argv) > 1 else Path(__file__).resolve().parents[1] / "results" / "phase2_h1.txt"
    states = {ds: merge_state(merged, ds) for ds in CORE}
    lines = ["Phase 2 H1, CNN attack pipeline (PHASE2_PROTOCOL.md FROZEN v2, public commit "
             "3d25a50ded45322f87957fcd6ff1929bf8cb420e; execution notes PHASE2_EXECUTION_NOTES.md).",
             f"R={H.R_POINT} (seed {H.SEED_POINT}), B={H.B_BOOT} (seed {H.SEED_BOOT}), a_X={LEVELS_PRIMARY[0]}, "
             f"a_M={LEVELS_PRIMARY[1]} (per-dataset level 0.025); descriptive count at a=0.05.",
             "The 2-of-3 rule is a prespecified DESCRIPTIVE decision rule; no formal 5% error-control claim. Bootstrap "
             "bounds are approximate, model-conditional summaries. Not meeting the rule means the prespecified pattern "
             "was not demonstrated, not that it is absent.", ""]
    record = {}
    for margin, sets in (("3-point (primary)", ELIG3), ("5-point (descriptive, no verdict)", ELIG5)):
        lines.append(f"== eligible sets: {margin}")
        status, n005 = {}, 0
        for ds in CORE:
            cands = sets[ds]
            if states[ds] not in OK_STATES:
                a = {"status": "NOT MERGED" if states[ds] == "NOT MERGED" else "INCOMPLETE",
                     "missing": [], "merge_state": states[ds]}
            else:
                a = analyse(pd.read_csv(merged / f"cnn_{ds}_participants.csv"), cands)
            lines.append(fmt(ds, cands, a) + (f" [merge: {states[ds]}]" if states[ds] != "COMPLETE" else ""))
            status[ds] = {"PASS": "PASS", "FAIL": "FAIL"}.get(a["status"], "INCOMPLETE")
            n005 += int(a.get("descriptive_005", {}).get("pass", False))
            record[f"{margin}|{ds}"] = {k: v for k, v in a.items() if k not in ("point",)} | (
                {"point": {k: v for k, v in a["point"].items() if np.isscalar(v)}} if "point" in a else {})
        if margin.startswith("3-point"):
            v = H.verdict(status)
            lines.append(f"Descriptive 2-of-3 rule at per-dataset level 0.025: {v} "
                         f"({sum(x == 'PASS' for x in status.values())}/3 PASS, "
                         f"{sum(x == 'INCOMPLETE' for x in status.values())} incomplete); "
                         f"descriptive count at 0.05: {n005}/3 PASS")
            record["verdict"] = v
        lines.append("")
    txt = "\n".join(lines)
    out.write_text(txt + "\n", encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(record, indent=1, default=lambda o: o.item()
                                                   if hasattr(o, "item") else str(o)), encoding="utf-8")
    print(txt)
    return record


if __name__ == "__main__":
    main()
