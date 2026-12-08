"""Phase 2 descriptive analyses (PHASE2_PROTOCOL.md FROZEN v2, sections 7 and 8; NO verdict). Written and tested on
synthetic data before any production CNN outcome existed (2026-12-07).

Reads the merged CNN outputs (code/merge_cnn_shards.py) and, for the random-forest comparison, Phase 1 per-participant
summaries (results/confirm/summaries for the core datasets; the PAMAP2/MHEALTH RF summaries once their grid has run).
Light numpy on per-participant counts; no model is trained.

A. Raw attacker strength (s7): raw-data window top-1 per regime and seed, CNN (A1 on raw) versus RF (Phase 1 A1 on
   raw). "The CNN pipeline had higher raw held-out top-1" may be said for a dataset only if CNN > RF in at least 4 of
   5 seeds; this does not establish strength on protected data. No best-of-two choice is computed.
B. Fixed-selection quantities (s8), as the Phase 1 tables: per margin (3, 5) and procedure (A1-random, A1-held,
   A2-random), the choice, its selection cost against the A2-held best and its misstatement; paired participant-cluster
   bootstrap (B = 2000, seed 20261205), CONDITIONAL ON THE FIXED SELECTIONS. Ties within 1e-9 resolve to the tied
   candidate with the highest A2-held risk (Phase 1 fixed-selection rule).
C. Cross-fitted X and M (s6 statistic, frozen code) for the attacker-only (A2-random) and A1-held procedures; no
   decision.
D. Metric sensitivity (s8, exploratory): top-5 and recording-level excess of the top-1 reference choice against the
   metric-best eligible candidate, agreement share over replicates, and the naive choice's misstatement on each metric.
E. PAMAP2 / MHEALTH (s8): B for CNN and RF pipelines once their eligible sets are fixed from the RF utility results
   (file <rf_extra>/eligible.json); otherwise only A for those datasets is reported. Descriptive breadth only.
Missing cells are reported as missing, never imputed; A1 is never filled with A2.
Usage: py -I code/phase2_descriptive.py <merged_dir> [--rf-extra <dir>] [--out <txt>]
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

REL = Path(__file__).resolve().parents[1]
RF_CORE = REL / "results" / "confirm" / "summaries"
CORE = ("hapt", "motionsense", "wisdm_watch")
EXTRA = ("pamap2", "mhealth")
SEEDS = (0, 1, 2, 3, 4)
PROC = {"A1-random": ("A1", "random"), "A1-held": ("A1", "heldout"), "A2-random": ("A2", "random"),
        "A2-held": ("A2", "heldout")}
REF = "A2-held"
METRICS = {"top-1": ("n_top1_correct", "n_windows"), "top-5": ("n_top5_hit", "n_windows"),
           "recording": ("n_groups_correct", "n_groups")}
B_FIX, SEED_FIX, TIE = 2000, 20261205, 1e-9


def normalise(d: pd.DataFrame) -> pd.DataFrame:
    """CNN tables carry 'regime'; Phase 1 RF summaries carry 'split' (random, random-purged, heldout-*)."""
    if "regime" not in d.columns:
        d = d[d.split != "random-purged"].copy()
        d["regime"] = np.where(d.split.str.startswith("heldout"), "heldout", "random")
    return d


def cube(d: pd.DataFrame, conds: list[str], num: str, den: str):
    """-> ids, C, N [cond, procedure, seed, participant], present [cond, procedure, seed] (all participants' rows)."""
    d = normalise(d)
    ids = np.array(sorted(d.loc[d[den] > 0, "subject"].unique()))
    C = np.zeros((len(conds), len(PROC), len(SEEDS), len(ids)))
    N = np.zeros_like(C)
    present = np.zeros(C.shape[:3], bool)
    pos = {u: i for i, u in enumerate(ids)}
    for j, (who, reg) in enumerate(PROC.values()):
        x = d[(d.who == who) & (d.regime == reg)]
        for i, c in enumerate(conds):
            for k, s in enumerate(SEEDS):
                y = x[(x.condition == c) & (x.seed == s)]
                if len(y):
                    present[i, j, k] = True
                    p = [pos[u] for u in y.subject if u in pos]
                    keep = y.subject.isin(pos)
                    C[i, j, k, p] = y.loc[keep, num].to_numpy()
                    N[i, j, k, p] = y.loc[keep, den].to_numpy()
    return ids, C, N, present


def acc(C, N, W):
    """W (B, P) -> (B, cond, procedure) seed-mean accuracy in points."""
    num = np.einsum("bp,cgsp->bcgs", W, C)
    den = np.einsum("bp,cgsp->bcgs", W, N)
    with np.errstate(invalid="ignore", divide="ignore"):
        return 100 * (num / den).mean(-1)


def weights(n, B=B_FIX, seed=SEED_FIX):
    rng = np.random.default_rng(seed)
    return np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=B)])


def ci(x):
    return {"est": float(x[0]), "lo": float(np.percentile(x[1:], 2.5)), "hi": float(np.percentile(x[1:], 97.5)),
            "p_gt0": float((x[1:] > 0).mean()), "p_gt2": float((x[1:] > 2).mean())}


def choose(vals: np.ndarray, ref: np.ndarray, cands: list[str]) -> str:
    """argmin of vals; ties within 1e-9 -> the tied candidate with the highest reference risk (Phase 1 rule)."""
    m = np.nanmin(vals)
    tied = [i for i, v in enumerate(vals) if v <= m + TIE]
    return cands[max(tied, key=lambda i: ref[i])]


def fixed_selection(d, cands, label):
    rows = []
    if not cands:
        return [{"pipeline": label, "status": "no effective protection eligible"}]
    ids, C, N, present = cube(d, cands, *METRICS["top-1"])
    T = acc(C, N, weights(len(ids)))
    g = {p: j for j, p in enumerate(PROC)}
    if not present[:, g[REF], :].all():
        return [{"pipeline": label, "status": "missing A2-held cells: reference undefined"}]
    ref0 = T[0, :, g[REF]]
    best = choose(ref0, ref0, cands)
    bi = cands.index(best)
    for proc in ("A1-random", "A1-held", "A2-random"):
        if not present[:, g[proc], :].all():
            rows.append({"pipeline": label, "procedure": proc, "status": "missing cells"})
            continue
        ch = choose(T[0, :, g[proc]], ref0, cands)
        i = cands.index(ch)
        cost = T[:, i, g[REF]] - T[:, bi, g[REF]]
        mis = T[:, i, g[REF]] - T[:, i, g[proc]]
        rows.append({"pipeline": label, "procedure": proc, "status": "ok", "n": len(ids), "choice": ch,
                     "ref_best": best, "ref_risk_of_choice": float(T[0, i, g[REF]]),
                     "cost": ci(cost), "misstatement": ci(mis)})
    return rows


def crossfit_procedures(d, cands):
    out = {}
    if not cands:
        return out
    ids, C, N, present = cube(d, cands, *METRICS["top-1"])
    g = {p: j for j, p in enumerate(PROC)}
    for proc in ("A2-random", "A1-held"):
        if not (present[:, g[proc], :].all() and present[:, g[REF], :].all()):
            out[proc] = {"status": "missing cells"}
            continue
        K = C[:, [g[proc], g[REF]]]
        Nn = N[:, [g[proc], g[REF]]]
        el = np.arange(len(cands))
        pt = H.point(K, Nn, el, ids)
        bt = H.bootstrap(K, Nn, el, ids)
        out[proc] = {"status": "ok", "X": float(pt["X"]), "M": float(pt["M"]),
                     "X_upper_0.9875": float(np.quantile(bt["Xb"], 1 - H.A_X)),
                     "M_interval_0.975": [float(v) for v in np.quantile(bt["Mb"], [H.A_M / 2, 1 - H.A_M / 2])],
                     "share_absM_gt5": float(pt["share_absM_gt5"]), "ties": int(pt["ties"])}
    return out


def metric_sensitivity(d, cands):
    if not cands:
        return {}
    g = {p: j for j, p in enumerate(PROC)}
    ids, C1, N1, pres = cube(d, cands, *METRICS["top-1"])
    if not (pres[:, g[REF], :].all() and pres[:, g["A1-random"], :].all()):
        return {"status": "missing cells"}
    W = weights(len(ids))
    T1 = acc(C1, N1, W)
    ref_choice = choose(T1[0, :, g[REF]], T1[0, :, g[REF]], cands)
    naive = choose(T1[0, :, g["A1-random"]], T1[0, :, g[REF]], cands)
    out = {"ref_choice_top1": ref_choice, "naive_choice_top1": naive}
    for m in ("top-5", "recording"):
        _, Cm, Nm, _ = cube(d, cands, *METRICS[m])
        Tm = acc(Cm, Nm, W)
        r = Tm[:, :, g[REF]]
        i = cands.index(ref_choice)
        excess = r[:, i] - r.min(1)
        agree = (excess[1:] <= TIE).mean()
        mis = Tm[:, cands.index(naive), g[REF]] - Tm[:, cands.index(naive), g["A1-random"]]
        out[m] = {"excess_of_top1_ref_choice": ci(excess), "agreement_share": float(agree),
                  "naive_misstatement": ci(mis)}
    return out


def raw_strength(cnn, rf):
    """-> per regime: CNN and RF raw top-1 per seed and the number of seeds with CNN > RF (None if RF absent)."""
    out = {}
    for reg in ("random", "heldout"):
        c = normalise(cnn)
        c = c[(c.who == "A1") & (c.condition == "P0_raw") & (c.regime == reg)]
        cs = (c.groupby("seed").n_top1_correct.sum() / c.groupby("seed").n_windows.sum() * 100).reindex(SEEDS)
        row = {"cnn": [None if np.isnan(v) else round(float(v), 3) for v in cs]}
        if rf is not None:
            r = normalise(rf)
            r = r[(r.who == "A1") & (r.condition == "P0_raw") & (r.regime == reg)]
            rs = (r.groupby("seed").n_top1_correct.sum() / r.groupby("seed").n_windows.sum() * 100).reindex(SEEDS)
            row["rf"] = [None if np.isnan(v) else round(float(v), 3) for v in rs]
            ok = ~(cs.isna() | rs.isna())
            row["seeds_cnn_higher"] = int((cs[ok] > rs[ok]).sum())
            row["seeds_compared"] = int(ok.sum())
            row["may_say_cnn_higher"] = bool(row["seeds_cnn_higher"] >= 4)
        out[reg] = row
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    merged = Path(argv[0])
    rf_extra = Path(argv[argv.index("--rf-extra") + 1]) if "--rf-extra" in argv else None
    out = Path(argv[argv.index("--out") + 1]) if "--out" in argv else REL / "results" / "phase2_descriptive.txt"
    extra_elig = {}
    if rf_extra is not None and (rf_extra / "eligible.json").exists():
        extra_elig = json.loads((rf_extra / "eligible.json").read_text())
    rec = {}
    for ds in CORE + EXTRA:
        f = merged / f"cnn_{ds}_participants.csv"
        if not f.exists():
            rec[ds] = {"status": "no merged CNN table"}
            continue
        cnn = pd.read_csv(f)
        rf_path = (RF_CORE if ds in CORE else rf_extra or Path("/nonexistent")) / f"{ds}_reid.csv"
        rf = pd.read_csv(rf_path) if rf_path.exists() else None
        r = {"raw_strength": raw_strength(cnn, rf)}
        sets = ({"3": ELIG3[ds], "5": ELIG5[ds]} if ds in CORE else
                {k: [c for c in ORDER if c in v] for k, v in extra_elig.get(ds, {}).items()})
        for m, cands in sets.items():
            r[f"margin_{m}"] = {"candidates": cands,
                                "fixed_selection": fixed_selection(cnn, cands, "CNN")
                                + (fixed_selection(rf, cands, "RF") if rf is not None and ds in EXTRA else []),
                                "crossfit": crossfit_procedures(cnn, cands) if ds in CORE else {},
                                "metric_sensitivity": metric_sensitivity(cnn, cands) if ds in CORE else {}}
        if ds in EXTRA and not sets:
            r["note"] = "eligible set not yet fixed (RF utility grid pending): fixed-selection quantities not computed"
        rec[ds] = r
    out.with_suffix(".json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    lines = ["Phase 2 descriptive analyses (PHASE2_PROTOCOL.md s7-s8; NO verdict). Fixed-selection intervals are "
             f"conditional on the selections (paired participant bootstrap B={B_FIX}, seed {SEED_FIX}). Cross-fitted "
             "values use the frozen s6 statistic without a decision. PAMAP2/MHEALTH: descriptive breadth only.", ""]
    for ds, r in rec.items():
        lines.append(f"== {ds}")
        if "raw_strength" not in r:
            lines.append(f"  {r['status']}")
            continue
        for reg, v in r["raw_strength"].items():
            extra = (f"; RF {v['rf']}; CNN higher in {v['seeds_cnn_higher']}/{v['seeds_compared']} seeds; "
                     f"may say higher: {v['may_say_cnn_higher']}") if "rf" in v else "; RF raw not available"
            lines.append(f"  raw top-1 {reg}: CNN {v['cnn']}{extra}")
        if "note" in r:
            lines.append(f"  {r['note']}")
        for k, v in r.items():
            if not k.startswith("margin_"):
                continue
            lines.append(f"  {k.replace('_', ' ')} ({len(v['candidates'])} candidates)")
            for q in v["fixed_selection"]:
                if q.get("status") != "ok":
                    lines.append(f"    {q.get('pipeline')} {q.get('procedure', '')}: {q.get('status')}")
                    continue
                c, mm = q["cost"], q["misstatement"]
                lines.append(f"    {q['pipeline']} {q['procedure']}: choice {q['choice']} (ref best {q['ref_best']}); "
                             f"cost {c['est']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}] P(>2) {c['p_gt2']:.2f}; "
                             f"misstatement {mm['est']:+.2f} [{mm['lo']:+.2f}, {mm['hi']:+.2f}]")
            for proc, x in v["crossfit"].items():
                if x["status"] != "ok":
                    lines.append(f"    cross-fitted {proc}: {x['status']}")
                    continue
                lo, hi = x["M_interval_0.975"]
                lines.append(f"    cross-fitted {proc}: mean X {x['X']:+.3f} (upper {x['X_upper_0.9875']:.3f}); mean M "
                             f"{x['M']:+.3f} [{lo:+.3f}, {hi:+.3f}]; share |M|>5 {x['share_absM_gt5']:.3f}; no decision")
            ms = v["metric_sensitivity"]
            for m in ("top-5", "recording"):
                if m in ms:
                    e, nm = ms[m]["excess_of_top1_ref_choice"], ms[m]["naive_misstatement"]
                    lines.append(f"    {m}: excess of top-1 ref choice {e['est']:.2f} [{e['lo']:.2f}, {e['hi']:.2f}], "
                                 f"agreement {ms[m]['agreement_share']:.2f}; naive misstatement {nm['est']:+.2f} "
                                 f"[{nm['lo']:+.2f}, {nm['hi']:+.2f}] (exploratory)")
        lines.append("")
    txt = "\n".join(lines)
    out.write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return rec


if __name__ == "__main__":
    main()
