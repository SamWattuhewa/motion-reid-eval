"""Merge the Step C CNN shard outputs (sciama/job_cnn_array.slurm) into one fits and one participants table per
dataset, with a completeness check. Reads only identifiers, statuses and counts; computes no accuracy and prints no
test outcome. Light pandas; no model is trained.

Layout: <root>/<dataset>/seed<s>_<regime>/{shard_scope.json, cnn_<dataset>_fits.csv, cnn_<dataset>_participants.csv,
cnn_<dataset>_checks.json}.
Usage: py -I code/merge_cnn_shards.py <root> <out_dir> [dataset ...]
Status per dataset:
  COMPLETE                          every expected fit recorded once, all ok;
  COMPLETE WITH MISSING OUTCOMES    every expected fit recorded once, some terminal failures after the frozen retry
                                    budget (reported as missing, never replaced or retried; listed in
                                    cnn_<dataset>_missing.csv);
  INCOMPLETE                        a shard missing or not started, a fit not yet recorded (interrupted: resubmit the
                                    shard), a duplicated or unexpected fit, or participant rows without an ok fit.
Exit code 1 if any dataset is INCOMPLETE; merged tables are written only for the two complete states. Imported fits
(imported_fit_provenance.json, code/import_cnn_fit.py) are listed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

DATASETS = ("hapt", "motionsense", "wisdm_watch", "pamap2", "mhealth")
SEEDS = (0, 1, 2, 3, 4)
REGIMES = ("random", "heldout")


def merge_dataset(root: Path, ds: str, seeds=SEEDS, regimes=REGIMES):
    fits, parts, problems, noop_seen, imported = [], [], [], None, []
    for s in seeds:
        for g in regimes:
            d = root / ds / f"seed{s}_{g}"
            fp, pp, cp, sp = (d / f"cnn_{ds}_fits.csv", d / f"cnn_{ds}_participants.csv",
                              d / f"cnn_{ds}_checks.json", d / "shard_scope.json")
            if not (fp.exists() and cp.exists() and sp.exists()):
                problems.append(f"{ds} seed {s} {g}: shard missing or not started")
                continue
            if (d / "imported_fit_provenance.json").exists():
                imported.append(f"seed {s} {g}: " + str(json.loads((d / "imported_fit_provenance.json").read_text())["key"]))
            scope = json.loads(sp.read_text())
            if (scope["dataset"], scope["seeds"], scope["regimes"], scope["conditions"]) != (ds, [s], [g], None) \
                    or sorted(scope["attackers"]) != ["A1", "A2"]:
                problems.append(f"{ds} seed {s} {g}: unexpected shard scope {scope}")
            noop = json.loads(cp.read_text())["noop"]
            if noop_seen is not None and noop != noop_seen:
                problems.append(f"{ds} seed {s} {g}: no-op set differs between shards")
            noop_seen = noop
            want = {("A1", "P0_raw")} | {("A2", lab) for lab, is_noop in noop.items() if not is_noop}
            f = pd.read_csv(fp)
            have = list(zip(f.who, f.condition))
            for k in sorted(want - set(have)):
                problems.append(f"{ds} seed {s} {g}: fit {k} missing")
            for k in sorted({k for k in have if have.count(k) > 1}):
                problems.append(f"{ds} seed {s} {g}: fit {k} duplicated")
            for k in sorted(set(have) - want):
                problems.append(f"{ds} seed {s} {g}: unexpected fit {k}")
            fits.append(f)
            if pp.exists():
                p = pd.read_csv(pp)
                ok = set(zip(f.who[f.status == "ok"], f.condition[f.status == "ok"]))
                key = [("A1", "P0_raw") if w == "A1" else (w, c) for w, c in zip(p.who, p.condition)]
                orphan = sorted({k for k in key if k not in ok})
                if orphan:
                    problems.append(f"{ds} seed {s} {g}: participant rows without an ok fit {orphan}")
                parts.append(p)
    F = pd.concat(fits, ignore_index=True) if fits else pd.DataFrame()
    Pt = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    failed = F[F.status != "ok"][["who", "condition", "regime", "seed", "attempts"]] if len(F) else F
    return F, Pt, problems, failed, imported


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    root, out = Path(argv[0]), Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    report, bad = [], False
    for ds in (argv[2:] or DATASETS):
        F, Pt, problems, failed, imported = merge_dataset(root, ds)
        bad |= bool(problems)
        state = "INCOMPLETE" if problems else ("COMPLETE WITH MISSING OUTCOMES" if len(failed) else "COMPLETE")
        report.append(f"{ds}: {len(F)} fit rows ({(F.status == 'ok').sum() if len(F) else 0} ok, {len(failed)} terminal "
                      f"failures after the frozen retry budget), {len(Pt)} participant rows; {state}")
        report += [f"  imported fit: {x}" for x in imported]
        report += [f"  problem: {x}" for x in problems]
        report += [f"  failed (missing, not replaced): {r.who} {r.condition} {r.regime} seed {r.seed}, "
                   f"{r.attempts} attempts" for r in failed.itertuples()]
        if not problems:
            F.to_csv(out / f"cnn_{ds}_fits.csv", index=False)
            Pt.to_csv(out / f"cnn_{ds}_participants.csv", index=False)
            failed.to_csv(out / f"cnn_{ds}_missing.csv", index=False)
    txt = "\n".join(report)
    (out / "merge_report.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
