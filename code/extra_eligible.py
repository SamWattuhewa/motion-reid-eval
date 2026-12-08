"""PAMAP2 / MHEALTH eligible sets (PHASE2_PROTOCOL.md section 3; descriptive use only). Light; no training.

Rule (the same as the frozen core sets): a candidate is eligible at a margin (3 or 5 F1 points) if its RF activity
macro-F1 is within the margin of the same seed's raw macro-F1 in every one of seeds 0-4. Candidates are the 11 settings
with a genuine A1 evaluation, minus any setting whose released arrays are identical to raw on that dataset (the no-op
check recorded by the CNN runner in cnn_<dataset>_checks.json). Missing utility cells make the set undefined (reported,
never imputed). Writes eligible.json ({dataset: {"3": [...], "5": [...]}}) and eligible.txt.
Usage: py -I code/extra_eligible.py <out_dir> <grid_csv> [<grid_csv> ...] [--checks <cnn_checks.json> ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h1_phase1_exploratory import ORDER  # noqa: E402

EXTRA = ("pamap2", "mhealth")
SEEDS = (0, 1, 2, 3, 4)


def eligible(grid: pd.DataFrame, ds: str, noop: set, margin: float):
    """-> (eligible list in ORDER, notes dict). None if a needed utility cell is missing."""
    g = grid[(grid.dataset == ds) & (grid.who == "activity")].drop_duplicates(["condition", "seed"], keep="last")
    f1 = g.set_index(["condition", "seed"]).macro_f1
    notes, keep = {}, []
    missing = [f"{c} s{s}" for c in ["P0_raw"] + ORDER for s in SEEDS if (c, s) not in f1.index or pd.isna(f1[(c, s)])]
    if missing:
        return None, {"missing utility cells": missing}
    for c in ORDER:
        if c in noop:
            notes[c] = "no-op on this dataset (released arrays identical to raw)"
            continue
        fails = [s for s in SEEDS if f1[(c, s)] < f1[("P0_raw", s)] - margin / 100]
        (notes.__setitem__(c, f"F1 below margin in seeds {fails}") if fails else keep.append(c))
    return keep, notes


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[0])
    rest = argv[1:]
    checks = rest[rest.index("--checks") + 1:] if "--checks" in rest else []
    grids = rest[:rest.index("--checks")] if "--checks" in rest else rest
    grid = pd.concat(pd.read_csv(f) for f in grids)
    noop = {}
    for f in checks:
        c = json.loads(Path(f).read_text())
        noop.setdefault(c["dataset"], set()).update(k for k, v in c.get("noop", {}).items() if v)
    res, lines = {}, ["PAMAP2/MHEALTH eligible sets (protocol s3 rule; RF activity macro-F1 within the margin of raw in "
                      "all five seeds; no-ops removed). Descriptive use only.", ""]
    for ds in EXTRA:
        if ds not in set(grid.dataset):
            lines.append(f"{ds}: no grid rows")
            continue
        if ds not in noop:
            lines.append(f"{ds}: no CNN no-op record supplied; sets NOT fixed")
            continue
        res[ds] = {}
        for m in (3, 5):
            e, notes = eligible(grid, ds, noop[ds], m)
            if e is None:
                lines.append(f"{ds} {m}-point: UNDEFINED, {notes}")
                continue
            res[ds][str(m)] = e
            lines.append(f"{ds} {m}-point ({len(e)}): {', '.join(e) if e else 'no effective protection eligible'}")
            lines += [f"    excluded {c}: {why}" for c, why in notes.items()]
    out.mkdir(parents=True, exist_ok=True)
    (out / "eligible.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (out / "eligible.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return res


if __name__ == "__main__":
    main()
