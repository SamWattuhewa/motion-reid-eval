"""Seed one production shard with an already completed fit (Step C, PHASE2_EXECUTION_NOTES.md item 2).

Decision fixed before any production outcome: the WISDM A2 quantise-16 random seed-0 fit from SCIAMA timing job
3613132 is RETAINED as the production fit for that key, and is not retrained. Never replaced or chosen on accuracy.

The import is refused unless every check passes:
- the timing shard scope is exactly (dataset, [seed], [regime], [condition], [A2]);
- its fits table has exactly one row, for that key, with status ok;
- its participant rows are only for that key and their window total equals the fit's n_test;
- the timing job's data SHA-256 equals the expected value and every staged-source check reads OK;
- the training code that ran is the code in this checkout: each staged file (the source the timing job executed)
  still has its manifest SHA-256, and its content equals this checkout's file once line endings are normalised
  (CRLF -> LF). Line endings are the only difference allowed: the timing job was staged from a Windows working copy
  (CRLF) and git checks out LF; Python reads both identically;
- the timing job's pip freeze equals the current environment's (skippable only in synthetic tests);
- the target shard has no fits or participant table yet.
Then the fit row and its participant rows are copied unchanged (no outcome column is read or printed) and a
provenance record is written. The runner then treats the key as done on its first start in that shard.
Usage: python code/import_cnn_fit.py <timing_dir> <target_shard_dir> <manifest.json> <job_id> <data_sha256> <staged_dir>
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

REL = Path(__file__).resolve().parents[1]
CODE = ("code/run_cnn.py", "code/pipeline.py", "code/protections.py", "code/loaders.py", "code/run_grid.py")
KEY = dict(dataset="wisdm_watch", seed=0, regime="random", condition="P3_quantise_16", who="A2")


def sha(p: Path | bytes) -> str:
    return hashlib.sha256(p if isinstance(p, bytes) else p.read_bytes()).hexdigest()


def lf(b: bytes) -> bytes:
    return b.replace(b"\r\n", b"\n")


def import_fit(timing: Path, target: Path, manifest: Path | None, job: str, data_sha: str, key=KEY,
               check_env=True, rel=REL, staged: Path | None = None):
    ds = key["dataset"]
    fits_t, parts_t = timing / f"cnn_{ds}_fits.csv", timing / f"cnn_{ds}_participants.csv"
    scope = json.loads((timing / "shard_scope.json").read_text())
    want = {"dataset": ds, "seeds": [key["seed"]], "regimes": [key["regime"]], "conditions": [key["condition"]],
            "attackers": [key["who"]]}
    if scope != want:
        raise ValueError(f"timing shard scope {scope} != {want}")
    f = pd.read_csv(fits_t)
    if len(f) != 1:
        raise ValueError(f"timing fits table has {len(f)} rows, expected 1")
    r = f.iloc[0]
    if (r.who, r.condition, r.regime, int(r.seed), r.status) != (key["who"], key["condition"], key["regime"],
                                                                 key["seed"], "ok"):
        raise ValueError("timing fit row is not the expected ok fit")
    p = pd.read_csv(parts_t)
    same = ((p.who == key["who"]) & (p.condition == key["condition"]) & (p.regime == key["regime"])
            & (p.seed == key["seed"]) & (p.dataset == ds))
    if not same.all() or not len(p) or int(p.n_windows.sum()) != int(r.n_test):
        raise ValueError("timing participant rows do not match the fit")
    if job:
        got = (timing / f"data-sha-{job}.txt").read_text().split()[0]
        if got != data_sha:
            raise ValueError(f"timing data SHA-256 {got} != {data_sha}")
        checks = (timing / f"source-checks-{job}.txt").read_text().splitlines()
        if not checks or not all(c.rstrip().endswith(": OK") for c in checks if c.strip()):
            raise ValueError("a staged-source check did not read OK")
    code_hashes = {}
    if manifest is not None:
        if staged is None:
            raise ValueError("the staged source directory is required with a manifest")
        files = json.loads(manifest.read_text())["files"]
        for c in CODE:
            ran = (staged / c).read_bytes()
            if files.get(c) != sha(ran):
                raise ValueError(f"{c}: staged source no longer matches the manifest")
            mine = (rel / c).read_bytes()
            if lf(ran) != lf(mine):
                raise ValueError(f"{c}: checkout differs from the source the timing job ran")
            code_hashes[c] = {"staged_manifest": sha(ran), "checkout": sha(mine), "lf_normalised": sha(lf(mine)),
                              "identical_bytes": ran == mine}
    if check_env:
        now = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
        then = (timing / f"pip-freeze-{job}.txt").read_text()
        if sorted(now.split()) != sorted(then.split()):
            raise ValueError("current environment differs from the timing job's pip freeze")
    target.mkdir(parents=True, exist_ok=True)
    fits_n, parts_n = target / f"cnn_{ds}_fits.csv", target / f"cnn_{ds}_participants.csv"
    if fits_n.exists() or parts_n.exists():
        raise ValueError(f"target shard {target} already has outputs; refusing to import")
    f.to_csv(fits_n, index=False)
    p.to_csv(parts_n, index=False)
    prov = {"imported_from_job": job, "timing_dir": str(timing), "key": key, "fits_sha256": sha(fits_n),
            "participants_sha256": sha(parts_n), "code_sha256": code_hashes,
            "code_identity_rule": "staged bytes = manifest SHA-256; staged and checkout equal after CRLF->LF", "data_sha256": data_sha,
            "environment_checked": check_env,
            "decision": "retained as the production fit for this key; decided before any production outcome; "
                        "not retrained, never replaced or chosen on accuracy (PHASE2_EXECUTION_NOTES.md item 2)"}
    (target / "imported_fit_provenance.json").write_text(json.dumps(prov, indent=1), encoding="utf-8")
    return prov


if __name__ == "__main__":
    a = sys.argv[1:]
    out = import_fit(Path(a[0]), Path(a[1]), Path(a[2]), a[3], a[4], staged=Path(a[5]))
    print(f"imported {out['key']} from job {out['imported_from_job']} into {a[1]}")
