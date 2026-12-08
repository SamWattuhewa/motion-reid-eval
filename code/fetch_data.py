"""Download the public datasets (three core, plus PAMAP2 and MHEALTH for Phase 2), check them against the archives used in the study, and unpack them into
the layout code/loaders.py expects. Usage: python code/fetch_data.py [data/raw]

Checksums (SHA-256) are those of the archives downloaded for this study on 2026-12-03. If a provider repackages an
archive, its checksum changes; the script then warns and still unpacks, and the file-count check below shows
whether the contents match.
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

DATASETS = {
    "ucihapt": dict(
        url="https://archive.ics.uci.edu/static/public/341/"
            "smartphone+based+recognition+of+human+activities+and+postural+transitions.zip",
        file="hapt.zip", sha256="4ac4ae064227c07045a99551876b54d204837e995e298b6488559e209b3deb09",
        check=("RawData", "*.txt", 123)),
    "wisdm": dict(
        url="https://archive.ics.uci.edu/static/public/507/"
            "wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset.zip",
        file="wisdm.zip", sha256="6e0147f181d8f5275918db65eeb9dc842a0185d37cb6b2f30cbf74ee6e205469",
        inner="wisdm-dataset.zip", check=("wisdm-dataset/raw/watch", "*/*.txt", 102)),
    "motionsense": dict(
        url="https://github.com/mmalekzadeh/motion-sense/raw/master/data/A_DeviceMotion_data.zip",
        file="A_DeviceMotion_data.zip", sha256="bc632abddbb1e92db31daa7b740710bc8f756f90febe385e6f1dc32ff8d92285",
        check=("A_DeviceMotion_data", "*/*.csv", 360)),
    # Phase 2 additional datasets (descriptive); archives downloaded for this study 2026-12-03, CC BY 4.0
    "pamap2": dict(
        url="https://archive.ics.uci.edu/static/public/231/pamap2+physical+activity+monitoring.zip",
        file="pamap2.zip", sha256="76b3580bd5a804121f507717cb498c66a312ef5c774f4a78ac470e6558add352",
        inner="PAMAP2_Dataset.zip", check=("PAMAP2_Dataset", "*/*.dat", 14)),
    "mhealth": dict(
        url="https://archive.ics.uci.edu/static/public/319/mhealth+dataset.zip",
        file="mhealth.zip", sha256="16ad0ce709f3f00df18f348610d15bce0884b79e2143f57f446493673f02b8e0",
        check=("MHEALTHDATASET", "mHealth_subject*.log", 10)),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(root: Path):
    for name, d in DATASETS.items():
        out = root / name
        out.mkdir(parents=True, exist_ok=True)
        z = out / d["file"]
        if not z.exists():
            print(f"{name}: downloading {d['url']}")
            urllib.request.urlretrieve(d["url"], z)
        got = sha256(z)
        print(f"{name}: checksum {'OK' if got == d['sha256'] else 'DIFFERS from the study archive: ' + got}")
        with zipfile.ZipFile(z) as f:
            f.extractall(out)
        if "inner" in d:
            with zipfile.ZipFile(out / d["inner"]) as f:
                f.extractall(out)
        sub, pattern, expected = d["check"]
        n = len(list((out / sub).glob(pattern)))
        print(f"{name}: {n} files under {sub} (study: {expected}) {'OK' if n == expected else 'CHECK'}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw"))
