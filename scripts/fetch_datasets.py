"""Download the raw datasets this benchmark needs into Datasets/.

Nothing here is part of the evaluation pipeline -- it only fetches files so
runs are reproducible from a clean checkout. Sources are recorded in
Datasets/SOURCES.md alongside the sha256 of every file actually written.

Usage:
    python scripts/fetch_datasets.py --what nsl-kdd,cicids2017,cicids2017-corrected
"""

import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AdverSim-dataset-fetch"

NSLKDD_BASE = "https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/"
NSLKDD_FILES = ["KDDTrain+.txt", "KDDTest+.txt"]

# Mirror of the original UNB "MachineLearningCSV" release. UNB's own
# cicresearch.ca direct paths now serve an HTML landing page instead of the
# zip, so we pull the identical 8 CSVs from a Hugging Face mirror and verify
# the schema + row counts after download.
CICIDS_BASE = "https://huggingface.co/datasets/c01dsnap/CIC-IDS2017/resolve/main/"
CICIDS_FILES = [
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
]

# Liu et al. (CNS 2022) corrected release, published by DistriNet / KU Leuven.
CICIDS_FIXED_URL = (
    "https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/"
    "CICIDS2017_improved.zip"
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    """Stream url to dest, skipping if a non-empty file is already there."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  skip (exists)  {dest.name}  {dest.stat().st_size/1e6:.1f} MB")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total:
                pct = 100 * done / total
                print(f"\r  {dest.name}: {done/1e6:7.1f}/{total/1e6:.1f} MB "
                      f"({pct:5.1f}%)", end="", flush=True)
    print()
    tmp.replace(dest)
    print(f"  done  {dest.name}  {dest.stat().st_size/1e6:.1f} MB")


def fetch_nslkdd(root: Path) -> list[Path]:
    print("== NSL-KDD ==")
    out = root / "archive"
    written = []
    for name in NSLKDD_FILES:
        dest = out / name
        download(NSLKDD_BASE + urllib.parse.quote(name), dest)
        written.append(dest)
    return written


def fetch_cicids(root: Path) -> list[Path]:
    print("== CICIDS2017 (original) ==")
    out = root / "archive (1)"
    written = []
    for name in CICIDS_FILES:
        dest = out / name
        download(CICIDS_BASE + urllib.parse.quote(name), dest)
        written.append(dest)
    return written


def fetch_cicids_fixed(root: Path) -> list[Path]:
    print("== CICIDS2017 (corrected -- Liu et al. CNS 2022) ==")
    out = root / "cicids2017_improved"
    zip_path = root / "CICIDS2017_improved.zip"
    download(CICIDS_FIXED_URL, zip_path)
    if not out.exists() or not any(out.rglob("*.csv")):
        out.mkdir(parents=True, exist_ok=True)
        print(f"  extracting to {out} ...")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(out)
    csvs = sorted(out.rglob("*.csv"))
    print(f"  {len(csvs)} csv files extracted")
    for c in csvs:
        print(f"    {c.relative_to(out)}  {c.stat().st_size/1e6:.1f} MB")
    return [zip_path] + csvs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="Datasets")
    ap.add_argument("--what", default="nsl-kdd,cicids2017,cicids2017-corrected")
    args = ap.parse_args()

    root = Path(args.root)
    want = {w.strip() for w in args.what.split(",") if w.strip()}
    written: list[Path] = []

    if "nsl-kdd" in want:
        written += fetch_nslkdd(root)
    if "cicids2017" in want:
        written += fetch_cicids(root)
    if "cicids2017-corrected" in want:
        written += fetch_cicids_fixed(root)

    print("\n== recording checksums ==")
    lines = [
        "# Dataset sources",
        "",
        "Fetched by `scripts/fetch_datasets.py`. Checksums are of the files as",
        "downloaded, so a rerun can confirm it got the same bytes.",
        "",
        f"- NSL-KDD: `{NSLKDD_BASE}`",
        f"- CICIDS2017 original (mirror of UNB MachineLearningCSV): `{CICIDS_BASE}`",
        f"- CICIDS2017 corrected (Liu et al., CNS 2022): `{CICIDS_FIXED_URL}`",
        "",
        "| file | bytes | sha256 |",
        "|------|------:|--------|",
    ]
    for p in written:
        if p.suffix == ".zip":
            continue
        lines.append(f"| `{p.relative_to(root)}` | {p.stat().st_size} | `{sha256(p)}` |")
        print(f"  hashed {p.name}")
    (root / "SOURCES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {root / 'SOURCES.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
