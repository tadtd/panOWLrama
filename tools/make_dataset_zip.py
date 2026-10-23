#!/usr/bin/env python3
"""Pack the prepared dataset into dataset.zip for the Colab notebook.

The zip has one top-level folder, dataset/, with processed/{small,medium,large}/<pair>_{A,B}.png
and processed/manifest.csv. Add --with-raw to also include the original photos (dataset/raw/),
e.g. for the copy shared through the dataset link.

usage: python tools/make_dataset_zip.py [--out dataset.zip] [--with-raw]
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"
SIZES = ["small", "medium", "large"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "dataset.zip")
    ap.add_argument("--with-raw", action="store_true", help="also include dataset/raw/")
    args = ap.parse_args()

    processed = DATASET / "processed"
    missing = [s for s in SIZES if not list((processed / s).glob("*_A.png"))]
    if missing:
        sys.exit(f"no *_A.png in {', '.join(str(processed / s) for s in missing)}; run dataset/make_dataset.py first")

    files = [f for s in SIZES for f in sorted((processed / s).glob("*.png"))]
    if (processed / "manifest.csv").exists():
        files.append(processed / "manifest.csv")
    if args.with_raw:
        files += sorted(p for p in (DATASET / "raw").rglob("*") if p.is_file())

    # PNG and JPEG are already compressed, so store them as they are (much faster).
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_STORED) as z:
        for f in files:
            z.write(f, f.relative_to(ROOT))
    size_mb = args.out.stat().st_size / 1e6
    print(f"wrote {args.out} ({len(files)} files, {size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
