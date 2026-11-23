#!/usr/bin/env python3
"""Pack the project into src.zip for the submission (GroupXX_Midterm.zip -> src/).

The zip has one top-level folder, src/, holding everything needed to build with `make`:
Makefile, include/, src/, third_party/, tests/, plus tools/compare.py for the evaluation notebook.
Build outputs are left out.

usage: python tools/make_src_zip.py [--out src.zip]
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INCLUDE = ["Makefile", "README.md", "include", "src", "third_party", "tests", "tools/compare.py"]
SOURCE_EXT = {".c", ".cpp", ".cu", ".h", ".hpp", ".cuh"}


def files_to_pack():
    for name in INCLUDE:
        path = ROOT / name
        if path.is_file():
            yield path
        elif path.is_dir():
            yield from sorted(p for p in path.rglob("*") if p.is_file() and p.suffix in SOURCE_EXT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "src.zip")
    args = ap.parse_args()

    files = list(files_to_pack())
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, Path("src") / f.relative_to(ROOT))
    print(f"wrote {args.out} ({len(files)} files)")


if __name__ == "__main__":
    main()
