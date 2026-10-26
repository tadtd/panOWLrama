#!/usr/bin/env python3
"""Pack the midterm submission GroupXX_Midterm.zip, as required by the midterm spec:

GroupXX_Midterm.zip
├── GroupXX_Midterm.ipynb   report (Colab notebook, all outputs saved)
├── README.md               how to run the notebook on Colab, dataset link (docs/SUBMISSION_README.md)
└── src/                    Makefile, README.md, include/, src/, third_party/, tests/

The src/ folder has the same content as src.zip (tools/make_src_zip.py). Before packing, the
notebook is checked: every code cell has saved outputs, no cell ended in an error, the dataset
link is present and no TODO is left. A failed check stops the script (use --force to pack anyway).
Source files without an author comment at the top are reported as a warning.

usage: python tools/make_submission.py --group 05 [--notebook PATH] [--out PATH] [--force]
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_src_zip import ROOT, files_to_pack  # noqa: E402

NOTEBOOK = ROOT / "notebooks" / "PanOWLrama_Midterm.ipynb"
README = ROOT / "docs" / "SUBMISSION_README_v0.md"  # "GroupXX" is replaced by the group name
DATASET_LINK = "drive.google.com"


def check_notebook(nb: dict) -> list[str]:
    problems = []
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    for i, c in enumerate(code, 1):
        first = "".join(c["source"]).strip().splitlines()[:1]
        where = f"code cell {i} ({first[0][:50] if first else 'empty'})"
        if not c.get("outputs"):
            problems.append(f"{where}: no saved output")
        if any(o.get("output_type") == "error" for o in c.get("outputs", [])):
            problems.append(f"{where}: output is an error")
    text = "\n".join("".join(c["source"]) for c in nb["cells"])
    if DATASET_LINK not in text:
        problems.append("no dataset link (Google Drive) in the notebook")
    if "TODO" in text:
        problems.append(f"{text.count('TODO')} TODO left in the notebook")
    return problems


def files_without_author(files: list[Path]) -> list[Path]:
    team_files = [f for f in files if f.suffix != "" and "third_party" not in f.parts]
    missing = []
    for f in team_files:
        if f.name in ("Makefile", "README.md"):
            continue
        text = f.read_text(encoding="utf-8", errors="replace")
        head = text[: text.find("*/")] if text.lstrip().startswith("/*") else ""  # leading comment block
        if "author" not in head.lower():
            missing.append(f)
    return missing


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, help="group number, e.g. 05")
    ap.add_argument("--notebook", type=Path, default=NOTEBOOK)
    ap.add_argument("--out", type=Path, help="default: GroupXX_Midterm.zip in the project root")
    ap.add_argument("--force", action="store_true", help="pack even if the notebook checks fail")
    args = ap.parse_args()

    name = f"Group{int(args.group):02d}_Midterm" if args.group.isdigit() else f"Group{args.group}_Midterm"
    out = args.out or ROOT / f"{name}.zip"

    nb = json.loads(args.notebook.read_text(encoding="utf-8"))
    problems = check_notebook(nb)
    readme = README.read_text(encoding="utf-8").replace("GroupXX", name.removesuffix("_Midterm"))
    if DATASET_LINK not in readme:
        problems.append(f"no dataset link (Google Drive) in {README.relative_to(ROOT).as_posix()}")
    for p in problems:
        print(f"notebook: {p}")
    if problems and not args.force:
        sys.exit("notebook checks failed; fix them (or rerun with --force)")

    files = list(files_to_pack())
    missing = files_without_author(files)
    if missing:
        print(f"warning: {len(missing)} source files have no author comment at the top (required by the spec):")
        for f in missing:
            print(f"  {f.relative_to(ROOT).as_posix()}")

    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(args.notebook, f"{name}.ipynb")
        z.writestr("README.md", readme)
        for f in files:
            z.write(f, Path("src") / f.relative_to(ROOT))
    size_mb = out.stat().st_size / 1e6
    print(f"wrote {out} ({name}.ipynb + README.md + {len(files)} files in src/, {size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
