#!/usr/bin/env python3
"""Pack the final submission GroupXX_Final.zip, as required by the final project spec (section 5.1):

GroupXX_Final.zip
├── GroupXX_Final.ipynb     report (Colab notebook, all outputs saved)
├── GroupXX_Final.pdf       the same notebook exported to PDF
├── GroupXX_Slides.pdf      presentation slides
├── README.md               how to read and run the report, video and dataset links
│                           (docs/SUBMISSION_README_final.md, "GroupXX" replaced by the group name)
├── src.zip                 the code as the notebook expects it (upload to /content on Colab)
└── src/                    the same files unpacked: Makefile, README.md, include/, src/,
                            third_party/, tests/, tools/compare.py

Before packing, every item is checked. A failed check stops the script (use --force to pack anyway):
  - the notebook was run once from top to bottom (execution counts 1..N in order), every code cell
    was run, and no cell ended in an error;
  - the YouTube video link is in the notebook, the project README.md and the submission README;
  - the submission README has the dataset link (Google Drive);
  - no placeholder is left ("TODO", "to be added", the AI-declaration reminder);
  - the notebook PDF and the slides PDF exist.
Warnings (never fatal): a PDF older than the notebook, source files without an author comment,
uncommitted changes in the packed source files.

usage: python tools/make_final_submission.py --group 12 [--notebook PATH] [--pdf PATH]
                                             [--slides PATH] [--out PATH] [--force]
"""

from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_src_zip import INCLUDE, ROOT, files_to_pack  # noqa: E402
from make_submission import files_without_author  # noqa: E402

NOTEBOOK = ROOT / "notebooks" / "PanOWLrama_Final.ipynb"
PDF = ROOT / "notebooks" / "PanOWLrama_Final.pdf"
SLIDES = ROOT / "slides" / "main.pdf"
PROJECT_README = ROOT / "README.md"
SUBMISSION_README = ROOT / "docs" / "SUBMISSION_README_final.md"  # "GroupXX" is replaced by the group name

VIDEO_LINK = re.compile(r"https://(youtu\.be/|(www\.)?youtube\.com/watch\?v=)[\w-]+")
DATASET_LINK = "drive.google.com"
PLACEHOLDERS = ["TODO", "to be added", "The team must check this declaration"]


def check_notebook(nb: dict) -> list[str]:
    """Problems in the notebook: not run in one pass, unrun cells, errors, placeholders, no video link."""
    problems = []
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    counts = []
    for i, c in enumerate(code, 1):
        first = "".join(c["source"]).strip().splitlines()[:1]
        where = f"code cell {i} ({first[0][:50] if first else 'empty'})"
        if c.get("execution_count") is None:
            problems.append(f"{where}: never run")
        else:
            counts.append(c["execution_count"])
        if any(o.get("output_type") == "error" for o in c.get("outputs", [])):
            problems.append(f"{where}: output is an error")
    if counts and counts != list(range(1, len(code) + 1)):
        gaps = sorted(set(range(1, max(counts) + 1)) - set(counts))
        problems.append(
            "not run in one pass (Runtime → Run all on a fresh session gives execution counts "
            f"1..{len(code)}); counts go up to {max(counts)}"
            + (f", missing {gaps[:10]}{' ...' if len(gaps) > 10 else ''}" if gaps else ", out of order")
        )
    text = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    if not VIDEO_LINK.search(text):
        problems.append("no YouTube video link in the notebook")
    for p in PLACEHOLDERS:
        if p in text:
            problems.append(f'placeholder left in the notebook: "{p}"')
    return problems


def check_text(name: str, text: str, need_dataset: bool) -> list[str]:
    """Problems in a README: no video link, no dataset link (if needed), placeholders."""
    problems = []
    if not VIDEO_LINK.search(text):
        problems.append(f"{name}: no YouTube video link")
    if need_dataset and DATASET_LINK not in text:
        problems.append(f"{name}: no dataset link (Google Drive)")
    for p in PLACEHOLDERS:
        if p in text:
            problems.append(f'{name}: placeholder left: "{p}"')
    return problems


def uncommitted(paths: list[str]) -> list[str]:
    """Packed paths with uncommitted changes, from git status (empty if git is not available)."""
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--", *paths], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return []
    return [line[3:] for line in out.splitlines() if line.strip()]


def src_zip_bytes(files: list[Path]) -> bytes:
    """src.zip in memory, with the same layout as tools/make_src_zip.py (one top-level src/ folder)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, Path("src") / f.relative_to(ROOT))
    return buf.getvalue()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--group", required=True, help="group number, e.g. 12")
    ap.add_argument("--notebook", type=Path, default=NOTEBOOK)
    ap.add_argument("--pdf", type=Path, default=PDF, help="the notebook exported to PDF")
    ap.add_argument("--slides", type=Path, default=SLIDES)
    ap.add_argument("--out", type=Path, help="default: GroupXX_Final.zip in the project root")
    ap.add_argument("--force", action="store_true", help="pack even if the checks fail")
    args = ap.parse_args()

    group = f"Group{int(args.group):02d}" if args.group.isdigit() else f"Group{args.group}"
    name = f"{group}_Final"
    out = args.out or ROOT / f"{name}.zip"

    problems = []
    nb = json.loads(args.notebook.read_text(encoding="utf-8"))
    problems += check_notebook(nb)
    readme = SUBMISSION_README.read_text(encoding="utf-8").replace("GroupXX", group)
    problems += check_text("submission README", readme, need_dataset=True)
    problems += check_text("project README.md", PROJECT_README.read_text(encoding="utf-8"), need_dataset=False)
    for label, path in [("notebook PDF", args.pdf), ("slides", args.slides)]:
        if not path.is_file():
            problems.append(f"{label} not found: {path}")
    for p in problems:
        print(f"error: {p}")
    if problems and not args.force:
        sys.exit(f"{len(problems)} check(s) failed; fix them (or rerun with --force)")

    if args.pdf.is_file() and args.pdf.stat().st_mtime < args.notebook.stat().st_mtime:
        print("warning: the notebook PDF is older than the notebook; export it again after the last run")
    files = list(files_to_pack())
    missing = files_without_author(files)
    if missing:
        print(f"warning: {len(missing)} source files have no author comment at the top:")
        for f in missing:
            print(f"  {f.relative_to(ROOT).as_posix()}")
    dirty = uncommitted(INCLUDE)
    if dirty:
        print(f"warning: {len(dirty)} packed files have uncommitted changes:")
        for f in dirty:
            print(f"  {f}")

    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(args.notebook, f"{name}.ipynb")
        if args.pdf.is_file():
            z.write(args.pdf, f"{name}.pdf")
        if args.slides.is_file():
            z.write(args.slides, f"{group}_Slides.pdf")
        z.writestr("README.md", readme)
        z.writestr("src.zip", src_zip_bytes(files))
        for f in files:
            z.write(f, Path("src") / f.relative_to(ROOT))
    size_mb = out.stat().st_size / 1e6
    print(f"wrote {out} ({len(files)} source files, {size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
