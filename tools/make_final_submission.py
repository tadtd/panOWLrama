# /// script
# requires-python = ">=3.10"
# dependencies = ["nbconvert>=7", "nbformat>=5"]
# ///
"""Pack the final submission GroupXX_Final.zip, as required by the final project spec (section 5.1):

GroupXX_Final.zip
├── GroupXX_Final.ipynb     report (Colab notebook, all outputs saved)
├── GroupXX_Final.pdf       the same notebook exported to PDF (made by this script)
├── GroupXX_Slides.pdf      presentation slides
├── README.md               how to read and run the report, video and dataset links
│                           (docs/SUBMISSION_README_final.md, "GroupXX" replaced by the group name)
├── src.zip                 the code as the notebook expects it (upload to /content on Colab)
└── src/                    the same files unpacked: Makefile, README.md, include/, src/,
                            third_party/, tests/, tools/compare.py, notebooks/PanOWLrama_Demo.ipynb

Before packing, every item is checked. A failed check stops the script (use --force to pack anyway):
  - the notebook was run once from top to bottom (execution counts 1..N in order), every code cell
    was run, and no cell ended in an error;
  - the YouTube video link is in the notebook, the project README.md and the submission README;
  - the submission README has the dataset link (Google Drive);
  - no placeholder is left ("TODO", "to be added", the AI-declaration reminder);
  - the slides PDF exists.
Warnings (never fatal): source files without an author comment, uncommitted changes in the packed
source files.

The notebook PDF is exported from the notebook every time, with its saved outputs and without
re-running it: nbconvert turns it into HTML, then headless Chrome or Edge prints that to PDF (no
LaTeX or pandoc needed). The PDF is also written next to the notebook. The math is typeset by
MathJax, which needs an internet connection; without one the formulas stay as $...$ source text.
Pass --pdf to pack an existing PDF instead.

usage: uv run tools/make_final_submission.py --group 12 [--notebook PATH] [--pdf PATH]
                                             [--browser PATH] [--slides PATH] [--out PATH] [--force]
"""

from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_src_zip import INCLUDE, ROOT, files_to_pack  # noqa: E402
from make_submission import files_without_author  # noqa: E402

NOTEBOOK = ROOT / "notebooks" / "PanOWLrama_Final.ipynb"
SLIDES = ROOT / "slides" / "main.pdf"
PROJECT_README = ROOT / "README.md"
SUBMISSION_README = ROOT / "docs" / "SUBMISSION_README_final.md"  # "GroupXX" is replaced by the group name
EXTRA_SRC = [ROOT / "notebooks" / "PanOWLrama_Demo.ipynb"]  # packed into src/ and src.zip with the code

VIDEO_LINK = re.compile(r"https://(youtu\.be/|(www\.)?youtube\.com/watch\?v=)[\w-]+")
DATASET_LINK = "drive.google.com"
PLACEHOLDERS = ["TODO", "to be added", "The team must check this declaration"]

BROWSERS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "google-chrome",
    "chromium",
    "chromium-browser",
    "msedge",
]

# Print stylesheet added to the nbconvert HTML: scaled down and without scrollbars, so wide tables
# and the ASCII pipeline diagram fit the page; code output wraps; figures and cells are not split.
PRINT_CSS = """
<style>
@page { size: A4; margin: 12mm 10mm; }
@media print {
  html { zoom: 0.8; }
  body { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
  * { overflow: visible !important; }
  pre, code { white-space: pre-wrap !important; word-break: break-word; }
  .jp-RenderedMarkdown pre, .jp-RenderedMarkdown pre code { white-space: pre !important; font-size: 9px; }
  .jp-OutputArea-output pre { font-size: 9px; }
  .jp-RenderedHTMLCommon table { font-size: 10px; }
  .jp-RenderedHTMLCommon td, .jp-RenderedHTMLCommon th { padding: 2px 5px; }
  .jp-Cell, .jp-OutputArea-child, img, table { break-inside: avoid; }
  h1, h2, h3 { break-after: avoid; }
  img { max-width: 100% !important; height: auto !important; }
}
</style>
"""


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


def find_browser(given: str | None) -> str:
    """Path of a Chromium-based browser: the one given, else the first one found on this machine."""
    for candidate in ([given] if given else BROWSERS):
        found = shutil.which(candidate) or (candidate if Path(candidate).is_file() else None)
        if found:
            return found
    sys.exit("no Chrome or Edge found for the PDF export; pass its path with --browser, or an existing PDF with --pdf")


def export_pdf(notebook: Path, out: Path, browser: str) -> None:
    """Write the notebook, with its saved outputs, to out as PDF (HTML by nbconvert, printed by the browser)."""
    import nbformat  # imported here so that --pdf works without nbconvert installed
    from nbconvert import HTMLExporter

    html, _ = HTMLExporter(template_name="lab").from_notebook_node(nbformat.read(notebook, as_version=4))
    html = html.replace("</head>", PRINT_CSS + "</head>", 1)
    if out.exists():
        out.unlink()
    with tempfile.TemporaryDirectory() as tmp:  # also a fresh browser profile, so an open window is not reused
        page = Path(tmp) / "report.html"
        page.write_text(html, encoding="utf-8")
        cmd = [
            browser, "--headless=new", "--disable-gpu", "--no-first-run", f"--user-data-dir={Path(tmp) / 'profile'}",
            "--no-pdf-header-footer", "--virtual-time-budget=20000",  # time for MathJax to typeset
            f"--print-to-pdf={out}", page.as_uri(),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if not out.is_file() or out.stat().st_size == 0:
        sys.exit(f"the browser wrote no PDF (exit code {result.returncode}):\n{result.stderr[-2000:]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--group", required=True, help="group number, e.g. 12")
    ap.add_argument("--notebook", type=Path, default=NOTEBOOK)
    ap.add_argument("--pdf", type=Path, help="pack this notebook PDF instead of exporting one")
    ap.add_argument("--browser", help="Chrome or Edge used for the PDF export (default: searched)")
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
    if not args.slides.is_file():
        problems.append(f"slides not found: {args.slides}")
    if args.pdf and not args.pdf.is_file():
        problems.append(f"notebook PDF not found: {args.pdf}")
    for p in problems:
        print(f"error: {p}")
    if problems and not args.force:
        sys.exit(f"{len(problems)} check(s) failed; fix them (or rerun with --force)")

    pdf = args.pdf
    if pdf is None:
        pdf = args.notebook.with_suffix(".pdf").resolve()
        print(f"exporting {pdf.name} ...")
        export_pdf(args.notebook, pdf, find_browser(args.browser))
    elif pdf.is_file() and pdf.stat().st_mtime < args.notebook.stat().st_mtime:
        print("warning: the notebook PDF is older than the notebook; leave out --pdf to export it again")

    files = list(files_to_pack())
    missing = files_without_author(files)  # source files only: the demo notebook has no comment header
    for extra in EXTRA_SRC:
        if extra.is_file():
            files.append(extra)
        else:
            print(f"warning: not found, left out of src/: {extra.relative_to(ROOT).as_posix()}")
    if missing:
        print(f"warning: {len(missing)} source files have no author comment at the top:")
        for f in missing:
            print(f"  {f.relative_to(ROOT).as_posix()}")
    dirty = uncommitted(INCLUDE + [f.relative_to(ROOT).as_posix() for f in EXTRA_SRC])
    if dirty:
        print(f"warning: {len(dirty)} packed files have uncommitted changes:")
        for f in dirty:
            print(f"  {f}")

    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(args.notebook, f"{name}.ipynb")
        if pdf.is_file():
            z.write(pdf, f"{name}.pdf")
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
