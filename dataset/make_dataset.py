#!/usr/bin/env python3
"""Prepare 16:9 panorama input pairs at small/medium/large resolutions."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

from PIL import Image, ImageOps

SIZES = {"small": (1280, 720), "medium": (1920, 1080), "large": (3840, 2160)}


def load_oriented(path: Path) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def crop_16x9(img: Image.Image):
    w, h = img.size
    if h > w:
        print(f"warning: portrait source {w}x{h}")
    target = 16 / 9
    if w / h > target:
        nw = round(h * target)
        x0 = (w - nw) // 2
        box = (x0, 0, x0 + nw, h)
    else:
        nh = round(w / target)
        y0 = (h - nh) // 2
        box = (0, y0, w, y0 + nh)
    return img.crop(box), box


def resize_to(img: Image.Image, w: int, h: int) -> Image.Image:
    if img.width < w or img.height < h:
        print(f"warning: upscaling {img.width}x{img.height} to {w}x{h}")
    return img.resize((w, h), Image.Resampling.LANCZOS)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_pair(a: Image.Image, b: Image.Image) -> None:
    if a.size != b.size:
        raise ValueError(f"source sizes differ: {a.size} vs {b.size}")
    if a.width < a.height or b.width < b.height:
        raise ValueError("dataset expects landscape images")


def process_pair(pair_dir: Path, out_root: Path):
    a_path = next(pair_dir.glob("*A.*"), None)
    b_path = next(pair_dir.glob("*B.*"), None)
    if not a_path or not b_path:
        raise FileNotFoundError(f"expected *A.* and *B.* in {pair_dir}")
    a = load_oriented(a_path)
    b = load_oriented(b_path)
    validate_pair(a, b)
    a_crop, box_a = crop_16x9(a)
    b_crop, box_b = crop_16x9(b)
    if box_a != box_b:
        print(f"warning: crop boxes differ for {pair_dir.name}: {box_a} vs {box_b}")
    rows = []
    for size_name, (w, h) in SIZES.items():
        out_dir = out_root / size_name
        out_dir.mkdir(parents=True, exist_ok=True)
        pa = out_dir / f"{pair_dir.name}_A.png"
        pb = out_dir / f"{pair_dir.name}_B.png"
        resize_to(a_crop, w, h).save(pa)
        resize_to(b_crop, w, h).save(pb)
        rows.append({
            "pair": pair_dir.name, "size": size_name, "width": w, "height": h,
            "source_width": a.width, "source_height": a.height, "crop_box": str(box_a),
            "a_path": str(pa), "b_path": str(pb), "a_sha256": sha256(pa), "b_sha256": sha256(pb),
        })
    return rows


def write_manifest(out_root: Path, rows) -> None:
    if not rows:
        return
    with (out_root / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="dataset/raw", type=Path)
    ap.add_argument("--out", default="dataset/processed", type=Path)
    args = ap.parse_args()
    rows = []
    for pair_dir in sorted(p for p in args.raw.iterdir() if p.is_dir()):
        rows.extend(process_pair(pair_dir, args.out))
    write_manifest(args.out, rows)


if __name__ == "__main__":
    main()
