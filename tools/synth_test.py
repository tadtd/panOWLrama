#!/usr/bin/env python3
"""Create a synthetic shifted pair and a ground-truth homography."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--dx", type=int, default=80)
    ap.add_argument("--dy", type=int, default=20)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    img = Image.open(args.image).convert("RGB")
    shifted = Image.new("RGB", img.size)
    shifted.paste(img, (args.dx, args.dy))
    img.save(args.out_dir / "synthetic_A.png")
    shifted.save(args.out_dir / "synthetic_B.png")
    # H maps B coordinates back into A coordinates.
    (args.out_dir / "H_true.txt").write_text(f"1 0 {-args.dx}\n0 1 {-args.dy}\n0 0 1\n", encoding="utf-8")


if __name__ == "__main__":
    main()
