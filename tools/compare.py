#!/usr/bin/env python3
"""Lightweight V0 golden-output comparison helpers."""

from __future__ import annotations

import argparse
import math
import struct
from pathlib import Path

from PIL import Image


def load_records(path: Path, fmt: str):
    data = path.read_bytes()
    n = struct.unpack_from("<Q", data, 0)[0]
    size = struct.calcsize(fmt)
    return [struct.unpack_from(fmt, data, 8 + i * size) for i in range(n)]


def compare_matches(a: Path, b: Path):
    ma = set(load_records(a, "<iii"))
    mb = set(load_records(b, "<iii"))
    overlap = len(ma & mb)
    total = max(1, len(ma | mb))
    return {"matches_a": len(ma), "matches_b": len(mb), "overlap_frac": overlap / total}


def compare_panorama(a: Path, b: Path):
    ia = Image.open(a).convert("RGB")
    ib = Image.open(b).convert("RGB")
    if ia.size != ib.size:
        return {"same_shape": False}
    da = ia.tobytes()
    db = ib.tobytes()
    mse = sum((x - y) ** 2 for x, y in zip(da, db)) / max(1, len(da))
    psnr = float("inf") if mse == 0 else 20 * math.log10(255 / math.sqrt(mse))
    return {"same_shape": True, "psnr": psnr}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("golden", type=Path)
    ap.add_argument("candidate", type=Path)
    args = ap.parse_args()
    print(compare_matches(args.golden / "matches.bin", args.candidate / "matches.bin"))
    print(compare_panorama(args.golden / "panorama.png", args.candidate / "panorama.png"))


if __name__ == "__main__":
    main()
