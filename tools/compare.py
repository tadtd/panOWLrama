#!/usr/bin/env python3
"""Stage-by-stage comparison of a version's debug dumps against V0's.

One run:  python tools/compare.py results/v0/debug/<pair>_<size> results/v1/debug/<pair>_<size>
All runs: python tools/compare.py --all results/v0/debug results/v1/debug --out results/v1/compare.csv

Each folder is written by `stitch --debug`. The exit code is 1 if any comparison fails.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SIZES = {"small": (1280, 720), "medium": (1920, 1080), "large": (3840, 2160)}

# Pass limits, proposed in docs/PLAN_V1.md section 6. Tighten them once real numbers exist.
THRESHOLDS = {
    "kp_same_position": 1.0,  # fraction, at least
    "desc_identical": 0.999,  # fraction, at least
    "match_overlap": 0.99,  # fraction, at least
    "corner_error_px": 0.1,  # pixels, at most
    "psnr_db": 48.0,  # dB, at least; every pixel off by exactly 1 gives 48.1 dB
}

# Same layouts as the structs in include/common.h, written raw after a uint64 count.
KEYPOINT = np.dtype([("x", "<i4"), ("y", "<i4"), ("score", "<f4"), ("angle_bin", "<i4")])
DESC = np.dtype([("w", "<u4", (8,))])
MATCH = np.dtype([("ia", "<i4"), ("ib", "<i4"), ("dist", "<i4")])


def load_records(path: Path, dtype: np.dtype) -> np.ndarray:
    """Reads a binary dump: uint64 count, then the raw structs."""
    data = path.read_bytes()
    n = int(np.frombuffer(data, "<u8", 1)[0])
    return np.frombuffer(data, dtype, n, offset=8)


def same_fraction(a: np.ndarray, b: np.ndarray) -> float:
    """Fraction of equal elements; 0 if the lengths differ, 1 if both are empty."""
    if len(a) != len(b):
        return 0.0
    return 1.0 if len(a) == 0 else float(np.mean(a == b))


def compare_keypoints(a: Path, b: Path) -> dict:
    """Compares one image's keypoints: positions, exact scores and orientation bins."""
    ka, kb = load_records(a, KEYPOINT), load_records(b, KEYPOINT)
    pa, pb = ka[["x", "y"]], kb[["x", "y"]]
    return {
        "kp_a": len(ka),
        "kp_b": len(kb),
        "kp_same_position": same_fraction(pa, pb),
        "kp_same_score": same_fraction(ka["score"], kb["score"]),
        "kp_same_angle_bin": same_fraction(ka["angle_bin"], kb["angle_bin"]),
    }


def compare_descriptors(a: Path, b: Path) -> dict:
    """Compares one image's descriptors: identical fraction and mean Hamming distance."""
    da, db = load_records(a, DESC)["w"], load_records(b, DESC)["w"]
    if da.shape != db.shape:
        return {"desc_identical": 0.0, "desc_mean_hamming": float("nan")}
    if len(da) == 0:
        return {"desc_identical": 1.0, "desc_mean_hamming": 0.0}
    bits = np.unpackbits((da ^ db).view(np.uint8).reshape(len(da), -1), axis=1).sum(axis=1)
    return {"desc_identical": float(np.mean(bits == 0)), "desc_mean_hamming": float(bits.mean())}


def compare_matches(a: Path, b: Path) -> dict:
    """Compares match sets as (ia, ib, dist): overlap = intersection / union."""
    ma = set(load_records(a, MATCH).tolist())
    mb = set(load_records(b, MATCH).tolist())
    union = ma | mb
    overlap = len(ma & mb) / len(union) if union else 1.0
    return {"matches_a": len(ma), "matches_b": len(mb), "match_overlap": overlap}


def corner_error(ha: np.ndarray, hb: np.ndarray, w: int, h: int) -> float:
    """Largest distance between the image corners mapped by two homographies, in pixels."""
    corners = np.array([[0, 0, 1], [w - 1, 0, 1], [w - 1, h - 1, 1], [0, h - 1, 1]], float).T
    pa, pb = ha @ corners, hb @ corners
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.hypot(pa[0] / pa[2] - pb[0] / pb[2], pa[1] / pa[2] - pb[1] / pb[2])
    return float(d.max()) if np.isfinite(d).all() else math.inf


def compare_panorama(a: Path, b: Path) -> dict:
    """Compares two panoramas: size, largest channel difference and PSNR."""
    ia = np.asarray(Image.open(a).convert("RGB"), dtype=np.int16)
    ib = np.asarray(Image.open(b).convert("RGB"), dtype=np.int16)
    if ia.shape != ib.shape:
        return {"same_size": False, "max_abs_diff": -1, "psnr_db": 0.0}
    diff = ia - ib
    mse = float(np.mean(diff.astype(np.float64) ** 2))
    psnr = math.inf if mse == 0 else 20 * math.log10(255 / math.sqrt(mse))
    return {"same_size": True, "max_abs_diff": int(np.abs(diff).max()), "psnr_db": psnr}


def summary_inliers(path: Path) -> int:
    """Reads the inlier count from a summary.txt."""
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == "inliers":
            return int(parts[1])
    raise ValueError(f"no inlier count in {path}")


def compare_run(golden: Path, candidate: Path) -> dict:
    """Compares one <pair>_<size> dump folder against the golden one, and sets `verdict`."""
    size = golden.name.rsplit("_", 1)[-1]
    row: dict = {"run": golden.name}
    for side in ("A", "B"):
        kp = compare_keypoints(golden / f"keypoints_{side}.bin", candidate / f"keypoints_{side}.bin")
        desc = compare_descriptors(golden / f"desc_{side}.bin", candidate / f"desc_{side}.bin")
        row.update({f"{k}_{side}": v for k, v in {**kp, **desc}.items()})
    row.update(compare_matches(golden / "matches.bin", candidate / "matches.bin"))
    row["inliers_a"] = summary_inliers(golden / "summary.txt")
    row["inliers_b"] = summary_inliers(candidate / "summary.txt")
    if size in SIZES:
        ha, hb = np.loadtxt(golden / "H.txt"), np.loadtxt(candidate / "H.txt")
        row["corner_error_px"] = corner_error(ha, hb, *SIZES[size])
    else:
        row["corner_error_px"] = float("nan")  # size unknown: not checked
    row.update(compare_panorama(golden / "panorama.png", candidate / "panorama.png"))

    t = THRESHOLDS
    failed = []
    if min(row["kp_same_position_A"], row["kp_same_position_B"]) < t["kp_same_position"]:
        failed.append("keypoints")
    if min(row["desc_identical_A"], row["desc_identical_B"]) < t["desc_identical"]:
        failed.append("descriptors")
    if row["match_overlap"] < t["match_overlap"]:
        failed.append("matches")
    if row["corner_error_px"] > t["corner_error_px"]:  # False for NaN
        failed.append("homography")
    if not row["same_size"] or row["psnr_db"] < t["psnr_db"]:
        failed.append("panorama")
    row["verdict"] = "PASS" if not failed else "FAIL: " + ", ".join(failed)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("golden", type=Path, help="V0 dump folder (with --all: the folder holding them)")
    ap.add_argument("candidate", type=Path, help="dump folder of the version to check")
    ap.add_argument("--all", action="store_true", help="compare every <pair>_<size> subfolder of golden")
    ap.add_argument("--out", type=Path, help="write the results to this CSV file")
    args = ap.parse_args()

    if args.all:
        names = sorted(p.name for p in args.golden.iterdir() if p.is_dir())
        if not names:
            sys.exit(f"no dump folders in {args.golden}")
    rows = []
    for golden, candidate in (
        [(args.golden / n, args.candidate / n) for n in names] if args.all else [(args.golden, args.candidate)]
    ):
        try:
            rows.append(compare_run(golden, candidate))
        except (OSError, ValueError) as e:
            rows.append({"run": golden.name, "verdict": f"FAIL: {e}"})

    for row in rows:
        print(f"{row['run']}: {row['verdict']}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with args.out.open("w", newline="") as f:
            writer = csv.DictWriter(f, fields)
            writer.writeheader()
            writer.writerows(rows)
    sys.exit(0 if all(r["verdict"] == "PASS" for r in rows) else 1)


if __name__ == "__main__":
    main()
