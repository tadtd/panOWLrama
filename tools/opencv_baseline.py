#!/usr/bin/env python3
"""OpenCV baseline: estimate H (B -> A) with OpenCV and compare it to V0's H.

For each pair, OpenCV detects + matches features (SIFT or ORB), filters with
Lowe's ratio test, and runs cv2.findHomography with RANSAC. V0 is run with
--debug so its H.txt / matches.bin / keypoints are dumped. The two homographies
are then compared with metrics that do not depend on which features each side
picked:

  overlap_rms   RMS distance between H_cv(p) and H_v0(p) over a grid of B
                pixels that land inside A (the region that is actually blended)
  corner_max    max distance at B's four corners (amplifies perspective error)
  cv_on_v0      median transfer error of OpenCV's own inliers under H_v0
                (independent correspondences scored with V0's model)
  v0_on_cv      median transfer error of V0's inliers under H_cv
  cv_agree      fraction of OpenCV's inliers that are still inliers under H_v0

Verdict: PASS when V0's H explains OpenCV's independent inliers about as well
as OpenCV's own H does (cv_agree >= --min-agree and cv_on_v0 - cv_self <= --tol).
On real hand-held pairs with parallax there is no exact homography, so the two
matrices can differ by a few px in the overlap while both being correct; that
is why the verdict is not based on overlap_rms.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- OpenCV side

def opencv_homography(img_a, img_b, detector: str, ratio: float, thresh: float):
    gray_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)
    if detector == "sift":
        det = cv2.SIFT_create(nfeatures=4000)
        norm = cv2.NORM_L2
    else:
        det = cv2.ORB_create(nfeatures=4000)
        norm = cv2.NORM_HAMMING
    kps_a, des_a = det.detectAndCompute(gray_a, None)
    kps_b, des_b = det.detectAndCompute(gray_b, None)
    if des_a is None or des_b is None or len(kps_a) < 4 or len(kps_b) < 4:
        return None

    # B -> A knn + ratio test, then mutual check against A -> B best match.
    bf = cv2.BFMatcher(norm)
    knn = bf.knnMatch(des_b, des_a, k=2)
    back = {m.queryIdx: m.trainIdx for m in bf.match(des_a, des_b)}
    good = [p[0] for p in knn
            if len(p) == 2 and p[0].distance < ratio * p[1].distance
            and back.get(p[0].trainIdx) == p[0].queryIdx]
    if len(good) < 4:
        return None

    pts_b = np.float64([kps_b[m.queryIdx].pt for m in good])
    pts_a = np.float64([kps_a[m.trainIdx].pt for m in good])
    H, mask = cv2.findHomography(pts_b, pts_a, cv2.RANSAC, thresh,
                                 maxIters=5000, confidence=0.999)
    if H is None:
        return None
    mask = mask.ravel().astype(bool)
    return {
        "H": H / H[2, 2],
        "kps_a": len(kps_a), "kps_b": len(kps_b),
        "matches": len(good), "inliers": int(mask.sum()),
        "in_b": pts_b[mask], "in_a": pts_a[mask],
    }


# -------------------------------------------------------------------- V0 side

def load_records(path: Path, fmt: str):
    data = path.read_bytes()
    n = struct.unpack_from("<Q", data, 0)[0]
    size = struct.calcsize(fmt)
    return [struct.unpack_from(fmt, data, 8 + i * size) for i in range(n)]


def run_v0(stitch: Path, a: Path, b: Path, out_dir: Path, thresh: float):
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [str(stitch), str(a), str(b), str(out_dir / "panorama_v0.png"),
           "--version", "0", "--runs", "1", "--debug",
           "--dump-dir", str(out_dir / "v0"), "--no-csv"]
    # On Windows the exe needs the runtime DLLs of the g++ that built it (e.g.
    # ucrt64), which may be shadowed by another MinGW on PATH (exit code 127).
    env = dict(os.environ)
    gxx = shutil.which("g++")
    if gxx:
        env["PATH"] = str(Path(gxx).parent) + os.pathsep + env.get("PATH", "")
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        print(f"V0 exited with {proc.returncode}\n{proc.stderr}", file=sys.stderr)
        return None
    H = np.loadtxt(out_dir / "v0" / "H.txt").reshape(3, 3)
    kps_a = load_records(out_dir / "v0" / "keypoints_A.bin", "<iifi")
    kps_b = load_records(out_dir / "v0" / "keypoints_B.bin", "<iifi")
    matches = load_records(out_dir / "v0" / "matches.bin", "<iii")
    pts_a = np.float64([kps_a[ia][:2] for ia, _, _ in matches])
    pts_b = np.float64([kps_b[ib][:2] for _, ib, _ in matches])
    inl = transfer_err(H, pts_b, pts_a) < thresh
    return {"H": H, "kps_a": len(kps_a), "kps_b": len(kps_b),
            "matches": len(matches), "inliers": int(inl.sum()),
            "in_b": pts_b[inl], "in_a": pts_a[inl]}


# -------------------------------------------------------------------- metrics

def project(H, pts):
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def transfer_err(H, pts_b, pts_a):
    if len(pts_b) == 0:
        return np.zeros(0)
    return np.linalg.norm(project(H, pts_b) - pts_a, axis=1)


def compare(H_cv, H_v0, wa, ha, wb, hb, step=8):
    corners = np.float64([[0, 0], [wb - 1, 0], [wb - 1, hb - 1], [0, hb - 1]])
    corner_max = np.linalg.norm(project(H_cv, corners) - project(H_v0, corners), axis=1).max()
    xs, ys = np.meshgrid(np.arange(0, wb, step), np.arange(0, hb, step))
    grid = np.c_[xs.ravel(), ys.ravel()].astype(np.float64)
    p_cv = project(H_cv, grid)
    inside = (p_cv[:, 0] >= 0) & (p_cv[:, 0] < wa) & (p_cv[:, 1] >= 0) & (p_cv[:, 1] < ha)
    if not inside.any():
        return corner_max, float("nan"), float("nan")
    d = np.linalg.norm(p_cv[inside] - project(H_v0, grid[inside]), axis=1)
    return corner_max, float(np.sqrt((d ** 2).mean())), float(d.max())


def med(x):
    return float(np.median(x)) if len(x) else float("nan")


# ----------------------------------------------------------------- panorama

def warp_panorama(img_a, img_b, H):
    """Plain OpenCV stitch (B warped into A's frame, A pasted on top) for eyeballing."""
    ha, wa = img_a.shape[:2]
    hb, wb = img_b.shape[:2]
    cb = cv2.perspectiveTransform(np.float64([[[0, 0]], [[wb, 0]], [[wb, hb]], [[0, hb]]]), H)
    allp = np.vstack([cb.reshape(-1, 2), [[0, 0], [wa, ha]]])
    x0, y0 = np.floor(allp.min(axis=0)).astype(int)
    x1, y1 = np.ceil(allp.max(axis=0)).astype(int)
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], dtype=np.float64)
    pano = cv2.warpPerspective(img_b, T @ H, (x1 - x0, y1 - y0))
    pano[-y0:-y0 + ha, -x0:-x0 + wa] = img_a
    return pano


# ----------------------------------------------------------------------- main

def pairs_from_args(args):
    if args.a and args.b:
        return [(args.a.stem, "custom", args.a, args.b)]
    seen, out = set(), []
    with open(args.manifest, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if args.size != "all" and row["size"] != args.size:
                continue
            if args.pair and row["pair"] not in args.pair:
                continue
            key = (row["a_sha256"], row["b_sha256"])
            if key in seen:  # identical images under another name
                print(f"note: {row['pair']}/{row['size']} duplicates an earlier pair, skipped")
                continue
            seen.add(key)
            out.append((row["pair"], row["size"],
                        ROOT / row["a_path"].replace("\\", "/"),
                        ROOT / row["b_path"].replace("\\", "/")))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", type=Path, nargs="?", help="left image (omit to use the manifest)")
    ap.add_argument("b", type=Path, nargs="?", help="right image")
    ap.add_argument("--manifest", type=Path, default=ROOT / "dataset/processed/manifest.csv")
    ap.add_argument("--size", default="small", choices=["small", "medium", "large", "all"])
    ap.add_argument("--pair", action="append", help="only this pair (repeatable)")
    ap.add_argument("--detector", default="sift", choices=["sift", "orb"])
    ap.add_argument("--ratio", type=float, default=0.75)
    ap.add_argument("--thresh", type=float, default=3.0, help="RANSAC inlier threshold, px")
    ap.add_argument("--tol", type=float, default=0.5, help="max extra median error of OpenCV inliers under H_v0, px")
    ap.add_argument("--min-agree", type=float, default=0.9, help="min fraction of OpenCV inliers kept by H_v0")
    ap.add_argument("--stitch", type=Path, default=ROOT / ("stitch.exe" if sys.platform == "win32" else "stitch"))
    ap.add_argument("--out", type=Path, default=ROOT / "results/opencv_baseline")
    args = ap.parse_args()

    rows = []
    for pair, size, pa, pb in pairs_from_args(args):
        name = f"{pair}_{size}"
        img_a, img_b = cv2.imread(str(pa)), cv2.imread(str(pb))
        ha, wa = img_a.shape[:2]
        hb, wb = img_b.shape[:2]
        out_dir = args.out / name

        cv = opencv_homography(img_a, img_b, args.detector, args.ratio, args.thresh)
        v0 = run_v0(args.stitch, pa, pb, out_dir, args.thresh)
        row = {"pair": pair, "size": size}
        if cv is None or v0 is None:
            row["verdict"] = "OPENCV_FAIL" if cv is None else "V0_FAIL"
            rows.append(row)
            print(f"{name}: {row['verdict']}")
            continue

        np.savetxt(out_dir / f"H_opencv_{args.detector}.txt", cv["H"], fmt="%.17g")
        cv2.imwrite(str(out_dir / f"panorama_opencv_{args.detector}.png"), warp_panorama(img_a, img_b, cv["H"]))

        cv_on_v0 = transfer_err(v0["H"], cv["in_b"], cv["in_a"])
        corner_max, overlap_rms, overlap_max = compare(cv["H"], v0["H"], wa, ha, wb, hb)
        row.update({
            "cv_matches": cv["matches"], "cv_inliers": cv["inliers"],
            "v0_matches": v0["matches"], "v0_inliers": v0["inliers"],
            "overlap_rms": overlap_rms, "overlap_max": overlap_max, "corner_max": corner_max,
            "cv_self": med(transfer_err(cv["H"], cv["in_b"], cv["in_a"])),
            "cv_on_v0": med(cv_on_v0),
            "cv_agree": float((cv_on_v0 < args.thresh).mean()),
            "v0_self": med(transfer_err(v0["H"], v0["in_b"], v0["in_a"])),
            "v0_on_cv": med(transfer_err(cv["H"], v0["in_b"], v0["in_a"])),
        })
        ok = row["cv_agree"] >= args.min_agree and row["cv_on_v0"] - row["cv_self"] <= args.tol
        row["verdict"] = "PASS" if ok else "CHECK"
        rows.append(row)

        print(f"\n== {name} ({wa}x{ha}, {args.detector}) ==")
        print(f"  OpenCV: {cv['matches']} matches, {cv['inliers']} inliers")
        print(f"  V0    : {v0['matches']} matches, {v0['inliers']} inliers")
        print("  H_opencv:\n" + np.array2string(cv["H"], precision=6, suppress_small=False, prefix="    "))
        print("  H_v0:\n" + np.array2string(v0["H"], precision=6, suppress_small=False, prefix="    "))
        print(f"  overlap rms/max diff : {overlap_rms:.3f} / {overlap_max:.3f} px")
        print(f"  corner max diff      : {corner_max:.3f} px")
        print(f"  OpenCV inliers, median err  under H_cv {row['cv_self']:.3f}  under H_v0 {row['cv_on_v0']:.3f} px")
        print(f"  OpenCV inliers kept by H_v0 : {row['cv_agree']:.1%}")
        print(f"  V0 inliers, median err      under H_v0 {row['v0_self']:.3f}  under H_cv {row['v0_on_cv']:.3f} px")
        print(f"  -> {row['verdict']}")

    args.out.mkdir(parents=True, exist_ok=True)
    report = args.out / f"report_{args.detector}.csv"
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(report, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"\nreport: {report}")


if __name__ == "__main__":
    main()
