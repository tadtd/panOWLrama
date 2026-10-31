# panOWLrama — What Each Version Implements (V1, V2, V3)

This document lists **what we build** in each GPU version: the kernels, the files, and what changes from the previous version. The algorithms are in [STITCHING_METHOD.md](STITCHING_METHOD.md). Each version is one APOD cycle ([APOD.md](APOD.md)): V1 is the Parallelize cycle, V2 optimizes kernels, V3 optimizes the pipeline; the lists below are the expected outcome and are reordered if the Assess step of the cycle finds otherwise. All versions use the same parameters (`include/params.h`) and produce the same panorama as V0 within agreed correctness tolerances.

Run any version with:

```
./stitch_cuda <left> <right> <out> --version 1|2|3 [--runs N] [--debug]
```

---

## Shared code used by V1, V2, V3

| File | What it contains |
|---|---|
| `include/cuda_utils.h` | `CUDA_CHECK` macro, `GpuTimer` (cudaEvent pair, ms), `DeviceBuffer<T>` (RAII `cudaMalloc`/`cudaFree`) |
| `include/hd_math.h` | `PAN_HD` inline functions usable on CPU and GPU: 4-point DLT solve (8×8 Gauss–Jordan, double), degeneracy test, `apply_h` |
| `include/gpu_context.h`, `src/common/gpu_context.cu` | `GpuContext`: every device buffer (images, gray/blur, gradients, R, candidates, keypoints, descriptors, matches, samples, H, canvas), allocated once for a given image size and reused across runs; pattern table and RANSAC samples uploaded here |
| `src/main.cpp`, `src/common/cli.cpp` | `--version 0..3` dispatch to `run_v0` … `run_v3`; CSV `device` = GPU name |
| `Makefile` | `make cuda` → `stitch_cuda` (`nvcc -O3 -std=c++17 -arch=sm_75 -fmad=false`) |
| `tests/test_cuda.cu` | Each kernel on a small input vs the V0 function |
| `tools/compare.py --all` | Stage-by-stage comparison of `results/vN/debug/` against `results/v0/debug/` |

---

## V1 — Basic CUDA

**What it is:** the whole pipeline on the GPU, one thread per natural work item, global memory only, default stream. Inputs are copied up once and the panorama copied down once.

**Files:** `include/v1_cuda.h`, `src/v1_cuda/{preprocess,keypoints,describe,match,ransac,warp_blend,pipeline}.cu`

| # | Stage | What we implement |
|---|---|---|
| 1 | Preprocess | `gray_kernel` (1 thread/pixel, RGB8 → float BT.601); `blur_h_kernel`, `blur_v_kernel` (1 thread/output pixel, 7 taps from global memory, clamp-to-edge, weights passed as a kernel argument) |
| 2 | Keypoints | `sobel_kernel` (Ix, Iy); `harris_kernel` (5×5 window sum, R, zero inside the 16 px margin); R<sub>max</sub> with `thrust::reduce`; `nms_kernel` (strict max in 9×9, lower-index tie-break, relative threshold, append 64-bit key `(~bits(R) << 32) \| idx` with `atomicAdd`); top-K with `thrust::sort` + unpack first 2000 to `Keypoint` |
| 3 | Describe | `describe_kernel` (1 thread/keypoint): intensity-centroid moments over radius 15, `atan2f` → orientation bin, 256 binary tests with the pre-rotated pattern table in global memory, writes 8 words + `angle_bin` |
| 4 | Match | `match_ab_kernel` (1 thread/A descriptor: best + second best over B with `__popc`); `match_ba_kernel` (1 thread/B descriptor: best in A); `filter_kernel` (ratio `4·d1 < 3·d2` + cross-check, one slot per A); `thrust::copy_if` to compact in ascending `ia` |
| 5 | RANSAC | Host generates the 1024 samples (same as V0) and uploads them; `ransac_kernel` (1 thread/hypothesis: degeneracy test, 8×8 solve from `hd_math.h`, count inliers); best hypothesis by `atomicMax` on `(count << 32) \| (0xFFFFFFFF − idx)`; `inlier_mark_kernel`; `refit_accumulate_kernel` (one block, fixed-order tree reduction of the 9×9 AᵀA in normalized coordinates); `jacobi_kernel` (1 thread, smallest eigenvector, denormalize); `rescore_kernel` (final inlier count) |
| 6 | Warp + blend | Host reads back H + inlier count, checks `MIN_INLIERS`, computes canvas and H⁻¹ with V0's functions; `warp_kernel` (1 thread/output pixel: exact fetch from A, manual bilinear from B, feather weights, round + clamp) |

**Output:** `results/v1/…` panoramas, `times.csv`, debug dumps, Nsight Systems + Nsight Compute reports.

---

## V2 — Kernel-level optimization (memory hierarchy)

**What changes from V1:** the kernels of the hot stages are rewritten to use shared memory, constant memory, read-only loads and warp-level primitives. The pipeline (launch order, single stream, data flow) is the same as V1, so V1 → V2 speedup comes from the kernels only.

**Files:** `include/v2_cuda.h`, `src/v2_cuda/*.cu` (only the stages that change; unchanged stages call V1)

| # | Stage | What we implement |
|---|---|---|
| 1 | Preprocess | `gray_blur_h_kernel`: loads an RGB tile + 3 px halo into shared memory, converts to gray once, blurs horizontally from shared memory; `blur_v_tiled_kernel`: shared tile + vertical halo; blur weights in `__constant__` |
| 2 | Keypoints | `harris_tiled_kernel`: one kernel for Sobel + products + 5×5 sum — tile + halo in shared memory, Ix², Iy², IxIy stored once in shared memory, each thread sums its window in V0's order; R<sub>max</sub> by warp-shuffle reduction + one `atomicMax` per block; `nms_tiled_kernel`: R tile + 4 px halo in shared memory |
| 3 | Describe | Pattern table in `__constant__` memory; `describe_warp_kernel`: one warp per keypoint, moments in a fixed-order reduction, each lane runs 8 of the 256 tests, `__ballot_sync` assembles the descriptor words |
| 4 | Match | `match_tiled_kernel`: tiles of B descriptors in shared memory, A descriptors in registers; **both passes in one kernel** — row best/second in registers, column best via `atomicMin` on packed `(dist << 16) \| ia` per B; replaces `match_ab` + `match_ba` |
| 5 | RANSAC | `ransac_warp_kernel`: one warp per hypothesis, matched point coordinates loaded once per block into shared memory, lane 0 solves the 8×8 system, all lanes score matches in a strided loop, `__reduce_add_sync` for the count |
| 6 | Warp + blend | Images stored as RGBA `uchar4` on the device (one 4-byte load per sample); `__ldg` read-only loads; H⁻¹ in `__constant__`; block shape tuned (16×16 vs 32×8) for coalesced writes |

**Output:** `results/v2/…` plus `ablation.csv` with the time of each optimization measured on its own against V1.

---

## V3 — Pipeline-level optimization

**What changes from V2:** the kernels stay mostly as in V2; V3 changes how the pipeline is run — transfers, concurrency, launches and allocation.

**Files:** `include/v3_cuda.h`, `src/v3_cuda/pipeline.cu` plus the stages that change

| # | What we implement | Stages affected |
|---|---|---|
| 1 | **Pinned host memory** (`cudaHostAlloc`) for both inputs and the panorama, `cudaMemcpyAsync` everywhere | `h2d`, `d2h` |
| 2 | **Two CUDA streams for A and B**: B uploads while A is preprocessed; stages 1–3 of A and B run concurrently; an event joins them before matching | 1–3 |
| 3 | **Strip-wise warp + download**: the canvas is split into horizontal strips; strip *i+1* is warped while strip *i* is copied back on the other stream | 6, `d2h` |
| 4 | **Prefix-sum compaction and CUB sort**: `cub::DeviceSelect` replaces the `atomicAdd` candidate list in NMS and `thrust::copy_if` in matching; `cub::DeviceRadixSort` with a preallocated temp buffer replaces `thrust::sort` | 2, 4 |
| 5 | **Texture object for B** with hardware bilinear filtering (`cudaFilterModeLinear`); kept only if faster than V2's manual bilinear and within the panorama tolerance | 6 |
| 6 | **Kernel fusion**: gray + blur + Sobel chain, ratio/cross-check filter folded into the matching kernel, re-score folded into the refit | 1, 2, 4, 5 |
| 7 | **CUDA Graph** of stages 1–5, captured once per image size and replayed each run; stage 6 launched after the canvas size is known | 1–5 |
| 8 | **Canvas on the device**: a 1-thread kernel computes the canvas size from H, so the only blocking host read is the canvas size | 5–6 |

**Output:** `results/v3/…`, `ablation.csv` against V2, Nsight Systems timeline showing copy/compute overlap.

---

## Summary

| | V1 | V2 | V3 |
|---|---|---|---|
| Memory | Global only | + shared, constant, read-only, RGBA | + pinned host, texture |
| Thread mapping | 1 thread / item | Tiles, 1 warp / keypoint, 1 warp / hypothesis | Same as V2 |
| Matching | 2 kernels (A→B, B→A) | 1 tiled kernel, both directions | Fused with filter |
| Compaction / sort | `atomicAdd` + thrust | Same as V1 | CUB select + radix sort |
| Concurrency | Default stream | Default stream | 2 streams, strip-wise output overlap |
| Launch overhead | Many small kernels | Fewer (fused Sobel+Harris, gray+blur) | Fusion + CUDA Graph |
