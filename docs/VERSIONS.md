# panOWLrama — What Each Version Implements (V1, V2, V3)

This document lists **what we build** in each GPU version: the kernels, the files, and what changes from the previous version. The algorithms are in [STITCHING_METHOD.md](STITCHING_METHOD.md). Each version is one APOD cycle ([APOD.md](APOD.md)): V1 is the Parallelize cycle, V2 optimizes kernels, V3 optimizes the pipeline; the lists below are the expected outcome and are reordered if the Assess step of the cycle finds otherwise. All versions use the same parameters (`include/params.h`) and produce the same panorama as V0 within agreed correctness tolerances.

Run any version with:

```
./stitch <left> <right> <out> --version 0|1|2|3 [--runs N] [--debug]
```

---

## Shared code used by V1, V2, V3

| File | What it contains |
|---|---|
| `include/cuda_utils.h` | `CUDA_CHECK` macro, `GpuTimer` (cudaEvent pair, ms), `DeviceBuffer<T>` (RAII `cudaMalloc`/`cudaFree`) |
| `include/hd_math.h` | `PAN_HD` inline functions usable on CPU and GPU: 4-point DLT solve (8×8 Gauss–Jordan, double), degeneracy test, `apply_h` |
| `include/gpu_context.h`, `src/common/gpu_context.cu` | `GpuContext`: every device buffer (images, gray/blur, gradients, R, candidates, keypoints, descriptors, matches, samples, H, canvas), allocated once for a given image size and reused across runs; pattern table uploaded here |
| `src/main.cpp`, `src/common/cli.cpp` | `--version 0..3` dispatch to `run_v0` … `run_v3`; CSV `device` = GPU name |
| `Makefile` | `make cuda` → `stitch` with all versions (`nvcc -O3 -std=c++17 -arch=sm_75 -fmad=false`) |
| `tests/test_cuda.cu` | Each kernel on a small input vs the V0 function |
| `tools/compare.py --all` | Stage-by-stage comparison of `results/vN/debug/` against `results/v0/debug/` (the V1 evaluation notebook runs the same comparison in its section 4.1) |

---

## V1 — Basic CUDA

**What it is:** the whole pipeline on the GPU, one thread per natural work item, global memory only, default stream. Inputs are copied up once and the panorama copied down once.

**Block sizes** (`include/cuda_utils.h`): per-pixel kernels use 2D blocks of **32×8** (256 threads), so each warp covers 32 consecutive pixels of one row and its loads and stores of a row-major image coalesce into full 128-byte segments (a 16×16 block would split each warp over two rows). Per-item kernels (keypoints, descriptors, matches, hypotheses) use 1D blocks of **256** threads. `refit_kernel` is one block of one thread.

**Files:** `include/v1_cuda.h`, `src/v1_cuda/{preprocess,keypoints,describe,match,ransac,warp_blend,pipeline}.cu`

| # | Stage | What we implement |
|---|---|---|
| 1 | Preprocess | `gray_kernel` (1 thread/pixel, RGB8 → float BT.601); `blur_h_kernel`, `blur_v_kernel` (1 thread/output pixel, 7 taps from global memory, clamp-to-edge, weights passed as a kernel argument) |
| 2 | Keypoints | `sobel_kernel` (Ix, Iy); `harris_kernel` (5×5 window sum, R, zero inside the 16 px margin); R<sub>max</sub> with `thrust::reduce`; `nms_kernel` (strict max in 9×9, lower-index tie-break, relative threshold, append 64-bit key `(~bits(R) << 32) \| idx` with `atomicAdd`); top-K with `thrust::sort` + unpack first 2000 to `Keypoint` |
| 3 | Describe | `describe_kernel` (1 thread/keypoint): intensity-centroid moments over radius 15, `atan2f` → orientation bin, 256 binary tests with the pre-rotated pattern table in global memory, writes 8 words + `angle_bin` |
| 4 | Match | `match_ab_kernel` (1 thread/A descriptor: best + second best over B with `__popc`); `match_ba_kernel` (1 thread/B descriptor: best in A); `filter_kernel` (ratio `4·d1 < 3·d2` + cross-check, one slot per A); `thrust::copy_if` to compact in ascending `ia` |
| 5 | RANSAC | Host generates the 1024 samples (same as V0) and uploads them; `ransac_kernel` (1 thread/hypothesis: degeneracy test, 8×8 solve from `hd_math.h`, count inliers); best hypothesis by `atomicMax` on `(count << 32) \| (0xFFFFFFFF − idx)`; `inlier_mark_kernel` (inlier mask); `refit_kernel` (1 thread, match order: normalize, 9×9 AᵀA, Jacobi smallest eigenvector, denormalize); re-score with `inlier_mark_kernel` + `thrust::reduce`; refit + re-score repeat on the host up to `REFIT_ROUNDS` while the inlier set grows |
| 6 | Warp + blend | Host reads back H + inlier count, checks `MIN_INLIERS`, computes canvas and H⁻¹ with V0's functions; `warp_kernel` (1 thread/output pixel: exact fetch from A, manual bilinear from B, feather weights, round + clamp) |

**Output:** `results/v1/…` panoramas, `times.csv`, debug dumps, Nsight Systems + Nsight Compute reports.

---

## V2 — Kernel-level optimization

**What changes from V1:** the kernels of the hot stages are rewritten to use shared memory, constant memory, read-only loads and warp-level primitives. The pipeline (launch order, single stream, data flow) is the same as V1, so V1 → V2 speedup comes from the kernels only.

**Files:** `include/v2_cuda.h`, `src/v2_cuda/{preprocess,keypoints,describe,match,ransac,warp_blend,pipeline}.cu`. Every change has a switch (`--opts`; the default `best` turns on the five kept by the ablation, `warp_f32`, `ransac_warp`, `refit_fast`, `match_tiled` and `describe_warp`; `--opts all` turns all ten on; `--opts none` runs V1's kernels), and a stage whose switches are off calls the V1 code. How each change is built, checked and measured: [PLAN_V2.md](PLAN_V2.md).

**Order from the V1 assessment.** The first full V1 run on a Tesla T4 (`notebooks/PanOWLrama_V1_Eval.ipynb`, "Decisions for V2") reordered the plan made at the midterm. At large resolution V1 takes 63 ms, of which warp/blend is 37%, host–device copies 38% and RANSAC 11%; the stencil stages (blur, Sobel, Harris, NMS) are only about 5%. The midterm expected the stencil stages to come first, so they move to the end of V2, and the rows below are in the order we implement and measure them:

| Priority | # | Stage | What we implement | Evidence from V1 |
|---|---|---|---|---|
| 1 | 6 | Warp + blend | **Per-pixel math in `float`** instead of `double` (inverse mapping, bilinear weights, feathering). It changes the panorama slightly, so the team agrees on it first and checks it against the PSNR limit; it is dropped if it fails. Then: images stored as RGBA `uchar4` on the device (one 4-byte load per sample); `__ldg` read-only loads; H⁻¹ in `__constant__`; block shape tuned (V1's 32×8 against 32×4 and 32×16) once the kernel is no longer FP64-bound | `warp_kernel` is 54% of kernel time at large and compute-bound: SM throughput 85%, DRAM 1.7%, occupancy 91%. FP64 runs at 1/32 of the FP32 rate on the T4. Amdahl bound for this change alone: about 2.1× end to end at large |
| 2 | 5 | RANSAC | `ransac_warp_kernel`: one warp per hypothesis, matched point coordinates loaded once per block into shared memory, lane 0 solves the 8×8 system, all lanes score matches in a strided loop, a `__shfl_down_sync` reduction for the count (`__reduce_add_sync` needs sm_80; the T4 is sm_75). `refit_fast`: the refit rounds run on the host with V0's `refit_dlt_normalized` (the match coordinates are read back once, a few KB), so H is V0's exactly; the fallback, if the copy costs more than it saves, is AᵀA accumulated by one block with a fixed-order reduction. `double` everywhere, as in V0 | V1 RANSAC is 0.6–0.9× of V0, the only stage slower than V0. `ransac_kernel` occupancy 25% (1024 threads); `refit_kernel` occupancy 3%, SM 1.4% |
| 3 | 2 | Keypoints | `harris_tiled_kernel`: one kernel for Sobel + products + 5×5 sum — tile + halo in shared memory, Ix², Iy², IxIy stored once in shared memory, each thread sums its window in V0's order; R<sub>max</sub> by warp-shuffle reduction + one `atomicMax` per block; `nms_tiled_kernel`: R tile + 4 px halo in shared memory | 7–8% of V1 at medium and large |
| 4 | 4 | Match | `match_tiled_kernel`: tiles of B descriptors in shared memory, A descriptors in registers; **both passes in one kernel** — row best/second in registers, column best via `atomicMin` on packed `(dist << 16) \| ia` per B; replaces `match_ab` + `match_ba` | 2–5% of V1; already 160–220× faster than V0 |
| 5 | 3 | Describe | The pre-rotated pattern table read with `__ldg` as one `int4` per test (it is 120 KB, larger than the 64 KB of constant memory, and each lane reads a different test, which constant memory would serialize); `describe_warp_kernel`: one warp per keypoint, moments in a fixed-order reduction, each lane runs 8 of the 256 tests, `__ballot_sync` assembles the descriptor words | 1–5% of V1; only 15–28× faster than V0 because at most 2000 threads per image |
| 6 | 1 | Preprocess | `gray_blur_h_kernel`: loads an RGB tile + 3 px halo into shared memory, converts to gray once, blurs horizontally from shared memory; `blur_v_tiled_kernel`: shared tile + vertical halo; blur weights in `__constant__` | 2–3% of V1 |

**Measuring V2 changes.** The run-to-run variation of V1 at large is 9–21%, against under 1% at medium for the standard pairs, so the 3% keep-or-drop rule of APOD is judged at medium, or at large with more runs or the minimum time.

**Output:** `results/v2/…` plus `ablation.csv` with the time of each optimization measured on its own against V1.

---

## V3 — Pipeline-level optimization

**What changes from V2:** the kernels stay as in V2 `best`, except two that the V2 profile points at. V3 changes how the pipeline runs: host memory, transfers, streams, synchronization and launches. V3 must be **byte-identical to V2 `best`** (same keypoints, matches, H and panorama), because none of these changes alters the arithmetic.

**Files:** `include/v3_cuda.h`, `include/v3_context.h`, `src/v3_cuda/{pipeline,preprocess,keypoints,describe,match,ransac}.cu`. V3 has its own host-side stage functions, which launch the V1 and V2 kernels on its streams; the warp reuses `v2_warp_blend` on V3's stream, so nothing runs on the default stream. Every change has a switch (`--version 3 --opts`; the default `best` turns on the three kept by the ablation, `pinned`, `streams` and `ransac_split`; `--opts all` turns all seven on; `--opts none` runs V2 `best`). How each change is built, checked and measured: [PLAN_V3.md](PLAN_V3.md). The measured results: [REPORT_V3.md](REPORT_V3.md).

**Result.** V3 `best` is 1.8–1.9× faster than V2 `best` and byte-identical to it. Kept: `pinned`, `streams`, `ransac_split`. Built but dropped (no gain above the noise in two sessions): `dev_rmax`, `few_syncs`, `cub`, `kp_fused`. Not built (stop rule after the re-assess): `graph`, `strips`.

**Order from the V2 assessment.** At large, V2 takes 36.4 ms, and the host–device copies are 25.7 ms (71%) of it. The copies run at about 4.7 GB/s because the host buffers are pageable. All kernels together take about 10.5 ms, so faster kernels alone could give at most 1.4×. Nsight Systems also counts about 11 small blocking copies per run (R<sub>max</sub>, candidate and match counts, the best hypothesis, the match coordinates, pageable uploads), and each one stops the host until the GPU is idle. The rows below are in the order we implement and measure them:

| Priority | Switch | What we implement | Stages affected | Evidence from V2 |
|---|---|---|---|---|
| 1 | `pinned` | **Pinned host memory**: `cudaHostRegister` on the input images and the panorama buffer, registered once in the untimed warm-up run. A pinned "mailbox" holds the small values that are read or written per run. `cudaMemcpyAsync` everywhere | `h2d`, `d2h`, all small copies | Copies are 46/53/71% of V2 at small/medium/large. Expected copies about 25.7 → 9 ms at large |
| 2 | `streams` | **Two CUDA streams for A and B**: B uploads while A is preprocessed, stages 1–3 of A and B run concurrently, and an event joins them before matching. Nothing runs on the legacy default stream | `h2d`, 1–3 | Everything is serial in V2. Needs `pinned` |
| 3 | `dev_rmax`, `few_syncs` | **Fewer blocking reads**: R<sub>max</sub> stays on the device (NMS reads the threshold from a device pointer). The values the host really needs are batched into one async read per sync point, placed where the other stream still has work queued. Result: about 4 sync points per run instead of about 11 | 2, 4, 5 | About 11 blocking copies per run; they matter most at small |
| 4 | `cub` | **CUB instead of thrust**: `cub::DeviceRadixSort` for the candidate keys, `cub::DeviceSelect` for the match compaction, with temp storage allocated once per stream. The `atomicAdd` candidate list stays, because the candidates are sorted afterwards | 2, 4 | thrust allocates temporary storage inside the timed region on every call, and it cannot be captured in a Graph |
| 5 | `kp_fused` | **Sobel + Harris fused with tall tiles** (32×32 outputs, a 38×38 blur tile in shared memory, several tiles per block). The 5×5 window is summed in V0's order, so R is bit-identical | 2 | `harris_kernel` + `sobel_kernel` are 30% of kernel time. V2's `harris_tiled` lost with 32×8 tiles (2.1× halo overhead, L1 93%) |
| 6 | `ransac_split` | **RANSAC solve and score split**: one thread per hypothesis solves the 8×8 system, then V2's one warp per hypothesis scores it | 5 | `ransac_warp_kernel`: occupancy 44%, with the solve serial on lane 0. RANSAC is 20% of V2 at small |
| 7 | `graph` (not built) | **CUDA Graph** of the segment before the first host read (upload, preprocess, Harris, NMS of A and B across both streams), captured once per image size and replayed each run | 1–2 | Launch overhead at small and medium. Needs `dev_rmax`, `few_syncs` and `cub` |
| 8 | `strips` (not built) | **Strip-wise warp + download** (optional): strip *i+1* is warped while strip *i* is copied back on the other stream | 6, `d2h` | The warp is only 1.4 ms in V2, so at most 1–1.4 ms can be hidden |

**Dropped from the midterm plan.**
- **Texture object for B with hardware bilinear filtering.** The warp is only 1.4 ms in V2, and hardware bilinear uses 8-bit weights, which would break identity with V2.
- **Refit rounds on the device.** `refit_fast` on the host is exact and costs one batched read.
- **Gray + blur fusion.** It was measured in V2 (`gray_blur_tiled`) and gave no gain.
- **Prefix-sum compaction in NMS.** It is not needed (see `cub`).

**Measuring V3 changes.**
- V2 and V3 are interleaved per pair and per run in one session, and the SM clock is recorded with every row.
- The ablation includes leave-one-out runs.
- Per-stage times come from non-blocking events, so with overlap they can add up to more than the end-to-end time. The evidence is end to end plus the nsys timeline.

**Output:** `results/v3/…`, `ablation.csv` against V2 `best`, Nsight Systems timelines of V2 and V3 showing the copy/compute overlap and the remaining sync points.

---

## Summary

| | V1 | V2 (`best`) | V3 (`best`) |
|---|---|---|---|
| Memory | Global only | + shared, constant, read-only (`__ldg`) | + pinned host memory, async copies |
| Thread mapping | 1 thread / item | Tiles, 1 warp / keypoint, 1 warp / hypothesis | + 1 thread / hypothesis for the RANSAC solve |
| Precision of the warp | `double` | `float` per pixel | Same as V2 |
| Matching | 2 kernels (A→B, B→A) | 1 tiled kernel, both directions | Same as V2 |
| Compaction / sort | `atomicAdd` + thrust | Same as V1 | Same as V2 (CUB built as `cub`, not kept) |
| RANSAC refit | On the device | On the host (V0's code) | Same as V2 |
| Concurrency | Default stream | Default stream | 2 streams (A and B), nothing on the default stream |
| Host synchronization | About 11 blocking reads per run | Same as V1 | Same as V2 (batched reads built as `few_syncs`, not kept) |
| Launch overhead | Many small kernels | Same as V1 | Same as V2 (`kp_fused` built, not kept; CUDA Graph not built) |
