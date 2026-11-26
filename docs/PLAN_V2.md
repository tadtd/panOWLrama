# V2 Implementation Plan: Kernel-Level Optimization

V2 is APOD cycle 2 ([APOD.md](APOD.md)). Its Assess input is the V1 evaluation (`notebooks/PanOWLrama_V1_Eval.ipynb`, sections 5–7), and its main step is **Optimize (kernels)**: the pipeline, the launch order and the single default stream stay as in V1, so the V1 → V2 speedup comes from the kernels only. Transfers, streams, fusion across stages and CUDA Graphs belong to V3.

What to build is listed in [VERSIONS.md](VERSIONS.md#v2--kernel-level-optimization), in priority order. This plan adds the evidence behind that order, how each change is built and checked, and the order of work. The report section for V2 follows the course's five parts (bottleneck, idea, implementation, result, analysis) for every change, so each section below is written in that shape; result and analysis are filled in after the runs.

## 1. What the V1 Assess step found

Tesla T4, mean of 5 runs over the three standard pairs.

| | small | medium | large |
|---|---|---|---|
| V1 end to end (ms) | 15.8 | 23.1 | 63.0 |
| Speedup over V0 | 26× | 34× | 41× |
| Copies H2D + D2H (% of V1) | 18% | 26% | 38% |

| Stage | V1 medium (ms) | V1 large (ms) | Share at large | Speedup over V0 (large) | Bound (ncu, large) |
|---|---|---|---|---|---|
| Warp + blend | 7.73 | 23.57 | 37% | 42× | **Compute, FP64**: SM 85%, DRAM 1.7%, occupancy 91% |
| RANSAC | 4.77 | 6.93 | 11% | **0.6×** (slower than V0) | **Latency**: `ransac_kernel` occupancy 25%, SM 8.6%; `refit_kernel` occupancy 3%, SM 1.4% |
| Keypoints | 1.77 | 4.56 | 7% | 239× | Cache-served stencils (requested bytes 2–5× the DRAM peak) |
| Preprocess | 0.48 | 1.74 | 3% | 148× | Cache-served stencil |
| Match | 1.12 | 1.06 | 2% | 218× | `match_ab`/`match_ba` near the bandwidth bound of their requested bytes |
| Describe | 1.08 | 0.90 | 1% | 28× | Latency, at most 2000 threads per image |
| Copies (`t_h2d` + `t_d2h`) | 6.09 | 24.11 | 38% | — | PCIe, pageable host memory (≈ 4.5 GB/s). **V3** |

**How this differs from the hypotheses in `APOD.md` §1.4.** Blur, Harris and NMS were expected to be the memory-bound hot spots; they are about 5% of V1 at large, because the caches serve their re-reads. The warp was expected to be a memory-bound gather; it is compute-bound on FP64. RANSAC was expected to be small; it is the only stage slower than V0. V2 is therefore reordered: warp first, RANSAC second, the stencil stages last.

**Ceiling of V2.** The copies cannot shrink in V2. If every kernel took no time, V2 would be at most 63.0 / 24.1 = 2.6× faster than V1 at large and 23.1 / 6.1 = 3.8× at medium. A realistic target is 1.5–2× at large; the rest is V3's job, and the V2 report says so.

## 2. Decisions

| Decision | Choice | Why |
|---|---|---|
| **D1. Warp precision (needs team agreement before step 3)** | Per-pixel math of the warp in `float`. The canvas size, H and H⁻¹ stay `double` on the host, as in V0 | FP64 runs at 1/32 of the FP32 rate on the T4, and it is what limits the hottest kernel. This changes the panorama slightly, so it is the first V2 change that is **not bit-identical** to V0. It is kept only if it passes the panorama tolerance (§5). If the team rejects it, step 3 keeps `double` and only the memory changes of §3.1 remain, with a much smaller gain |
| D2. RANSAC precision | `double` stays for the solve, the scoring and the refit | Fixed decision in `AGENTS.md` |
| D3. Code layout | `src/v2_cuda/` holds only the stages that change; `run_v2` calls the V1 stage functions for the others. Device helpers that V3 will also use (the `float` bilinear and feather functions) go in `include/hd_math.h` as new `_f` functions, never into V0's `double` functions | One copy of shared logic (`AGENTS.md`); V0 and V1 must not change |
| D4. Switches | `--opts LIST` (comma-separated names; `best` by default, which is the set kept by the ablation; `all` for every switch; `none` for the V1 kernels). Each change in §3 has a name, for example `warp_f32`, `ransac_warp`. `--version 2 --opts none` must give V1's outputs and times | APOD §3.1: every change behind a switch, so before and after run on the same build. The CSV schema does not change; the options of each run are written to `ablation.csv`, not to `times.csv` |
| D5. Block shapes | Per-pixel kernels keep V1's 32×8 unless the ablation shows a better shape; the block shape is tuned last, once the warp is no longer FP64-bound | Each warp covers one 128-byte row segment |
| D6. Timing | Unchanged: `GpuTimer` per stage, `t_h2d`/`t_d2h` for the image copies only, 1 warm-up + 5 runs | Comparable with V0 and V1 |
| D7. Where changes are judged | Keep or drop on **medium**, confirmed on large with the minimum of 10 runs | V1's run-to-run variation is under 1% at medium (standard pairs) but 9–21% at large, so the 3% rule cannot be judged on a 5-run mean at large |

## 3. The changes

Each change lists the five report parts. "Expected" is the hypothesis written into `results/v2/ablation.csv` **before** the change is measured.

### 3.1 Warp + blend (`warp_f32`, then `warp_mem`) — owner: Đỗ Tiến Đạt

- **Bottleneck.** `warp_kernel` is 54% of V1's kernel time at large. ncu: SM throughput 85%, DRAM 1.7%, achieved occupancy 91%, so it is compute-bound with the GPU already full. Every per-pixel operation (canvas → A offset, H⁻¹ application with its divide, the four bilinear weights, the feather weights, the blend) is `double`.
- **Idea.** Do the per-pixel math in `float`, which the T4 runs 32× faster. The coordinates stay within 0–7680 px, where `float` has a resolution better than 0.001 px, far below the 1/255 that changes a bilinear result by one level.
- **Implementation.**
  - `warp_f32_kernel` in `src/v2_cuda/warp_blend.cu`: H⁻¹ converted to `float` once on the host and passed in `__constant__` memory; `apply_h_f`, `bilinear_f` and `border_weight_f` in `hd_math.h`; the same three cases as V0 (both, A only, B only) and the same rounding (`to_byte`).
  - `warp_mem` (separate switch, after `warp_f32`): images stored as RGBA `uchar4` on the device so each bilinear tap is one 4-byte `__ldg` load instead of three byte loads.
- **Expected.** `warp_f32`: warp stage at least 4× faster (23.6 → ≤ 6 ms at large), end to end at large ≈ 1.5×. `warp_mem`: a further 10–30% on the warp only if ncu then shows the kernel memory- or latency-bound.
- **Risk.** A pixel exactly on B's border can switch between "valid" and "not valid" in `float`, which changes it by much more than 1 level. PSNR averages these out, but the report should count them (number of pixels with |difference| > 1).

### 3.2 RANSAC (`ransac_warp`, `refit_fast`) — owner: Đỗ Tiến Đạt

- **Bottleneck.** V1 RANSAC is 0.6–0.9× of V0, the only regression. `ransac_kernel` launches 1024 threads (4 blocks on 40 SMs) and each thread loops over all matches: occupancy 25%, SM 8.6%. `refit_kernel` is one thread: occupancy 3%, SM 1.4%, and it runs once per refit round (up to 5).
- **Idea.** (a) Give each hypothesis a warp, so the inlier scoring of 1024 × M match tests uses 32× more threads. (b) Make the refit stop being a serial chain on one GPU thread.
- **Implementation.**
  - `ransac_warp_kernel` (`ransac_warp`): one warp per hypothesis, 8 warps per block. The match coordinates (`double` x, y of both points) are loaded once per block into shared memory. Lane 0 does the degeneracy test and the 8×8 solve; the hypothesis is broadcast with `__shfl_sync`; all lanes test matches in a strided loop; a `__shfl_down_sync` reduction gives the count (`__reduce_add_sync` needs sm_80 and the T4 is sm_75); lane 0 does the same packed `atomicMax` as V1. The count is an integer, so the result is the same as V1's whatever the order.
  - Refit (`refit_fast`): first measure, with `ncu` source-level counters, where `refit_kernel` spends its time (gathering the inliers, building AᵀA, or the Jacobi sweeps). Then try, in this order:
    1. **Refit on the host** with V0's own `refit_dlt_normalized`: copy the inlier points (a few KB) to the host. It reproduces V0's H exactly, and the midterm plan (§8) already allowed this small serial step to stay on the host.
    2. If the copies cost more than they save: build AᵀA with one block and a fixed-order tree reduction (deterministic, but H may differ from V0 in its low bits, which the 0.1 px corner tolerance covers), and keep Jacobi on one thread.
- **Expected.** RANSAC stage at least as fast as V0 (≤ 4.5 ms at medium), end to end at medium ≈ 1.15×.
- **Must match.** Same best hypothesis and same inlier set as V0; synthetic corner error within 0.1 px of V0.

### 3.3 Keypoints (`harris_tiled`, `nms_tiled`, `rmax_shfl`) — owner: Đàm Tiến Đạt

- **Bottleneck.** 7–8% of V1. Sobel reads 9 values per pixel and Harris 50 (25 per gradient image) from global memory; the requested bytes are 2–5× the DRAM peak, so the L1/L2 caches absorb the re-reads but each thread still issues every load.
- **Idea.** Load a tile plus halo once into shared memory and compute Sobel, the products and the 5×5 sums from there, in one kernel.
- **Implementation.** `harris_tiled_kernel`: blurred tile + 3 px halo in shared memory; Ix, Iy computed once per tile pixel; Ix², Iy², IxIy stored in shared memory; each thread sums its window in V0's `yy`, `xx` order (bit-identical R). `nms_tiled_kernel`: R tile + 4 px halo. R<sub>max</sub>: warp-shuffle maximum, one `atomicMax` per block on the float bits (R ≥ 0 here, so the bit order is the value order).
- **Expected.** Keypoint stage 1.5–2× faster; end to end ≈ 1.03× at medium. Below the 1.05 stop rule on its own, so it is done for the report's memory-hierarchy part only after 3.1 and 3.2, and dropped if it is not 3% faster.
- **Must match.** Keypoints bit-identical.

### 3.4 Match (`match_tiled`) — owner: Tống Thanh Phúc

- **Bottleneck.** 2–5% of V1. `match_ab` and `match_ba` each read all of B (or A) per thread from global memory, the same 2000 × 2000 Hamming distances twice.
- **Idea.** Tiled all-pairs, as in tiled matrix multiplication, and both directions in one pass.
- **Implementation.** `match_tiled_kernel`: tiles of B descriptors in shared memory, the A descriptor in registers, row best/second-best in registers with V0's update rule, column best per B via `atomicMin` on `(dist << 16) | ia` (lowest index wins on equal distance). Replaces `match_ab` + `match_ba`.
- **Expected.** Match stage about 2× faster; end to end ≈ 1.02×.
- **Must match.** Matches identical.

### 3.5 Describe (`describe_warp`) — owner: Tống Thanh Phúc

- **Bottleneck.** 1–5% of V1, and only 15–28× faster than V0: at most 2000 threads per image, each looping over about 700 disc pixels and 256 tests.
- **Idea.** One warp per keypoint, so 32× more threads share the same work.
- **Implementation.** The pre-rotated pattern table read with `__ldg` as one `int4` per test (it is 120 KB, larger than the 64 KB of constant memory, and each lane reads a different test, which constant memory would serialize); moments summed per lane and combined with a **fixed-order** shuffle reduction; each lane runs 8 of the 256 tests and `__ballot_sync` assembles the words.
- **Expected.** Describe stage about 3× faster; end to end ≈ 1.03× at medium.
- **Must match.** The moment sums change order, so `m10`, `m01` can differ in their last bits and an angle at a bin edge can flip. The descriptor tolerance (≥ 99.9% identical) covers it; report the number of flipped bins.

### 3.6 Preprocess (`gray_blur_tiled`) — owner: Đàm Tiến Đạt

- **Bottleneck.** 2–3% of V1; three kernels and two full float round trips through global memory.
- **Idea.** Fuse gray + horizontal blur with a shared-memory tile, and tile the vertical blur.
- **Implementation.** `gray_blur_h_kernel`: RGB tile + 3 px halo, converted to gray once, blurred from shared memory; `blur_v_tiled_kernel`: tile + vertical halo; the 7 weights in `__constant__`.
- **Expected.** Preprocess 1.5× faster; end to end ≈ 1.01×. Kept only if it passes the 3% rule on the preprocess stage and the report states its end-to-end effect is below noise.
- **Must match.** Blur bit-identical (same tap order).

## 4. Files

```
include/
├── v2_cuda.h             # run_v2, free of CUDA types for main.cpp
└── hd_math.h             # + apply_h_f, bilinear_f, border_weight_f (float, device and host)
src/v2_cuda/
├── warp_blend.cu         # warp_f32_kernel, RGBA path
├── ransac.cu             # ransac_warp_kernel, refit_fast
├── keypoints.cu          # harris_tiled_kernel, nms_tiled_kernel, R_max by shuffle
├── match.cu              # match_tiled_kernel
├── describe.cu           # describe_warp_kernel
├── preprocess.cu         # gray_blur_h_kernel, blur_v_tiled_kernel
└── pipeline.cu           # run_v2: per stage, the V2 kernel if its option is on, else the V1 function
tests/test_cuda.cu        # + each V2 kernel against the V1 kernel and V0 on small inputs
```

Changed: `cli.cpp` (`--version 2`, `--opts`), `main.cpp`, `synth_check.cpp` (dispatch to `run_v2`), `Makefile` (new sources), `gpu_context.h` (RGBA buffers, V2 stage declarations). `--kernel-times` must work for V2 with the same CSV columns, so the profiler calls move from `v1_` names to version-neutral ones.

### 4.1 Implementation status

All ten switches of §3 are implemented and compile with `-arch=sm_75 -fmad=false`; none has been run on a T4 yet, so every "Expected" above is still a hypothesis. `tests/test_cuda.cu` runs V2 with each switch alone against V1.

| Switch | Kernel(s) | Expected against V1 |
|---|---|---|
| `warp_f32` | `warp_v2_kernel<true, *>`, H⁻¹ as `float` in `__constant__`; no FP64 instruction in its SASS | panorama PSNR ≥ 48 dB (not bit-identical, D1) |
| `warp_mem` | `rgba_kernel` (inside the warp stage) + `warp_v2_kernel<*, true>` with `__ldg` on `uchar4` | byte-identical when used without `warp_f32` |
| `ransac_warp` | `gather_points_kernel` + `ransac_warp_kernel` (8 hypotheses per block, 256-match shared tiles, `__shfl_down_sync` count) | byte-identical |
| `refit_fast` | refit loop on the host with `refit_dlt_normalized` and V0's inlier test | byte-identical |
| `harris_tiled` | `harris_tiled_kernel` (blur tile 38×14, products 36×12); Ix, Iy no longer written | bit-identical |
| `nms_tiled` | `nms_tiled_kernel` (R tile 40×16) | bit-identical |
| `rmax_shfl` | `rmax_shfl_kernel` (shuffle max, one `atomicMax` per warp) | bit-identical |
| `match_tiled` | `match_tiled_kernel` (both directions, staggered tile walk) + `filter_packed_kernel` | byte-identical |
| `describe_warp` | `describe_warp_kernel` (row moments + fixed shuffle tree, `__ballot_sync`) | descriptors ≥ 99.9% identical; deterministic |
| `gray_blur_tiled` | `gray_blur_h_kernel`, `blur_v_tiled_kernel`, weights in `__constant__` | bit-identical |

## 5. Tolerances

Unchanged from V1 (`PLAN_V1.md` §6), so V2 is held to the same bar. What each change is expected to give:

| Check | Pass if | V2 changes that can move it |
|---|---|---|
| Keypoints | 100% same position | none expected (`harris_tiled` keeps the order) |
| Descriptors | ≥ 99.9% identical | `describe_warp` (moment order) |
| Matches | ≥ 99% overlap | follows the descriptors |
| Homography | corner error ≤ 0.1 px | `refit_fast` option 2 |
| Panorama | same size, PSNR ≥ 48 dB | `warp_f32` |
| Determinism | two V2 runs byte-identical | every change; no atomics on floating-point sums |

The V2 notebook also reports, for the panorama, the number of pixels that differ from V0 by more than 1 level.

## 6. Order of work

GPU steps run on Colab only, as for V1.

| Step | Task | Done when |
|---|---|---|
| 0 | **Check the kernel profile.** In the V1 run, `--kernel-times` gave `warp_kernel` 46.7 ms while the warp stage of the timed run was 29.4 ms, and ncu reported the same 46.7 ms with its locked base clock. Record the SM clock (`nvidia-smi --query-gpu=clocks.sm`) during the profile run and find which run the profile measures | The kernel times add up to no more than the stage times of the same run, or the report explains the difference |
| 1 | `run_v2` skeleton, `--version 2`, `--opts`, `--opts none` = V1 | V2 with no option gives byte-identical dumps and times within noise of V1 |
| 2 | Ablation tooling: the V2 notebook runs V1 and V2 with each option alone, in one session, and writes `results/v2/ablation.csv` | One row per option with hypothesis, before, after, kept/dropped, reason |
| 3 | `warp_f32` (after the team agrees on D1), then `warp_mem` | Panorama tolerance passes; ablation row written |
| 4 | `ransac_warp`, then the refit measurement and `refit_fast` | Same inliers as V0; RANSAC ≤ V0 time |
| 5 | Re-assess: profile V2 with 3–4 on | Updated ranking; stop rule (APOD §3.3) applied to 6–8 |
| 6 | `harris_tiled`, `nms_tiled`, `rmax_shfl` | Keypoints bit-identical |
| 7 | `match_tiled`, `describe_warp` | Tolerances pass |
| 8 | `gray_blur_tiled`, block-shape tuning | Blur bit-identical |
| 9 | Freeze: V0, V1, V2 benchmarked in one Colab session, Nsight reports of V2 saved as V3's Assess input | Notebook Run all passes; tag the commit, keep `results_v2.zip` |

Steps 3–4 (warp, RANSAC) and steps 6–8 (stencils, match, describe) touch different files and can go in parallel by owner once step 1 is merged. Step 5 decides whether 6–8 are still worth doing as optimizations or only as the report's memory-hierarchy examples.

## 7. What the V2 notebook expects

A new `notebooks/PanOWLrama_V2_Eval.ipynb` in the same style as the V1 notebook, with the course's five parts per change:

| Section | Content |
|---|---|
| Setup | Same as V1 |
| Bottleneck | The V1 numbers of §1 (re-measured in the same session) |
| Per change | Idea and implementation (markdown and short code excerpts), then its ablation row: time before and after, stage and end to end |
| Result | Correctness of V2 against V0 (same comparison as V1 §4.1, plus the count of pixels off by more than 1), times of V0 / V1 / V2, speedup V2/V0 and V2/V1 |
| Analysis | Expected against measured speedup per change, and why; the new profile of V2, which is V3's Assess input |

## 8. Pitfalls

- **Precision creep.** Only the warp's per-pixel math goes to `float`. RANSAC stays `double`. A `float` literal or `sqrtf` slipping into a `double` path silently changes results; a `double` literal (`1.0` instead of `1.0f`) in `warp_f32_kernel` silently brings FP64 back. Check the SASS (`cuobjdump -sass | grep -c DFMA`) or ncu's FP64 counters.
- **Non-deterministic sums.** Shuffle and block reductions must combine in a fixed order. Never `atomicAdd` on a float or double that feeds a result.
- **Shared-memory halos.** Tiles must clamp their halo loads exactly like V1's clamped reads, or the border pixels change.
- **`__constant__` access pattern.** Constant memory is fast only when all lanes of a warp read the same address. The blur weights and H⁻¹ qualify. The descriptor pattern does not: it is 120 KB (over the 64 KB limit) and in `describe_warp` each lane reads a different test, so it is read with `__ldg`.
- **Measuring at large.** One 5-run mean at large is not enough to keep or drop a change (D7).
- **Changing V1.** V1 is the baseline of every V2 speedup. Fixes found in V1 while doing V2 are made in V1 first, V1 is re-benchmarked, and then V2 is measured against the new V1.
