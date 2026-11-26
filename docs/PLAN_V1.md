# V1 Implementation Plan: Basic CUDA

V1 is the Parallelize step of APOD cycle 1 ([APOD.md](APOD.md)). Every stage runs on the GPU with the most direct mapping: one thread per pixel, keypoint, descriptor, hypothesis or output pixel, global memory only, default stream. It deliberately has **no optimizations**. It has two jobs: reproduce V0 within tolerance, and be the **GPU baseline and first profile** that V2 is chosen from.

What to build is listed in [VERSIONS.md](VERSIONS.md#v1--basic-cuda). This plan adds how to build it, what must match V0, and in what order. The evaluation is [PanOWLrama_V1_Eval.ipynb](../notebooks/PanOWLrama_V1_Eval.ipynb), which runs **only on Colab**.

## 1. Where the code and the docs disagree

V1 must reproduce the **code** of V0, not its description. These points were found by reading `src/` against the docs, and V1 follows the "V1 does" column.

| # | Topic | Docs say | V0 code does | V1 does |
|---|---|---|---|---|
| 1 | Refit | One refit, then re-score (`STITCHING_METHOD.md` §6.3) | Repeats refit + re-score up to `REFIT_ROUNDS` = 5 while the inlier set grows; a round that loses inliers is rejected (`ransac.cpp`) | Same loop, driven by the host |
| 2 | Jacobi stop rule | At most 80 rotations, off-diagonal < 1e-12 (§6.3) | At most 36 × 50 rotations, tolerance 1e-15 × Frobenius norm; failure if not converged | Same as the code |
| 3 | RANSAC precision | `float` in hypothesis scoring (`PLAN_V0.md`) | `double` for the solve and for scoring | `double`. Scoring in `float` is a possible V2 change, not a V1 one |
| 4 | RANSAC samples | Uploaded once, when `GpuContext` is created (an earlier `VERSIONS.md`) | Seeded with `seed ^ n_matches`, so they depend on the match count | Generated and uploaded in stage 5, per run. `GpuContext` only allocates the buffer |

The refit also runs as V0 does: one thread looping in match order, which gives the same AᵀA as V0 in global memory only. It takes almost no time, so nothing is lost. A tree reduction is a possible V2 change if the V1 profile shows the refit matters.

## 2. Decisions

| Decision | Choice | Why |
|---|---|---|
| Compile flags | `nvcc -O3 -std=c++17 -arch=sm_75 -fmad=false -lineinfo` | `-fmad=false` stops fused multiply-add, which would change float results compared with x86 V0. `-lineinfo` is for Nsight and has no runtime cost |
| Float expressions | Same operands in the same order as V0 | No reassociation means Harris, blur and moments can match bit for bit |
| Shared math | `include/hd_math.h` with `PAN_HD` (`__host__ __device__` under nvcc, empty under g++) holds the bodies of `apply_h`, `solve_linear`, `solve_dlt_4pt`, `is_degenerate4`, `angle_to_bin` and the refit including Jacobi (taking pointers, since `std::vector` is not usable on the device). `homography_math.cpp` and `orb_pattern.cpp` call them | One copy of the logic (`AGENTS.md`), so V0 and V1 cannot drift |
| Program name | One program, `./stitch`, for every version, as the course requires. `make cuda` builds it with all versions; plain `make` builds it with g++ and V0 only | Machines without a GPU can still build and test V0. Both targets write the same file, so `make cuda` is phony and always relinks; run `make clean` before going back to plain `make`. On a g++ build, `--version 1` exits with a clear "built without CUDA, use `make cuda`" error |
| Version dispatch | `main.cpp` and `synth_check.cpp` call `run_v1` only under `#ifdef PAN_WITH_CUDA`, which `make cuda` defines | Same sources for both builds |
| Timing | `GpuTimer` (cudaEvent pair, then `cudaEventSynchronize`) around each stage | Required by the course. It shares `CpuTimer`'s `start()` / `stop()` interface |
| Small transfers | H, counts and samples are timed inside the stage that needs them. `t_h2d` and `t_d2h` count only the input images and the panorama | Keeps the CSV schema's meaning simple. State this in the report |
| Allocation | `GpuContext` allocates everything once per image size. The canvas buffer only grows | The warm-up run pays for allocation, not the timed runs |
| Failure | Same as V0: `run_v1` returns false below `MIN_INLIERS`, with debug data filled | The challenging pair must behave the same |
| Docs | Every kernel gets the `/** @brief @param @return */` block, and each `.cu` file the standard header | `AGENTS.md` |

## 3. Files

```
include/
├── cuda_utils.h          # CUDA_CHECK, GpuTimer, DeviceBuffer<T>, launch grids, kernel profiler
├── hd_math.h             # PAN_HD math shared by CPU and GPU
├── gpu_context.h         # GpuContext and the stage functions
└── v1_cuda.h             # run_v1 and the profile calls, free of CUDA types for main.cpp
src/common/gpu_context.cu # buffers, pattern table upload
src/v1_cuda/
├── preprocess.cu         # gray, blur_h, blur_v
├── keypoints.cu          # sobel, harris, nms, top-K, unpack
├── describe.cu           # describe
├── match.cu              # match_ab, match_ba, filter, compaction
├── ransac.cu             # ransac, inlier_mark, refit
├── warp_blend.cu         # warp
└── pipeline.cu           # run_v1, stage timing, debug readback, profile output
tests/test_cuda.cu        # each stage on a small input vs the V0 function
```

Changed: `Makefile` (new `cuda` target), `main.cpp`, `cli.cpp` (accept `--version 0|1`, add `--kernel-times`), `synth_check.cpp` (add `--version`), `homography_math.cpp`, `orb_pattern.cpp` (call `hd_math.h`).

## 4. Stage by stage

"Must match" is what the notebook checks against V0.

### Stage 1: Preprocess
- `gray_kernel`: 1 thread per pixel, RGB8 to float with the same `0.299f * r + 0.587f * g + 0.114f * b`.
- `blur_h_kernel`, `blur_v_kernel`: 1 thread per output pixel, 7 taps, clamped reads. The host computes the weights with V0's loop and passes them by value.
- Must match: bit for bit.

### Stage 2: Keypoints
- `sobel_kernel`: skips the 1 px frame, which stays 0.
- `harris_kernel`: 5×5 sum in V0's `yy`, `xx` order, `det - k * tr * tr`, R = 0 outside the 16 px margin.
- R<sub>max</sub>: `thrust::reduce(thrust::cuda::par, ..., 0.0f, thrust::maximum<float>())`. If R<sub>max</sub> ≤ 0, return no keypoints, as V0 does.
- `nms_kernel`: skip `R < thresh`, strict maximum in 9×9 with the lower index winning ties, then append the 64-bit key `(uint64(~bits(R)) << 32) | idx` with `atomicAdd`.
- Top-K: `thrust::sort` on the keys, keep the first 2000, then `unpack_kernel` writes each `Keypoint`. R is positive here, so ascending `~bits(R)` means descending score, and ties go to the lower index.
- Candidate capacity: surviving pixels are at least 5 px apart, so `(w/5 + 2) * (h/5 + 2)` slots are enough. Check the bound before writing, and fail loudly on overflow.
- Must match: positions, order and scores bit for bit. The append order varies per run, but the sort makes the result deterministic.

### Stage 3: Describe
- `describe_kernel`: 1 thread per keypoint. Moments in V0's `dy`, `dx` order, `atan2f`, shared `angle_to_bin`, 256 tests with the table from `GpuContext`.
- Must match: nearly all bits. `atan2f` can differ from CPU `atan2` by an ULP, which only matters at a bin edge, so a rare `angle_bin` flip is possible. The notebook reports how often.

### Stage 4: Match
- `match_ba_kernel`: 1 thread per B descriptor, best in A, scanning upward so that ties keep the lower index.
- `match_ab_kernel`: 1 thread per A descriptor, best and second best in B with `__popc`, using V0's exact update rule. On a tie, `d2 = d1`, so the ratio test rejects it.
- `filter_kernel`: `b1 >= 0`, `b2 >= 0`, `RATIO_DEN * d1 < RATIO_NUM * d2`, cross-check, one slot per A.
- `thrust::copy_if`: stable, so matches stay in ascending `ia`.
- Must match: exactly, given identical descriptors.

### Stage 5: RANSAC
1. Read back M. If M < 4, return identity with 0 inliers.
2. The host runs `generate_samples(M, RANSAC_ITERS, RANSAC_SEED)` and uploads the samples.
3. `ransac_kernel`: 1 thread per hypothesis. Skip if either side is degenerate or the solve fails, then count inliers in `double` with `e < thresh²`. Update `atomicMax` on `(count << 32) | (0xFFFFFFFF - s)`.
4. Read back the best. **Count 0 means no hypothesis wins** and H stays identity, because V0 compares with strict `>` starting from 0.
5. `inlier_mark_kernel`: 1 thread per match, writes the best hypothesis's inlier mask. The same kernel does the re-score below.
6. Refit loop on the host, up to `REFIT_ROUNDS`, while `n_inliers >= 4`:
   - `refit_kernel` (1 thread): walks the mask in match order, then does Hartley normalization, AᵀA, Jacobi and denormalization, as in `refit_dlt_normalized`.
   - `inlier_mark_kernel` on the refit H, into a second mask, with `thrust::reduce` for the count.
   - Apply V0's rule, swapping the masks when the refit is kept: failure or fewer inliers stops without keeping the result, equal keeps it and stops, more keeps it and continues.
- Must match: same best hypothesis, same inlier set. H may differ in its low-order bits from GPU `cos`, `sin`, `atan2` and `hypot`. Corner error must stay within tolerance.

### Stage 6: Warp + blend
- The host reads H and the inlier count, checks `MIN_INLIERS`, then computes the canvas and H⁻¹ with V0's functions. On failure it returns false without launching.
- `warp_kernel`: 1 thread per output pixel, in `double` like V0. Exact fetch from A, `apply_h` and manual bilinear from B, `border_weight`, round and clamp. Same three cases as V0.
- Must match: same canvas, pixels within ±1. `double` per pixel is expensive, and that is exactly what V1's profile should show.

## 5. What the notebook expects

The notebook is written against this interface. If the implementation changes it, update both.

| Item | Contract |
|---|---|
| Build | `make cuda` builds `stitch`, `synth_check` and `tests/test_cuda` |
| Run | `./stitch <left> <right> <out> --version 0\|1 [--runs N] [--pair P] [--size S] [--debug --dump-dir D]`, both versions in one binary |
| CSV | The existing schema. `device` is `CPU` for V0 and the GPU name for V1 |
| Debug | Same files as V0 (`keypoints_*.bin`, `desc_*.bin`, `matches.bin`, `H.txt`, `summary.txt`, `panorama.png`). Readback happens after the end-to-end timer stops |
| Per-kernel times | `--kernel-times FILE` does one extra run after the timed runs and writes `stage,kernel,calls,ms,read_bytes,write_bytes` for it, one row per kernel in each stage. `kernel` is the kernel's function name, or `thrust_<call>` for Thrust calls, and `stage` is one of `preprocess`, `keypoints`, `describe`, `match`, `ransac`, `warp_blend`. Each kernel is synchronized in that run only, so the timed runs are not slowed, and its times are **for profiling only**, never the benchmark |
| Synthetic | `./synth_check <image_A> <out_dir> --version N`, same CSV row as today |

`read_bytes` and `write_bytes` are what the kernel asks for, counted by formula at the launch site. For example, `blur_h` reads `w * h * 7 * 4` and writes `w * h * 4`. The APOD effective-bandwidth fallback uses them when `ncu` has no counter permission.

## 6. Tolerances (proposed)

`PREPARATION.md` leaves these to be set after V1. They live in `THRESHOLDS` in `tools/compare.py`. Tighten them once real numbers exist.

| Check | Pass if | Reason |
|---|---|---|
| Keypoints | 100% same position, per image | Integer positions from exact float math |
| Descriptors | ≥ 99.9% identical | Only `atan2f` at a bin edge can differ |
| Matches | ≥ 99% overlap | Follows from the descriptors |
| Homography | Corner error ≤ 0.1 px | From `APOD.md` §4 |
| Panorama | Same size, PSNR ≥ 48 dB | Every pixel off by exactly 1 gives 48.1 dB |
| Determinism | Two V1 runs byte-identical | From `APOD.md` §4 |

## 7. Order of work

There is no GPU on the development machine, so **every GPU step is built and run on Colab**: run `python tools/make_src_zip.py`, upload `src.zip`, then `make cuda`. Plain `make test` still checks the `hd_math.h` refactor locally, because it is g++ only.

| Step | Task | Done when |
|---|---|---|
| 1 | `hd_math.h` refactor | `make test` passes. On Colab, V0's dumps are byte-identical to before the refactor |
| 2 | `cuda_utils.h`, `gpu_context`, `make cuda`, `--version 1` dispatch, `run_v1` with transfers only | `./stitch --version 1` round-trips an image and prints a CSV row with the GPU name |
| 3 | Stage 1 + test | Blur is byte-identical to V0 on a real image |
| 4 | Stage 2 + test | Keypoints are byte-identical to V0's dump |
| 5 | Stage 3 + test | `compare.py` descriptors at tolerance |
| 6 | Stage 4 + test | Matches at tolerance |
| 7 | Stage 5 + test | Same inliers as V0; synthetic corner error within 0.1 px of V0 |
| 8 | Stage 6 + test | Panorama at tolerance |
| 9 | `--kernel-times` | `kernels.csv` has a row for every kernel |
| 10 | Run the notebook, freeze | Run all passes on a fresh Colab GPU session. Tag the commit, keep `results_v1.zip` |

Steps 3-8 can be split by stage owner once step 2 is merged, since each stage only depends on `GpuContext`.

## 8. Pitfalls

- **Optimizing too early.** Shared memory, `__constant__`, `__ldg`, fusion and streams belong to V2 and V3. V1 should read like V0, because the speedup of every later version is measured against it.
- **Timing.** Synchronize before stopping a timer, and never use CPU timers around launches.
- **Fused multiply-add.** Forgetting `-fmad=false` silently changes float results.
- **Hidden 64-bit work.** `std::` math in device code may not compile or may pick another overload. Use the C names (`fabs`, `floor`, `lround`) in `PAN_HD` code, and check that V0 still gives the same results.
- **Thrust with raw pointers.** Pass `thrust::cuda::par`, otherwise raw pointers are treated as host memory.
- **Different GPUs.** Colab may not assign a T4, and `-arch=sm_75` and the 320 GB/s peak are T4 values. Print the GPU name with every result, and run all versions in one session.
- **Failed stitches.** The challenging pair may produce no CSV rows. That is data, not an error.
