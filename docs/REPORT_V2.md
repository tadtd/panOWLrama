# V2 Technical Report: Kernel-Level Optimization

V2 is APOD cycle 2 ([APOD.md](APOD.md)). The plan and the hypotheses written before the runs are in [PLAN_V2.md](PLAN_V2.md); the list of changes is in [VERSIONS.md](VERSIONS.md#v2--kernel-level-optimization). This report gives the measured results from `notebooks/PanOWLrama_V2_Eval.ipynb` (Colab, Tesla T4, CUDA 13.0, `nvcc -O3 -arch=sm_75 -fmad=false`) and the decisions they lead to, including the input to V3.

The notebook was run in three Colab sessions: with all ten switches on, with a first default of four switches, and with the final default of five (`--opts best`). The benchmark, correctness, profile and V3 input (§1, §6–§9) come from the **final session**. The per-change results of §4 come from the first session's ablation; the other two sessions' ablations agree with them, and where they matter (§4.4) all three are given.

The pipeline, the launch order and the single default stream are the same as V1, so every V1 → V2 gain comes from the kernels. Each change is behind a switch (`--opts`), and `--opts none` runs V1's kernels on the same build.

## 1. Summary

| | small | medium | large |
|---|---|---|---|
| V1 end to end (ms) | 14.38 | 22.31 | 66.21 |
| **V2 end to end (ms)** | **6.41** | **11.35** | **36.36** |
| V2 over V0 | 62.3× | 63.0× | 70.7× |
| **V2 over V1** | **2.24×** | **1.97×** | **1.82×** |
| Copies H2D + D2H (% of V2) | 46% | 53% | 71% |

*Mean of 5 timed runs after 1 warm-up, over the three standard pairs, final session, default `--opts best` (`warp_f32,ransac_warp,refit_fast,match_tiled,describe_warp`). V2 runs after V0 and V1, on a hotter GPU, so the V2-over-V1 ratios are slightly understated (§7).*

- **Correct.** 12 of 12 runs (4 pairs × 3 sizes) pass every V1 limit against V0. Keypoints, descriptors, matches and inliers are identical to V0, the corner error is 0.0 px, and two runs give byte-identical dumps. `tests/test_cuda` passes.
- **Five changes are kept:** `warp_f32`, `ransac_warp`, `refit_fast`, `match_tiled` and `describe_warp`. Together they explain almost all of the gain. `ransac_warp` looked like noise when measured alone, but it matters once `refit_fast` is on (§4.4).
- **Five changes are dropped:** `warp_mem`, `harris_tiled`, `nms_tiled`, `rmax_shfl` and `gray_blur_tiled`. Each one is correct, but its gain is either below the noise or negative (§5).
- **Five switches give the same speed as ten.** In the same session, the ablation measured `all` at 11.88 ms (medium) and 36.96 ms (large), against 11.35 and 36.36 ms for the default.
- **V2 has reached its ceiling.** At large the kernels now take about 11 ms and the copies about 26 ms, so most of what remains is V3's work (§8).

## 2. Input: the V1 bottlenecks

From the V1 evaluation (`notebooks/PanOWLrama_V1_Eval.ipynb`, large):

| Stage | V1 large (ms) | Share | Bound (ncu) | V2 change |
|---|---|---|---|---|
| Warp + blend | 23.6 | 37% | Compute, FP64: SM 85%, DRAM 1.7%, occupancy 91% | `warp_f32`, `warp_mem` |
| RANSAC | 6.9 | 11% | Latency: `ransac_kernel` occupancy 25%, `refit_kernel` one thread (occupancy 3%) | `ransac_warp`, `refit_fast` |
| Keypoints | 4.6 | 7% | Cache-served stencils | `harris_tiled`, `nms_tiled`, `rmax_shfl` |
| Preprocess | 1.7 | 3% | Cache-served stencil | `gray_blur_tiled` |
| Match | 1.1 | 2% | Every distance computed twice (A→B, B→A) | `match_tiled` |
| Describe | 0.9 | 1% | Latency, at most 2000 threads per image | `describe_warp` |
| Copies | 24.1 | 38% | PCIe, pageable host memory | V3 |

**Ceiling.** The copies do not change in V2. If every kernel took no time, V2 could be at most 2.6× faster than V1 at large and 3.8× at medium. The measured 1.82× and 1.97× reach about 70% and 55% of those ceilings.

## 3. Method

- **Benchmark.** V0, V1 and V2 run on every pair at every size with `--runs 5` after one untimed warm-up run, all in the same session.
- **Ablation.** Standard pairs, medium and large, `--runs 10`. Four kinds of configuration are run:
  - `v1` and `none`, which must match each other;
  - each switch alone, compared with `none`;
  - every switch but one (`no_<name>`), compared with `all`;
  - `all`.

  The configurations are interleaved for each pair, so a slow drift of the GPU clock affects them all alike.
- **Keep-or-drop rule** (APOD §3.2, plan D7), judged at medium. A switch is kept if it passes every correctness limit, its stage is at least 3% faster, and the gain is larger than twice the run-to-run variation (cv) of that stage in `none`.
- **Correctness limits** (unchanged from V1). Keypoints 100% at the same position; descriptors ≥ 99.9% identical; matches ≥ 99% overlap; corner error ≤ 0.1 px; panorama the same size with PSNR ≥ 48 dB. The notebook also counts the panorama pixels that are off by more than 1 level.

**Measurement noise.** The T4 on Colab ran with its SM clock at 300–795 MHz, against a maximum of 1590 MHz. In the first session, the per-stage cv in `none` was 7–20% at medium and 5–22% at large (3–11% at medium in the final session). `none` and `v1`, which run the same kernels, differed by 16% at medium (24.59 against 21.21 ms). Two consequences follow:
- The single-switch **end-to-end** speedups at medium are biased upwards by the slow `none` baseline. For example, `gray_blur_tiled` shows 1.26× end to end from a stage that saves 0.05 ms. The decisions therefore use **stage** times.
- "Within noise" means the gain is not proven, not that it is zero.

## 4. The changes

Each change is given in the course's five parts. Times are stage times in ms, `none` → switch alone; "e2e" is end to end.

### 4.1 Warp + blend: `warp_f32` (kept)

- **Bottleneck.** `warp_kernel` is FP64-bound, and the T4 runs FP64 at 1/32 of the FP32 rate.
- **Idea.** Do the per-pixel math (inverse mapping, bilinear weights, feather weights, blend) in `float`. Canvas coordinates stay below 7680 px, where `float` resolves better than 0.001 px. That is far below the 1/255 needed to change a bilinear result by one level.
- **Implementation.** `warp_v2_kernel<F32=true, *>` in `src/v2_cuda/warp_blend.cu` keeps V0's three cases (both images, A only, B only). It uses the `float` helpers `apply_h_f`, `bilinear_f` and `border_weight_f` from `include/hd_math.h`. H⁻¹ is converted to `float` once on the host and read from `__constant__` memory, since every thread reads the same address. The canvas, H and H⁻¹ stay `double` on the host. The SASS has no FP64 instruction.
- **Result.**

  | | stage before → after | stage speedup | e2e speedup | removing it from `all` |
  |---|---|---|---|---|
  | medium | 8.43 → 0.36 | **23.7×** | 1.63× | 1.72× slower |
  | large | 20.34 → 1.38 | **14.8×** | 1.33× | 1.56× slower |

  The panorama is not bit-identical (decision D1). Against V0, the lowest PSNR is 70.6 dB (the limit is 48 dB), and at most 6 pixels per panorama are off by more than 1 level. These are pixels on B's border that switch between valid and invalid in `float`.
- **Analysis.** The plan expected at least 4× on the stage and about 1.5× end to end at large. The measured gain is far larger because removing FP64 changes the bound itself, not just the efficiency. The kernel went from 85% SM on FP64 to a memory-bound gather (78% of peak bandwidth with `warp_mem`). The end-to-end gain is capped by Amdahl: the stage was 37% of V1. **The team still has to confirm D1**, since this is the only change that is not bit-identical.

### 4.2 Warp + blend: `warp_mem` (dropped)

- **Bottleneck.** After `warp_f32`, the warp is a memory-bound gather of 3-byte pixels.
- **Idea.** Store both images as `uchar4` so each bilinear tap is one 4-byte `__ldg` load.
- **Implementation.** `rgba_kernel` converts A and B inside the warp stage, then `warp_v2_kernel<*, RGBA=true>` runs.
- **Result.** Medium 8.43 → 6.30 (1.34×, cv 20%, so within noise). Large 20.34 → 19.83 (1.03×). Removing it from `all` costs 1.02–1.06×.
- **Analysis.** Alone, on top of the FP64 kernel, it cannot help, because that kernel is compute-bound. With `warp_f32`, the kernel is memory-bound, but the two `rgba_kernel` launches read 3 bytes and write 4 bytes for every pixel of both inputs. That costs about 0.5–0.6 ms at large, roughly what the faster taps save. Each tap also reads 33% more bytes. To have a chance, the conversion would need to happen where the RGB data is already read (upload or preprocess).

### 4.3 RANSAC: `refit_fast` (kept)

- **Bottleneck.** V1's `refit_kernel` runs on one GPU thread (occupancy 3%) and needs a device→host read per round, for up to 5 rounds.
- **Idea.** V0's own refit on the host is exact, and it only needs the match coordinates, a few KB.
- **Implementation.** `refit_host` in `src/v2_cuda/ransac.cu`. `gather_points_kernel` writes the coordinates as four `double` planes, which are read back once. The refit loop then runs on the CPU with `refit_dlt_normalized` and V0's inlier test, and the final mask is copied to the device.
- **Result.**

  | | stage before → after | stage speedup | removing it from `all` |
  |---|---|---|---|
  | medium | 5.24 → 2.17 | **2.42×** | 1.41× slower |
  | large | 6.23 → 1.53 | **4.08×** | 1.13× slower |

  H is **bit-identical to V0**: the PSNR against V0 is infinite. V1's device refit, by contrast, differs from V0 in the last bits, because CUDA's `hypot`, `atan2`, `cos` and `sin` are not rounded like glibc's. `tests/test_cuda` therefore checks this switch against V0's H, and against V1's H within 0.1 px.
- **Analysis.** The refit was the larger part of V1's RANSAC stage. Moving 5 dependent rounds of serial FP64 work from one slow GPU thread to a fast CPU core is the right mapping for a serial task. With this change, RANSAC is about 4× faster than V0, where V1 was 0.6× of V0.

### 4.4 RANSAC: `ransac_warp` (kept, together with `refit_fast`)

- **Bottleneck.** `ransac_kernel` uses one thread per hypothesis: 1024 threads on 40 SMs.
- **Idea.** One warp per hypothesis, so the 1024 × M inlier tests use 32× more threads.
- **Implementation.** `ransac_warp_kernel` handles 8 hypotheses per block, with matches loaded in shared-memory tiles of 256. Lane 0 runs the degeneracy test and the 8×8 `double` solve, and `__shfl_sync` broadcasts H. Each lane tests every 32nd match, a `__shfl_down_sync` tree sums the counts, and the winner is chosen with V1's packed `atomicMax`.
- **Result.** Medium 5.24 → 4.02 (1.30×, cv 17%, so within noise). Large 6.23 → 6.05 (1.03×). ncu (large): SM 66%, DRAM 14%, **occupancy 44%**.
- **Analysis.**
  1. The serial part is unchanged. The solve still runs on one lane in FP64, now with 31 idle lanes beside it.
  2. 1024 / 8 = 128 blocks on 40 SMs gives low occupancy and a tail.
  3. With 50–1000 matches, each lane tests only 2–30 points, so the parallel part was short to begin with.
  4. Inside the stage, the refit dominated, and `refit_fast` already removes it.

  **Why it is kept anyway.** Points 1–3 make the kernel far from its peak, but point 4 is what made it look like noise. Measured against `none`, its 1 ms gain sits next to V1's refit (about 3 ms) inside a stage whose cv is 17–22%. With `refit_fast` on, V1's `ransac_kernel` becomes the largest part of the stage and the largest kernel of the whole run (4.81 ms at large, 29% of kernel time; ncu occupancy 25%, SM 8.6%, in the session whose default had no `ransac_warp`). The three sessions agree:

  | | small | medium | large |
  |---|---|---|---|
  | RANSAC stage, V2 without `ransac_warp` (ms; 4-switch default) | 2.48 | 2.53 | 2.67 |
  | RANSAC stage, V2 with `ransac_warp` (ms; final default) | 1.30 | 1.35 | 1.22 |
  | Slowdown when only `ransac_warp` is removed from `all` (three sessions) | — | 1.04–1.18× | 1.00–1.05× |

  The single-switch rule (§3) misses interactions between two switches of the same stage, so for such pairs the every-switch-but-one run decides. A redesign could have each lane solve its own hypothesis (32 per warp), then have the warp score them one after another.

### 4.5 Match: `match_tiled` (kept)

- **Bottleneck.** `match_ab` and `match_ba` compute the same 2000 × 2000 Hamming distances twice, reading the other image's descriptors from global memory.
- **Idea.** A tiled all-pairs kernel, as in tiled matrix multiplication, covering both directions in one pass.
- **Implementation.** `match_tiled_kernel` keeps tiles of B descriptors in shared memory and the A descriptor in registers. The row best and second best stay in registers with V0's update rule. The column best per B uses `atomicMin` on `(dist << 16) | ia`, so the lowest index wins ties. `filter_packed_kernel` then applies the ratio test and the cross-check.
- **Result.** Medium 1.23 → 0.47 (**2.60×**). Large 0.95 → 0.40 (2.37×). Matches are identical.
- **Analysis.** As expected (about 2×). Half of the distances disappear, and the other half are read from shared memory. The stage is only 2% of the total, so its end-to-end effect is small.

### 4.6 Describe: `describe_warp` (kept)

- **Bottleneck.** At most 2000 threads per image, each looping over about 700 disc pixels and 256 tests.
- **Idea.** One warp per keypoint.
- **Implementation.** `describe_warp_kernel`. Row moments are combined with a fixed-order shuffle tree, so the result is deterministic. Each lane runs 8 of the 256 tests, reading the pre-rotated pattern with `__ldg` as one `int4` per test (the 120 KB table is too large for constant memory), and `__ballot_sync` assembles the descriptor words.
- **Result.** Medium 1.18 → 0.20 (**5.77×**). Large 0.82 → 0.19 (4.36×). Descriptors are 100% identical to V0 on every pair: no orientation bin flipped.
- **Analysis.** Better than expected (about 3×), because the V1 kernel was latency-bound with too few threads. Like match, the stage is small (about 1%).

### 4.7 Keypoints: `harris_tiled`, `nms_tiled`, `rmax_shfl` (all dropped)

| Switch | medium | large | ncu / note |
|---|---|---|---|
| `harris_tiled` | 1.93 → 2.12 (**0.91×**) | 4.37 → 4.75 (0.92×) | SM 83%, **L1 93%**, DRAM 11%, occupancy 97% |
| `nms_tiled` | 1.93 → 1.47 (1.31×, cv 13%) | 4.37 → 4.17 (1.05×) | DRAM 36% of peak |
| `rmax_shfl` | 1.93 → 1.77 (1.09×) | 4.37 → 4.28 (1.02×) | 57% of peak bandwidth |

- **`harris_tiled` is slower than V1.** The kernel is bound by L1/shared memory and compute, not DRAM. Tiling does not remove the traffic that matters, because V1's re-reads were already served by the caches (that was the V1 finding). Meanwhile the tile adds work:
  - with 32×8 blocks, the blurred tile is 38×14 (2.1× the outputs) and Sobel runs on 36×12 positions (69% redundant);
  - every pixel makes 75 shared-memory reads for its 5×5 window;
  - the load loops divide by 38 and 36, and there are two `__syncthreads`.

  Taller blocks (32×16 or 32×32), separable 5 + 5 window sums, or a sliding window in registers would address this.
- **`nms_tiled`.** V1's `nms_kernel` returns after one read for almost every pixel, because few pixels pass the threshold. The tiled kernel makes every block load a 40×16 tile and wait at a barrier, even when none of its pixels pass.
- **`rmax_shfl`.** `thrust::reduce` is already close to the bandwidth bound. The memset, launch and blocking read-back are still there, and the per-warp `atomicMax` makes 8192 atomics on one address. The best possible gain is about 0.1 ms per image.

### 4.8 Preprocess: `gray_blur_tiled` (dropped)

- **Idea and implementation.** `gray_blur_h_kernel` converts an RGB tile (with a 3 px halo) to gray in shared memory and blurs it horizontally. `blur_v_tiled_kernel` blurs vertically from a tile with halo above and below. The weights are in `__constant__`.
- **Result.** Medium 0.50 → 0.45 (1.13×, cv 7%, so within noise). Large 1.68 → 1.53 (1.10×). ncu for `gray_blur_h_kernel`: SM 48%, DRAM 32%, occupancy 90%, so it is latency-bound.
- **Analysis.**
  - The fusion only removes one float round trip.
  - The RGB input is read as three separate bytes with a stride of 3.
  - The vertical tile loads 14 rows for 8 output rows, while V1's vertical neighbours were already in cache.
  - The stage is about 5% of V2, so 0.15 ms is invisible end to end.

## 5. Keep or drop

| Switch | Stage speedup (medium / large) | Kept | Reason |
|---|---|---|---|
| `warp_f32` | 23.7× / 14.8× | **yes** (pending D1) | removes FP64 from the hottest kernel |
| `refit_fast` | 2.42× / 4.08× | **yes** | serial refit on the CPU, exact (bit-identical to V0) |
| `match_tiled` | 2.60× / 2.37× | **yes** | half the distances, shared-memory tiles |
| `describe_warp` | 5.77× / 4.36× | **yes** | 32× more threads per keypoint |
| `ransac_warp` | 1.30× / 1.03× alone; RANSAC stage 1.9–2.2× with `refit_fast` | **yes** | hidden by V1's refit when alone; removing it from `all` costs up to 18% |
| `warp_mem` | 1.34× / 1.03× | no | within noise; RGBA conversion costs about what it saves |
| `nms_tiled` | 1.31× / 1.05× | no | within noise; V1 already exits early |
| `rmax_shfl` | 1.09× / 1.02× | no | within noise; Thrust already near the bound |
| `gray_blur_tiled` | 1.13× / 1.10× | no | within noise; stage is 5% of the time |
| `harris_tiled` | 0.91× / 0.92× | no | slower: halo overhead, L1 at 93% |

**Final configuration.** V2 is the kept set: `warp_f32`, `ransac_warp`, `refit_fast`, `match_tiled` and `describe_warp`. This set is the default (`--opts best`); `--opts all` still turns all ten switches on for the ablation. The three sessions, as V2 over V1 (small / medium / large):

| Configuration | V2 over V1 | RANSAC stage (ms) |
|---|---|---|
| `all` (ten switches) | 2.35× / 2.12× / 1.88× | 1.32 / 1.11 / 1.18 |
| First default, without `ransac_warp` | 2.34× / 2.00× / 1.69× | 2.48 / 2.53 / 2.67 |
| **Final default `best` (five switches)** | **2.24× / 1.97× / 1.82×** | **1.30 / 1.35 / 1.22** |

The sessions differ by up to 16% even for V1 (medium: 22.09, 25.68 and 22.31 ms), so ratios across sessions are only indicative. Within the final session, `best` (11.35 / 36.36 ms) is as fast as `all` (11.88 / 36.96 ms in the ablation) with half the switches. The first default lost about 1.3 ms in RANSAC, which is how the interaction of §4.4 was found.

## 6. Correctness

| Check | Result |
|---|---|
| `tests/test_cuda` | passed (144 checks): each switch alone and in combination against V1, `refit_fast` against V0, the `best` set, failure cases |
| Stage-by-stage against V0 (12 runs) | 12 PASS. Keypoints, angle bins, descriptors, matches: 100%. Inliers equal to V0. Corner error 0.0 px |
| Panorama against V0 | PSNR 70.6–89.4 dB. Pixels off by more than 1 level: 0–6 per panorama (`warp_f32` at B's border) |
| Every ablation configuration (medium) | 23 of 23 pass. Configurations without `warp_f32` are bit-identical to V0 (PSNR ∞) or within V1's 119.8 dB |
| Synthetic pair (`synth_check`) | V2 equal to V0 and V1: 0.564 / 0.378 / 0.099 px corner error at small / medium / large |
| Determinism | Two V2 runs byte-identical on all 4 medium pairs |

## 7. Speedup by stage

Final session, default `best`, mean ms over the standard pairs at large.

| Stage | V1 large | V2 large | V2 over V1 | V2 over V0 | V2 over V1 (small / medium) |
|---|---|---|---|---|---|
| Preprocess | 1.78 | 1.81 | 0.98× | 151× | 0.93× / 0.88× |
| Keypoints | 4.96 | 5.24 | 0.95× | 203× | 0.89× / 0.80× |
| Describe | 0.98 | 0.24 | 4.0× | 105× | 4.9× / 3.9× |
| Match | 1.19 | 0.58 | 2.0× | 382× | 1.9× / 1.6× |
| RANSAC | 7.77 | 1.22 | 6.4× | 3.5× | 4.2× / 3.5× |
| Warp + blend | 24.21 | 1.38 | 17.5× | 710× | 16.7× / 16.3× |
| H2D + D2H | 25.20 | 25.70 | 0.98× | — | — |
| **End to end** | **66.21** | **36.36** | **1.82×** | **70.7×** | **2.24× / 1.97×** |

RANSAC is the stage with the smallest gain over V0 (3.5×), because it is small, serial FP64 work.

**Preprocess and keypoints look slower than V1, but because of the measurement order.** With `best`, V2's preprocess and keypoint stages run **exactly V1's code**, and still measure 2.05 against 1.65 ms (keypoints, medium) and 5.24 against 4.96 ms (large); in the session of the first default, 6.38 against 4.71 ms. The benchmark runs V0 on every pair, then V1, then V2, so V2 always runs last on a hot GPU (70–72 °C, SM clock 300–795 MHz). The ablation, which interleaves configurations, shows no such gap. The V2-over-V1 speedups of this table and of §1 are therefore slightly understated; interleaving V1 and V2 per pair in the benchmark would remove the bias.

## 8. Where V2 spends its time (Assess input of V3)

**Share of V2 end to end (%):**

| | preprocess | keypoints | describe | match | RANSAC | warp | H2D | D2H |
|---|---|---|---|---|---|---|---|---|
| small | 3.7 | 15.4 | 3.2 | 7.0 | 20.2 | 3.0 | 20.0 | 26.2 |
| medium | 4.7 | 18.1 | 2.4 | 5.6 | 11.9 | 3.9 | 23.3 | 29.5 |
| large | 5.0 | 14.4 | 0.7 | 1.6 | 3.4 | 3.8 | 31.5 | 39.2 |

**Kernels at large** (site1_indoor, `--kernel-times`, default `best`):

| Kernel | ms | % of kernel time | Bound |
|---|---|---|---|
| `harris_kernel` (V1) | 2.99 | 23% | cache-served stencil (requested bytes 3.5× the DRAM peak) |
| `warp_v2_kernel` (float) | 2.02 | 16% | memory (52% of peak) |
| `ransac_warp_kernel` | 1.59 | 12% | latency: occupancy 44%, SM 66%, DRAM 14% (ncu) |
| `nms_kernel` (V1) | 0.98 | 8% | latency (early exit for most pixels) |
| `sobel_kernel` (V1) | 0.93 | 7% | cache-served stencil |
| `match_tiled_kernel` | 0.88 | 7% | latency: occupancy 25%, L1 57%, DRAM 0.1% (ncu) |
| `blur_h_kernel` + `blur_v_kernel` (V1) | 1.65 | 13% | cache-served stencil |
| `gray_kernel` (V1) | 0.70 | 5% | memory (52% of peak) |
| `thrust_reduce` + `thrust_sort` | 0.78 | 6% | launch and temporary allocation |
| `describe_warp_kernel` | 0.39 | 3% | memory (32% of peak) |

These kernel times come from a profile run that synchronizes after each kernel. Their sum is 1.1–1.8× the stage times of the same process, and the SM clock during that run was 585–765 MHz. They rank the kernels correctly but overstate the absolute times.

**Copies (nsys, large, 2 runs).** 11 H2D copies (99.7 MB, 21.1 ms) and 24 D2H copies (113.5 MB, 24.6 ms). Per run, that is about 50 MB up and 57 MB down at only about 4.7 GB/s, because the host memory is pageable. Most D2H copies are tiny blocking reads (median 1.9 µs): candidate counts, R<sub>max</sub>, the best hypothesis and the match coordinates. Each one also stops the CPU until the GPU catches up.

**Conclusion.** At large, the copies (25.7 ms, 71%) are more than twice all the kernels together (about 10.7 ms). No further kernel work in V2 can move the end-to-end time much: even kernels that took no time would give only 1.4× at large. By the APOD stop rule (§3.3), the cycle stops here.

## 9. Decisions for V3

| Target | Bound found | Planned change | Expected effect |
|---|---|---|---|
| H2D + D2H copies (71% at large) | PCIe with pageable memory, about 4.7 GB/s | **Pinned host memory** (`cudaHostAlloc`) and `cudaMemcpyAsync` | About 12 GB/s on the T4: copies 25.7 → about 9 ms at large, end to end about 1.8× |
| Copies against compute | Serial: everything waits for the full upload, and the download waits for the full warp | **Two streams** (A and B upload and stages 1–3 overlap); **strip-wise warp + download** | Hides most kernel time under the copies; the floor becomes max(copies, compute) |
| Blocking small reads (about 11 per run, besides the panorama) | Host synchronization per stage | Keep counts on the device, size launches from device values, **CUDA Graph** for stages 1–5 | Removes CPU–GPU round trips; mostly helps at small and medium |
| `sobel_kernel` + `harris_kernel` (30% of kernel time) | Cache-served stencils; the 32×8 `harris_tiled` lost (L1 93%, halo overhead) | Fuse blur → Sobel → Harris with taller tiles (32×16 or 32×32), separable window sums or a register sliding window | Keypoint stage about 1.3× |
| `thrust_sort`, `thrust_copy_if` | Temporary allocation per call | **CUB** with a preallocated temp buffer, `cub::DeviceSelect` for compaction | Small; removes hidden `cudaMalloc` calls from timed regions |
| RGBA conversion | Extra pass over both inputs | Convert during upload or preprocess (if `warp_mem` is retried) | Small |
| `ransac_warp_kernel` (12% of kernel time; RANSAC 1.2–1.35 ms) | Latency: occupancy 44%, serial solve on lane 0 | Lane-per-hypothesis solve + warp scoring | RANSAC about 2× faster; about 10% end to end at small |
| `match_tiled_kernel` (7%) | Latency: occupancy 25% | More, smaller blocks | Small |

`refit_fast` stays on the host. Item 8 of [VERSIONS.md](VERSIONS.md#v3--pipeline-level-optimization), which moves the refit rounds back to the device, is no longer needed: the host refit is exact and costs one small read. Only the canvas-size computation is left to move.

## 10. Threats to validity

- **Clock and noise.** The SM clock was 300–795 MHz instead of 1590 MHz, and the per-stage cv was up to 22%. Kept changes have stage gains of 2–24×, far above the noise. Dropped changes may hide gains of 10–25%. Re-measuring them with more runs, minimum or median times, and a clock check before each configuration would settle this.
- **Sessions.** Three Colab sessions were needed (§5), and V1 itself varies by up to 16% between them (up to 20% at small). Only numbers from the same session are compared directly.
- **Benchmark order.** V0, V1 and V2 run one after another, so V2 runs on the hottest GPU and identical code measures up to 35% slower in V2 (§7). Kept changes are far above this, but the end-to-end V2-over-V1 ratio is understated.
- **Single-switch rule.** Judging each switch only against `none` missed the `ransac_warp` + `refit_fast` interaction (§4.4). The every-switch-but-one runs caught it.
- **Kernel-time profile.** The profile synchronizes after each kernel and ran at a low clock, so it is used for ranking, not for absolute times.
- **D1 not yet agreed.** If the team rejects `warp_f32`, the warp stays FP64-bound and V2 falls to about 1.2–1.3× over V1 at large.

## 11. Reproducing

Upload `src.zip` and `dataset.zip` to Colab (T4 runtime), then **Run all** in `notebooks/PanOWLrama_V2_Eval.ipynb`. The result files are saved in `results_v2.zip`: `times.csv` of V0, V1 and V2, `ablation*.csv`, `compare.csv`, the speedup CSVs and the profiles.
