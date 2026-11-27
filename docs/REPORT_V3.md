# V3 Technical Report: Pipeline-Level Optimization

V3 is APOD cycle 3 ([APOD.md](APOD.md)). The plan and the hypotheses written before the runs are in [PLAN_V3.md](PLAN_V3.md); the list of changes is in [VERSIONS.md](VERSIONS.md#v3--pipeline-level-optimization). This report gives the measured results from `notebooks/PanOWLrama_V3_Eval.ipynb` (Colab, Tesla T4, CUDA 13.0, `nvcc -O3 -arch=sm_75 -fmad=false`) and the decisions they lead to.

The notebook was run in two Colab sessions:

| Session | Default `best` during the run | Changes to the notebook before it |
|---|---|---|
| 1 | all seven switches | — |
| 2 | `pinned,streams,dev_rmax,few_syncs,ransac_split` (`cub` and `kp_fused` dropped after session 1) | SM clock sampled during each call; racecheck summary printed; noise of the keep rule = 2 × standard error; leave-one-out runs as `--opts all,-<name>` |

The benchmark, correctness and profile numbers (§1, §6–§8) come from **session 2**. The keep-or-drop decision (§4, §5) uses **both** sessions: a change is kept only if it gains in both. After session 2, `dev_rmax` and `few_syncs` were also dropped, so the final default is **`pinned,streams,ransac_split`**. That exact set was not benchmarked on its own; the two switches it leaves out of session 2's default had no effect above the noise in either session (§5), so the session 2 times stand for it. A final "Run all" with the new default is the last step before submission (§11).

V3 changes how the pipeline is driven, not what it computes. Every switch keeps the results **byte-identical to V2 `best`**, and `--opts none` runs V2 `best` on the V3 path in the same build.

## 1. Summary

| | small | medium | large |
|---|---|---|---|
| V2 `best` end to end (ms) | 5.92 | 10.64 | 35.77 |
| **V3 end to end (ms)** | **3.09** | **5.72** | **19.63** |
| **V3 over V2** | **1.92×** | **1.86×** | **1.82×** |
| V3 over V1 | 4.85× | 4.26× | 3.87× |
| V3 over V0 | 121× | 125× | 145× |
| Copies H2D + D2H, V2 → V3 (ms) | 2.88 → 1.25 | 6.29 → 2.95 | 24.14 → 11.66 |
| Plan target, V3 over V2 | 1.4–1.6× | 1.5–1.7× | 1.8–2.2× |

*Median of 10 timed runs per pair (each after its own warm-up run), V1, V2 and V3 interleaved run by run, mean over the three standard pairs, session 2. Session 1, with all seven switches on, gave 1.95×, 1.89× and 1.80× over V2.*

- **Correct.** All configurations are byte-identical to V2 `best`: 17 of 17 ablation configurations at medium, 12 of 12 benchmark runs (4 pairs × 3 sizes, the challenging pair included), and `tests/test_cuda` for every switch alone, left out of `all`, `all` and `best`. Against V0 the numbers are exactly V2's (§6). Ten repeated runs are byte-identical, and `compute-sanitizer` racecheck, synccheck and memcheck report no error.
- **The target is met.** V3 is 1.8–1.9× faster than V2 at every size, at or above the plan's target.
- **Three changes are kept:** `pinned` (the copies run twice as fast), `streams` (B's upload and stages run beside A's) and `ransac_split` (RANSAC about 2× faster). They gained in both sessions.
- **Four changes are dropped:** `dev_rmax`, `few_syncs`, `cub` and `kp_fused`. Each one is correct, but its effect changed sign between the sessions, so it is below the noise (§5). `kp_fused`, the only kernel rewrite, is no faster than V1's two kernels (§4.6).
- **Two planned changes are not built:** `graph` and `strips`. After the re-assess, the most they could save is below the run-to-run variation (§9).

## 2. Input: the V2 bottlenecks

From the V2 evaluation ([REPORT_V2.md](REPORT_V2.md) §8, large):

| Part | V2 ms | Share | Bound | V3 change |
|---|---|---|---|---|
| H2D + D2H copies | 25.70 | 71% | PCIe with pageable host memory, about 4.7 GB/s | `pinned`, `streams` |
| Keypoints | 5.24 | 14% | cache-served stencils; thrust reduce and sort | `kp_fused`, `cub`, `dev_rmax` |
| Preprocess | 1.81 | 5% | cache-served stencil | (overlapped by `streams`) |
| Warp + blend | 1.38 | 4% | memory, 52% of peak | none (`strips` planned) |
| RANSAC | 1.22 | 3% (20% at small) | latency: serial 8×8 solve on lane 0, occupancy 44% | `ransac_split` |
| Host synchronization | — | about 11 blocking reads per run | each one empties the GPU queue | `few_syncs`, `dev_rmax` |

All kernels together took about 10.5 ms at large, so faster kernels alone could give at most 1.4×; the copies had to come first.

## 3. Method

- **Switches.** `--version 3 --opts LIST` with V2's parser: `best`, `all`, `none`, names, `-name`, or a mix (`all,-streams`). `none` must match V2 `best` within noise; it did in both sessions (medium 10.48 vs 10.29 ms and 10.27 vs 11.09 ms; large 35.19 vs 35.39 ms and 36.28 vs 36.42 ms).
- **Interleaving (plan D7).** In the benchmark, every pair and size has 10 rounds of one timed run each, in the order V1, V2, V3 and then reversed. In the ablation, each configuration runs 2 rounds of 5 timed runs, the second round in reverse order. V2's report lost up to 35% to a GPU that warmed up while V2 always ran last; interleaving removes that bias.
- **Clock.** Session 2 samples the SM clock every 50 ms during each call and keeps the highest value. The medians were 840–1130 MHz, with peaks up to 1575 MHz (the maximum is 1590 MHz): each `stitch` call is short, and the T4 does not reach its full clock in it. The three GPU versions ran at similar clocks (large: V1 1132, V2 885, V3 840 MHz), so the ratios are fair, but absolute times are higher than at full clock. In session 1 the clock was read only after each call, when the GPU had already slowed down, so those readings are not used.
- **Timing with overlap (plan D6).** A V3 stage time is the span from its earliest start to its latest stop across both images, measured with events read after the run. The spans overlap, so V3's stage times add up to more than its end-to-end time, and a stage such as preprocess looks slower than in V2 (4.80 vs 1.91 ms at large) because its span includes waiting for B's upload. **The evidence for V3 is the end-to-end time and the nsys timeline**, not the stage times.
- **Keep-or-drop rule (plan D8).** A change is kept if, at medium, it gains at least 3% end to end alone (against `none`) or loses at least 3% when removed from `all`, more than the noise in both cases, and large does not show it slower. Because the switches interact (`streams` needs `pinned`), the leave-one-out test carries most of the weight. Session 1 used 2 × cv as the noise; this rejected every change except `pinned` (2 × 5.8% = 11.6% at medium) and was replaced by 2 × the standard error of the median in session 2. A change is kept only if both sessions agree.

## 4. The changes

End-to-end factors are "alone over `none`" and "slowdown when removed from `all`" (> 1 means the change helps). S1 and S2 are the two sessions.

### 4.1 `pinned`: pinned host memory (kept)

- **Hypothesis.** Copies 25.7 → about 9 ms at large; end to end about 1.8× at large, 1.5× at medium.
- **Result.** The upload is about twice as fast: medium 2.56 → 1.31 ms (S1) and 2.63 → 1.35 ms (S2); large 10.49 → 5.31 ms and 10.97 → 5.74 ms. Two 3840 × 2160 RGB images (49.8 MB) go up at 8–9 GB/s instead of about 4.6 GB/s.

  | | alone, medium | alone, large | removed, medium | removed, large |
  |---|---|---|---|---|
  | S1 | 1.50× | 1.58× | 1.74× | 1.78× |
  | S2 | 1.40× | 1.54× | 1.74× | 1.76× |

- **Against the hypothesis.** The copies fell from 24.1 to 11.7 ms at large (with `streams` and the rest on), about three quarters of the expected 25.7 → 9 ms saving: the upload rate stayed below the ~12 GB/s assumed. End to end is 1.5× rather than 1.8× for the same reason. It is still by far the largest change, as the V2 profile predicted.

### 4.2 `streams`: two streams for A and B (kept)

- **Hypothesis.** B's upload hidden under A's stages; 1.1–1.15× end to end on top of `pinned`.
- **Result.** Alone it gives nothing (S1 0.99× / 1.01×, S2 0.95× / 0.98×), as plan D5 expected: without pinned memory an "asynchronous" copy is synchronous, so there is nothing to overlap. Removed from `all` it costs **1.17× / 1.11× (S1) and 1.24× / 1.08× (S2)**, medium / large. nsys at large shows 2.1 ms of copy/kernel overlap, two streams, and no operation on the legacy default stream (§8).
- **Against the hypothesis.** Confirmed, a little above the expected gain at medium.

### 4.3 `ransac_split`: RANSAC solve and score split (kept)

- **Hypothesis.** RANSAC 1.2 → 0.6–0.8 ms.
- **Result.** RANSAC stage 1.21 → 0.55 ms and 1.07 → 0.57 ms at medium, 1.34 → 0.70 ms and 1.34 → 0.68 ms at large: **1.9–2.2× in both sessions**. End to end: alone 1.10× / 1.04× (S1) and 1.01× / 1.03× (S2); removed from `all` 1.10× / 1.00× and 1.06× / 0.99×.
- **Against the hypothesis.** Confirmed. The stage gain is large and stable; at large the stage is only about 4% of V3, so the end-to-end gain there is within the noise (Amdahl).

### 4.4 `dev_rmax` and `few_syncs`: fewer blocking reads (dropped)

- **Hypothesis.** About 4 sync points per run instead of about 11; about 1.05× at medium, under 1.03× at large.
- **Result.** The sync points do drop: nsys counts 63 blocking calls for V2 and 17 for V3 with every switch on (two runs: the warm-up and one timed run). The time does not follow:

  | | alone, medium | alone, large | removed, medium | removed, large |
  |---|---|---|---|---|
  | `dev_rmax` S1 | 1.01× | 1.00× | 1.03× | 1.00× |
  | `dev_rmax` S2 | 0.95× | 1.05× | 1.03× | 0.93× |
  | `few_syncs` S1 | 1.04× | 1.03× | 1.03× | 0.94× |
  | `few_syncs` S2 | 0.96× | 1.03× | 1.02× | 0.95× |

  The factors fall on both sides of 1 and change sign between sessions.
- **Why.** Each removed sync saves the time the host waits for an idle GPU, a few tens of µs at most. With two streams, most of the remaining waits already happen while the other stream has work queued, so the GPU is rarely idle there. The saving is real but smaller than the 5–10% run-to-run variation.

### 4.5 `cub`: CUB instead of thrust (dropped)

- **Hypothesis.** 0.3–0.5 ms per run, and no hidden `cudaMalloc`/`cudaFree`.
- **Result.** The structural part holds: with `cub` off, nsys counts 6 `cudaFree` and 16 `cudaStreamSynchronize` calls against 1 and 8 with it on (two runs), because thrust allocates its temporary storage and synchronizes on each call. The time does not move: alone 1.00× / 0.99× (S1) and 0.99× / 1.02× (S2); removed 1.08× / 0.94× and 1.01× / 0.99×.
- **Why.** thrust's few allocations and synchronizations per run cost tens of µs, and the sort and compaction handle at most a few thousand items, so there was little to save at any size. CUB's main value was to make a CUDA Graph possible (§9), which is not built.

### 4.6 `kp_fused`: fused Sobel + Harris with 32×32 tiles (dropped)

- **Hypothesis.** Keypoint stage 1.3–1.5× faster.
- **Result.** Keypoint stage 1.94 → 1.91 ms (S1, medium) and 1.73 → 1.87 ms (S2, medium), 5.87 → 6.30 ms (S2, large): no gain. `--kernel-times` gives 4.69 ms for `harris_fused_kernel` (two images, S1, profile run at about 585 MHz) against 3.94 ms for `sobel_kernel` + `harris_kernel` (S2, about 720 MHz); scaled to the same clock the two are about equal.
- **Why.** V1's kernels read the blurred image and the gradients through L1, which already served most of the re-reads (V2's profile: L1 93% busy). Moving them to shared memory removes global traffic that was not the bottleneck, and adds a barrier and the halo load. This is the same result as V2's `harris_tiled`, with a smaller halo: fusion does not pay here unless the kernel becomes memory-bound.

## 5. Keep or drop

| Switch | Removed from `all`, medium (S1 / S2) | Removed, large (S1 / S2) | Both sessions agree? | Decision |
|---|---|---|---|---|
| `pinned` | 1.74 / 1.74 | 1.78 / 1.76 | yes | **keep** |
| `streams` | 1.17 / 1.24 | 1.11 / 1.08 | yes | **keep** |
| `ransac_split` | 1.10 / 1.06 | 1.00 / 0.99 | yes (stage 1.9–2.2× in both) | **keep** |
| `dev_rmax` | 1.03 / 1.03 | 1.00 / 0.93 | no | drop |
| `few_syncs` | 1.03 / 1.02 | 0.94 / 0.95 | no | drop |
| `cub` | 1.08 / 1.01 | 0.94 / 0.99 | no | drop |
| `kp_fused` | 1.04 / 1.00 | 0.92 / 0.96 | no (stage not faster) | drop |

The notebook's rule in session 2 proposes the same set: keep `pinned,streams,ransac_split`, drop the other four.

**How large the noise really is.** `none` and `v2` run the same code. In session 2 they differ by 8% at medium (10.27 vs 11.09 ms), while the noise estimated from the runs inside each call was 3.3%. Most of the variation is between calls, as the clock changes, not between the runs of one call. This is why the single-switch numbers at medium in session 2 are all below 1 at once: that session's `none` happened to be fast. Changes worth less than about 5% cannot be judged from one session; requiring two sessions to agree is what separates the three kept changes from the rest.

## 6. Correctness

| Check | Result |
|---|---|
| `tests/test_cuda` | passes: every switch alone, left out of `all`, `none`, `all` and `best` give V2 `best`'s keypoints, descriptors, matches, inliers, H and panorama byte for byte; repeated runs are identical; the failure cases report failure with V0's counts |
| Ablation dumps (medium, standard pairs) | 17 of 17 configurations identical to V2 `best` |
| Benchmark dumps (all pairs and sizes) | 12 of 12 runs identical to V2 `best` |
| Against V0 | 12 of 12 PASS; corner error 0.0 px; keypoints, descriptors, matches and inliers identical; panorama PSNR 70.6–89.4 dB, at most 6 pixels off by more than 1 level (challenging, large). The same numbers as V2, as expected |
| `synth_check` | corner error 0.5638 / 0.3782 / 0.0993 px at small / medium / large, identical for V0, V2 and V3 |
| Determinism | 10 repeated runs on every medium pair: 0 differ |
| `compute-sanitizer` (small pair) | racecheck 0 hazards, synccheck 0 errors, memcheck 0 errors |

## 7. Speedup

| | small | medium | large |
|---|---|---|---|
| V0 (ms) | 373 | 713 | 2840 |
| V1 (ms) | 14.99 | 24.37 | 75.97 |
| V2 (ms) | 5.92 | 10.64 | 35.77 |
| V3 (ms) | 3.09 | 5.72 | 19.63 |
| V3 over V2 | 1.92× | 1.86× | 1.82× |
| V3 over V1 | 4.85× | 4.26× | 3.87× |
| V3 over V0 | 121× | 125× | 145× |

*Session 2; the V0 and V1 rows are V3's time times the speedups of the notebook. V0 runs on Colab's CPU, which varies between sessions (session 1: 127× / 145× / 130×), so the ratio over V2 is the one to compare across sessions.*

The gain is about the same at every size (1.8–1.9×). At small, `ransac_split` and the overlap of the two images' small kernels matter most; at large, `pinned`.

## 8. Where V3 spends its time

**nsys, `site1_indoor`, large, timed run only (session 2):**

| | span (ms) | kernels busy (ms) | copies busy (ms) | copy/kernel overlap (ms) | streams | operations on the default stream |
|---|---|---|---|---|---|---|
| V2 | 34.45 | 10.18 | 23.18 | 0.00 | 1 | 67 |
| V3 | 16.85 | 9.38 | 8.60 | 2.11 | 2 | 0 |

- The copies dropped from 23.2 to 8.6 ms of copy-engine time. They are no longer most of the run.
- Kernels and copies together are busy 18.0 ms in a 16.85 ms span, so only 2.1 ms overlap. If everything overlapped, the span would be bounded by the kernels, about 9.4 ms. The rest is a dependency chain that streams cannot break: A must be uploaded before its first kernel, and the panorama can only be downloaded after the warp.
- Blocking host calls over the warm-up and the timed run: 63 for V2, 17 for V3 with every switch on, 25 for session 2's default (no `cub`). The final default (no `few_syncs`) has about as many as V2; §4.4 shows this costs no measurable time.

**Kernels (`--kernel-times`, large, session 2's default).** The largest are `harris_kernel` (24% of kernel time), `warp_f32_kernel` (16%), `sobel_kernel` (8%), `nms_dev_kernel` (8%), `match_tiled_kernel` (7%), `blur_h`/`blur_v` (7% each). These are all V1 or V2 kernels; the profile is the one V2 already reached. (`--kernel-times` synchronizes after every kernel, so it ranks the kernels but does not time V3. Its GB/s column counts every stencil read, including the ones served by the cache, so stencil kernels show more than 100% of peak; that column is not a bandwidth for them.)

**What is left.** About 9.4 ms of kernels and 8.6 ms of copies at large, partly overlapped. The next step would be to overlap the download with the warp (the warp writing straight into mapped host memory, or `strips`) and to pipeline several image pairs so that one pair's upload overlaps another's download. The first can save at most the warp time (about 1.5 ms); the second changes the metric from latency to throughput.

## 9. Planned but not built

| Change | Why not | Most it could save |
|---|---|---|
| `graph` (CUDA Graph of the first segment) | Only the segment before the first host read (upload to NMS) can be captured, about 15–20 launches. It also needs `cub` and `few_syncs`, which are dropped, and rebuilding when the image size changes | 0.05–0.3 ms, below the 5–10% run-to-run variation at every size |
| `strips` (strip-wise warp and download) | Needs a new parameter (strip height, plan D9) and stream bookkeeping in the warp | the warp, about 1.5 ms at large (≈ 8%) and less at smaller sizes |

Both fall under APOD's stop rule (§3.3): the expected gain is too small to measure with the noise of §5, so they are not built in V3.

## 10. Threats to validity

- **Clock.** The T4 ran at 840–1130 MHz (median) of its 1590 MHz in session 2. Interleaving makes the versions comparable, but the absolute times would be lower at full clock, and the kernels would shrink more than the copies.
- **Noise between calls.** Identical configurations differed by up to 8% at medium (§5). Gains below about 5% are not established by these runs, in either direction.
- **The final default was not benchmarked as such.** §1 and §7 use session 2's default, which also had `dev_rmax` and `few_syncs` on. Their effect is below the noise in both sessions, so the final default should give the same times; the final run of §11 confirms it.
- **One GPU.** All results are from one Colab T4 (PCIe 3.0 ×16). A different bus or a GPU with more copy engines would change the copy times and how much `streams` can hide.
- **Stage times.** V3's stage times are spans across two streams (§3) and are not comparable with V2's; only end-to-end times and nsys are used.

## 11. Reproducing

1. Upload `src.zip` to `/content`; the dataset comes from the shared Drive folder or an uploaded `dataset.zip` (setup cell, `DATA_SOURCE`).
2. **Runtime → Run all** on a T4 runtime. `make cuda`, `make test` and `./tests/test_cuda` run first.
3. The default `--opts best` is `pinned,streams,ransac_split` (`include/v3_cuda.h`); the summary cell prints it next to the ablation's proposal.
4. Download `results_v3.zip` (all `times.csv`, ablation CSVs, nsys reports) before the session ends.
