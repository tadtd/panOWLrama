# V3 Implementation Plan: Pipeline-Level Optimization

V3 is APOD cycle 3 ([APOD.md](APOD.md)). Its Assess input is the V2 evaluation ([REPORT_V2.md](REPORT_V2.md) §8–9, `notebooks/PanOWLrama_V2_Eval.ipynb`). Its main step is **Optimize (pipeline)**. The kernels stay as in V2 `best`, except two where the V2 profile points at a clear fix. V3 changes how the pipeline runs: host memory, transfers, streams, synchronization and launches. Most of the V2 → V3 speedup should therefore come from the copies and the host–device round trips, not from the arithmetic.

What to build is listed in [VERSIONS.md](VERSIONS.md#v3--pipeline-level-optimization). This plan reorders that list using the V2 evidence, drops one item and changes two others (§9). It also says how each change is built and checked, and in what order the work is done. As in V2, each change is written in the course's five parts (bottleneck, idea, implementation, result, analysis). Result and analysis are filled in after the runs.

## 1. What the V2 Assess step found

Tesla T4, final V2 session, default `--opts best`, mean of the standard pairs.

| | small | medium | large |
|---|---|---|---|
| V2 end to end (ms) | 6.41 | 11.35 | 36.36 |
| Speedup over V0 / over V1 | 62× / 2.24× | 63× / 1.97× | 71× / 1.82× |
| Copies H2D + D2H (% of V2) | 46% | 53% | 71% |
| Sum of the stage times (ms) | ≈ 3.4 | ≈ 5.3 | ≈ 10.5 |

| Stage (large) | V2 ms | Share | Bound |
|---|---|---|---|
| H2D + D2H | 25.70 | 71% | **PCIe with pageable host memory, about 4.7 GB/s** (nsys: about 50 MB up and 57 MB down per run) |
| Keypoints | 5.24 | 14% | V1's code: cache-served stencils (`harris_kernel` 23% and `sobel_kernel` 7% of kernel time); `thrust_reduce` + `thrust_sort` 6% |
| Preprocess | 1.81 | 5% | V1's code, cache-served stencil |
| Warp + blend | 1.38 | 4% | memory (52% of peak) |
| RANSAC | 1.22 | 3% (20% at small) | latency: `ransac_warp_kernel` occupancy 44%, serial 8×8 solve on lane 0 |
| Match | 0.58 | 2% | latency, occupancy 25% |
| Describe | 0.24 | 1% | memory |

Besides the input images and the panorama, nsys counts **about 11 small blocking copies per run**. Most of them are D2H reads with a median of 1.9 µs: R<sub>max</sub> and the candidate count of each image, the match count, the best hypothesis, the match coordinates for the host refit, and the canvas size inputs. There are also small pageable uploads (the RANSAC samples, the inlier mask) and `cudaMemcpyToSymbol` calls. Each of them stops the host until the GPU is idle, so nothing can overlap across them.

**Ceiling of V2, and why V3 is a different kind of work.** The kernels take about 10.5 ms at large, so even infinitely fast kernels would make V2 only 1.4× faster at large. The copies cannot shrink without changing the host side. That is V3's job.

**Ceiling of V3.** If the copies ran at the T4's pinned rate (about 12 GB/s, to be measured in step 0) and nothing overlapped, large would be about 4.2 (up) + 10.5 (kernels) + 4.8 (down) ≈ 19.5 ms. With B's upload, A's stages and the download overlapped, the floor is max(copies, kernels) plus the parts that cannot overlap, about 12–14 ms.

## 2. Decisions

| Decision | Choice | Why |
|---|---|---|
| **D1. Correctness target** | **V3 is byte-identical to V2 `best`**: same keypoints, descriptors, matches, H, inlier mask and panorama, for every switch on its own and for every combination | Pinned memory, streams, fewer reads and Graphs do not change any arithmetic. The two kernel changes (§3.5, §3.6) keep V2's summation order and solve code. So V3 needs no new tolerance and no new D1-style decision |
| **D2. How the host memory is pinned (needs team agreement before step 2)** | `cudaHostRegister` on the existing `Image::data` buffers of A, B and the output panorama, the first time `run_v3` sees them. A small registry remembers (pointer, size); `v3_release_host()` unregisters everything and is called by `main` and `synth_check` before the images are freed | Copying into a pinned staging buffer costs a host `memcpy` of about 50 MB per run, which would cancel most of the gain. Changing `Image` to a pinned allocator would touch V0 and every tool. Registration happens in the untimed warm-up run, like the `cudaMalloc` calls of `GpuContext`. The report states its one-off cost |
| D3. Code layout | `src/v3_cuda/` has its own host-side stage functions, which launch **the V1 and V2 kernels themselves** (declared in `gpu_context.h`) on V3's streams. Only the warp reuses a whole V2 stage function: `v2_warp_blend` gained a stream parameter (default 0, the default stream for V2), and V3 passes its own stream of A (`stream[0]`, not the default stream), so no V3 work runs on the default stream. Logic that V2 and V3 both need moved to shared places: `is_inlier_pt` to `hd_math.h`, the NMS test to `nms_candidate()` and the match filter to `MatchAccepted` in `gpu_context.h`, the host refit to `refit_on_host()`, the `--opts` parser to `parse_switch_list()` in `cli.cpp` | One copy of shared logic (`AGENTS.md`). The V3 host code differs from V2's exactly in what V3 changes (streams, async copies, sync points, CUB), so sharing the kernels, not the host functions, leaves V1 and V2 untouched apart from those moves |
| D4. Switches | `--version 3 --opts LIST`, with the same parser as V2. The names are `pinned`, `streams`, `dev_rmax`, `few_syncs`, `cub`, `kp_fused`, `ransac_split`, `graph` and `strips`. `none` runs V2 `best` on the V3 path. `all` turns every switch on. `best` (the default) is set after the ablation | Same method as V2 (APOD §3.1), so before and after run on the same build |
| D5. Switch dependencies | Every combination is accepted and gives the same results. Some switches only pay off together: `streams` hides less without `pinned`, because async copies from pageable memory are synchronous. `graph` (not built yet) would need `dev_rmax`, `few_syncs` and `cub`, because a capture cannot contain a host read or a `cudaMalloc` | Rejecting combinations would break the leave-one-out runs of D8. The ablation reads the interactions from those runs instead |
| **D6. Timing with overlap** | The CSV schema does not change. `t_end_to_end` uses one event pair on the main stream, with no synchronization in between. Each stage records an event pair on the stream where it runs. Its time is read after the run ends, from the earliest start to the latest stop across both streams. `t_h2d` and `t_d2h` are measured the same way | `GpuTimer::stop()` synchronizes, and it would serialize the streams that V3 adds. With overlap, the stage times can add up to more than the end-to-end time. The report says so and uses **end to end plus the nsys timeline** as the evidence, not the sum of the stages |
| D7. Benchmark order | **V2 and V3 are interleaved per pair and per run** (V2, V3, V3, V2, …) in one Colab session. The SM clock is recorded with every row. Keep or drop uses the median of 10 runs | The V2 run lost up to 35% to a hot GPU because it always ran last (REPORT_V2 §7). V1 also varies by up to 16% between sessions |
| D8. Where changes are judged | Keep or drop needs ≥ 3% on **end to end** and more than 2× the cv, at medium, confirmed at large. **Leave-one-out runs (`no_<name>` against `all`) are always part of the ablation** | The single-switch rule almost dropped `ransac_warp` in V2. In V3 the switches interact even more, because overlap only pays off once the copies are fast |
| D9. Parameters | No parameter changes. The strip height of §3.8 is a new constant in `params.h`, added only if `strips` is implemented, and agreed with the team first | `AGENTS.md`: ask before changing a parameter |

## 3. The changes

They are listed in priority order. "Expected" is the hypothesis written into `results/v3/ablation.csv` **before** the change is measured. Owners are proposed and confirmed by the team.

### 3.1 Pinned host memory (`pinned`) — owner (proposed): Đỗ Tiến Đạt

- **Bottleneck.** 71% of V2 at large, 53% at medium. The copies run at about 4.7 GB/s because the driver first copies pageable memory into its own pinned buffer and then sends it over PCIe.
- **Idea.** Pin the input images and the panorama buffer (D2), so the DMA engine reads and writes them directly. Replace every `cudaMemcpy` of the pipeline with `cudaMemcpyAsync` on the stage's stream.
- **Implementation.**
  - `v3_pin_host(const void *p, size_t bytes)` and `v3_release_host()` in `src/v3_cuda/pipeline.cu`, which register each buffer once.
  - `GpuImage::upload` gets a stream and an async variant.
  - The panorama download uses `cudaMemcpyAsync` followed by one `cudaStreamSynchronize` at the end of the run.
  - The small fixed buffers (sample indices, inlier mask, best hypothesis, the counts of §3.3) move to one pinned "host mailbox" struct in `GpuContext`, allocated once with `cudaHostAlloc`.
- **Expected.** Copies about 25.7 → about 9 ms at large, about 6.0 → about 2.2 ms at medium. End to end about **1.8×** at large and about 1.5× at medium.
- **Risk.** If the output `Image` is reallocated (a new size), its registration is stale. `run_v3` re-registers when the pointer or size changes, and unregisters the old range first.

### 3.2 Two streams for A and B (`streams`) — owner (proposed): Đỗ Tiến Đạt

- **Bottleneck.** Everything is serial: A's stage 1 waits for B's upload, and B's stage 1 waits for A's stage 3.
- **Idea.** Stream `sA` uploads A and runs its stages 1–3, while stream `sB` does the same for B. An event recorded on `sB` after B's describe is waited on by `sA` before matching. Stages 4–6 run on `sA`.
- **Implementation.**
  - `GpuContext` gets two streams and per-stream scratch (the CUB temp storage of §3.4, and the profiler's events).
  - The host issues work breadth-first: upload A, upload B, preprocess A, preprocess B, and so on. This way a host read for A (§3.3) does not delay the issue of B's work.
  - Nothing may run on the legacy default stream, because one `cudaMemset` there serializes both streams. Every call takes the stream explicitly. nsys must show no work on the default stream.
- **Expected.** B's upload (about 2 ms at large) is hidden under A's preprocess and keypoints, and A's and B's small kernels fill each other's idle SMs. About 1.1–1.15× end to end, on top of `pinned`.
- **Must match.** Byte-identical. A and B write only their own `GpuImage` buffers. `compute-sanitizer --tool racecheck` and `--tool synccheck` run clean on Colab.

### 3.3 Fewer blocking reads (`dev_rmax`, `few_syncs`) — owner (proposed): Đàm Tiến Đạt

- **Bottleneck.** About 11 blocking reads and pageable uploads per run. Each one empties the GPU queue, and at small they are a large part of the 6.4 ms.
- **Idea.** Keep values on the device when only a kernel needs them. Batch the values the host really needs into one read per sync point, and place that sync where the other stream still has work queued.
- **Implementation.**
  - `dev_rmax`: R<sub>max</sub> stays on the device. A V3 variant of `nms_kernel` reads the threshold from a device pointer and computes `rmax * HARRIS_REL_THRESH` in the same `float` operation as V1. If R<sub>max</sub> ≤ 0, the kernel finds no candidates, which is the same result as V1's early return.
  - `few_syncs`: the host reads that remain are listed here. Each one is a `cudaMemcpyAsync` into the pinned mailbox, followed by one `cudaEventSynchronize`.

    | Sync point | Why the host needs it | V2 reads | V3 |
    |---|---|---|---|
    | Candidate count of A, then of B | sizes the sort (CUB takes `num_items` on the host) | 2 + 2 R<sub>max</sub> | 2, each overlapped by the other stream |
    | Match count | `generate_samples(m, …)` runs on the host with the project PRNG | 1 | 1, read together with both keypoint counts |
    | Best hypothesis + match coordinates | `refit_fast` runs on the host | 2–3 | 1 (the coordinates are copied with the winner, into the mailbox) |
    | Inlier mask, samples, H⁻¹ | uploads | pageable, synchronous | `cudaMemcpyAsync` and `cudaMemcpyToSymbolAsync` from pinned memory |
  - The count check (`count > capacity`) stays and still stops with a clear error.
- **Expected.** Down to about 4 sync points per run, of which 2 are hidden by the other stream. About 1.1–1.2× at small, about 1.05× at medium, under 1.03× at large.
- **Not done.** Generating the RANSAC samples on the device would remove one more sync, but it would mean moving the PRNG into a host–device header. That is a shared-logic change for a few µs, so it is left out unless the Graph of §3.7 needs it.

### 3.4 CUB instead of thrust (`cub`) — owner (proposed): Tống Thanh Phúc

- **Bottleneck.** `thrust::reduce`, `thrust::sort` and `thrust::copy_if` allocate and free temporary storage on every call, inside the timed region. They also synchronize the device, and they cannot be captured in a Graph.
- **Idea.** `cub::DeviceRadixSort::SortKeys` for the candidate keys, `cub::DeviceSelect::If` (or `Flagged`) for the match compaction and `cub::DeviceReduce::Max` where R<sub>max</sub> is still reduced. The temp storage is sized once for the largest image and kept in `GpuContext`, one buffer per stream.
- **Implementation.** The keys are 64-bit packed values whose order is their numeric order, so a radix sort gives the same order as `thrust::sort`, and equal keys cannot occur because the index is part of the key. `DeviceSelect` is stable, so the matches keep ascending `ia`. The selected count stays on the device and is read at the match sync point (§3.3).
- **Expected.** About 0.3–0.5 ms per run, and it removes hidden `cudaMalloc` and `cudaFree` calls from the nsys timeline.
- **Must match.** Byte-identical (same sorted keys, same match order).

### 3.5 Fused Sobel + Harris with tall tiles (`kp_fused`) — owner (proposed): Đàm Tiến Đạt

- **Bottleneck.** Once the copies shrink, keypoints (5.2 ms at large) become the largest stage. `sobel_kernel` and `harris_kernel` are 30% of kernel time, and they write and re-read Ix and Iy through global memory. V2's `harris_tiled` lost because its 32×8 tile with a 3 px halo loads 38×14 = 2.1× the outputs, and its L1 was already 93% busy.
- **Idea.** Keep the fusion but use a tile of 32×32 outputs: 38×38 blur values = 1.4× the outputs. Each block also loops over several tiles down the image, so the halo rows are loaded once for the next tile.
- **Implementation.**
  - `harris_fused_kernel` in `src/v3_cuda/keypoints.cu`, with a 32×8 thread block that loops over 4 rows per thread.
  - The steps are: load the blur tile into shared memory, compute Ix and Iy once per tile pixel, store Ix², Iy² and IxIy in shared memory, then sum the 5×5 window **in V0's `yy`, `xx` order**.
  - Separable window sums are **not** used, because they change the order of the float additions and with it the bits of R.
  - Border clamping is the same as V1's clamped reads.
- **Expected.** Keypoint stage about 1.3–1.5× faster, which is about 1.5 ms at large and 1.05–1.1× end to end once `pinned` is on.
- **Must match.** R bit-identical, so the keypoints are identical. `test_cuda` compares R itself, not only the keypoints.

### 3.6 RANSAC solve and score split (`ransac_split`) — owner (proposed): Đỗ Tiến Đạt

- **Bottleneck.** `ransac_warp_kernel` is 12% of kernel time and RANSAC is 20% of V2 at small. In each warp, lane 0 runs the degeneracy test and the 8×8 `double` solve while the other 31 lanes wait. Occupancy is 44%.
- **Idea.** Split the two parts. `ransac_solve_kernel` uses one thread per hypothesis (1024 threads with every lane busy) and writes H and a "degenerate" flag. `ransac_score_kernel` uses V2's one warp per hypothesis, shared-memory match tiles and the shuffle count, but reads H from global memory instead of solving it.
- **Implementation.** The solve calls the same `hd_math.h` functions as V1 and V2, so H is the same bit for bit. The packed `atomicMax` and the lowest-index tie rule do not change.
- **Expected.** RANSAC about 1.2 → 0.6–0.8 ms. About 1.1× end to end at small, and below noise at large.
- **Risk.** One thread per 8×8 `double` solve uses many registers and may spill. Check `-Xptxas -v`. If it spills, give the solve a block of 4 threads per hypothesis that share the elimination by row.
- **Must match.** Byte-identical: same best hypothesis, inliers and H.

### 3.7 CUDA Graph (`graph`) — owner (proposed): Tống Thanh Phúc

- **Bottleneck.** About 25–30 launches per image before the first sync point, each with about 3–5 µs of launch overhead. This matters only at small and medium.
- **Idea.** Capture the work between two sync points as a graph, once per image size, and replay it each run.
- **Implementation.**
  - With §3.3, the first segment (upload, preprocess, Harris, R<sub>max</sub> and NMS for A and B, across both streams) has no host read in it, so it can be captured with `cudaStreamBeginCapture` and a fork/join on events.
  - The segments after the counts have launch sizes that depend on the counts. Those stay as normal launches unless the kernels are changed to read the count from the device and launch at full capacity.
  - The graph is rebuilt when the image size changes, so the timed runs of one pair replay the same graph.
- **Expected.** 0.1–0.3 ms. That is about 3–5% at small and below noise at large. It is kept only if it passes D8.
- **Risk.** A capture fails on any synchronous call (`cudaMemcpy`, `cudaMalloc`, thrust), so it depends on §3.1, §3.3 and §3.4 (D5).

### 3.8 Strip-wise warp and download (`strips`) — owner (proposed): Đỗ Tiến Đạt — lowest priority

- **Bottleneck.** The panorama download (about 4.8 ms at large after `pinned`) waits for the whole warp (1.4 ms).
- **Idea.** Split the canvas into horizontal strips. Strip *i* is downloaded on one stream while strip *i+1* is warped on the other.
- **Expected.** At most the warp time, so about 1–1.4 ms (≈ 5–7%) at large and less at smaller sizes.
- **Decision rule.** This change needs a new constant (the strip height, D9) and it adds stream bookkeeping to the warp. Do it only if the other switches are done and kept, and drop it if it is not 3% faster at large.

## 4. Files

```
include/
├── v3_cuda.h             # run_v3, V3Options, v3_set_options, v3_release_host (no CUDA types)
└── v3_context.h          # V3State: two streams, join event, pinned mailbox, CUB buffers per image
src/v3_cuda/
├── pipeline.cu           # run_v3: pinning, stream schedule, sync points, event timing (D6), --opts
├── preprocess.cu         # V1's gray + blur kernels on the image's stream
├── keypoints.cu          # harris_fused_kernel, nms_dev_kernel, CUB reduce and sort
├── describe.cu           # V2's describe_warp_kernel on the image's stream
├── match.cu              # V2's match kernels, CUB select
└── ransac.cu             # ransac_solve_kernel + ransac_score_kernel, select_best_kernel, batched reads
tests/test_cuda.cu        # + V3 against V2 best: none, each switch, each leave-one-out, all; determinism; failures
```

The other changed files:

- `gpu_context.h`: declarations of the V1 and V2 kernels that V3 launches, `BlurWeights`, `nms_candidate()`, `MatchAccepted`, and the warps-per-block constants of the V2 warp kernels.
- `src/v1_cuda/`, `src/v2_cuda/`: only the moves of D3 (V1's `nms_kernel` calls `nms_candidate()`, V2's refit calls `refit_on_host()`, V2's `--opts` uses `parse_switch_list()`) and the stream parameter of `v2_warp_blend` (H⁻¹ now goes up with `cudaMemcpyToSymbolAsync` on that stream). No kernel or result changes.
- `cli.cpp`, `cli.h`: `--version 3`, `--opts` for versions 2 and 3, `parse_switch_list()` (tested in `tests/test_common.cpp`).
- `main.cpp`, `synth_check.cpp`: dispatch to `run_v3`, and call `v3_release_host()` before the images are freed.
- `Makefile`: `src/v3_cuda/*.cu` in `make cuda`.

`--kernel-times` synchronizes after every kernel, so in V3 it only ranks the kernels. The overlap is measured with nsys.

### 4.1 Implementation status

Seven switches are implemented: `pinned`, `streams`, `dev_rmax`, `few_syncs`, `cub`, `kp_fused` and `ransac_split`. All of them pass `test_cuda` on the Colab T4 and are byte-identical to V2 `best`, alone, left out of `all`, and together.

**`best` (the default) is `pinned,streams,ransac_split`**, decided by the ablation of two Colab sessions ([REPORT_V3.md](REPORT_V3.md) §5). These three gained in both sessions. `dev_rmax`, `few_syncs`, `cub` and `kp_fused` changed sign between the sessions, so their effect is below the noise and they are off; they stay in the code so that the ablation can be repeated.

`graph` (§3.7) and `strips` (§3.8) are not built. After the re-assess (step 7) the stop rule applies: `graph` can only capture the first segment and would save about 0.05–0.3 ms, below the 5–10% run-to-run variation, and `strips` could hide at most the 1.5 ms warp ([REPORT_V3.md](REPORT_V3.md) §9).

| Switch | Off (V2 best's way) | On |
|---|---|---|
| `pinned` | pageable `Image` buffers | `cudaHostRegister` on A, B and the panorama, once per buffer |
| `streams` | A and B on stream 0 | A on stream 0, B on stream 1, joined by an event before matching |
| `dev_rmax` | R<sub>max</sub> read back, threshold passed by value to `nms_kernel` | `nms_dev_kernel` reads R<sub>max</sub> from the device (from CUB, or V2's `rmax_shfl_kernel` without `cub`) |
| `few_syncs` | a sync after each read and upload, as V2 | one sync per point that needs one; the count waits are issued after both images' NMS |
| `cub` | `thrust::reduce`, `thrust::sort`, `thrust::copy_if` on the stream | `cub::DeviceReduce::Max`, `DeviceRadixSort::SortKeys`, `DeviceSelect::If`, temp storage per image |
| `kp_fused` | V1's `sobel_kernel` + `harris_kernel` | `harris_fused_kernel`, 32×32 output tiles |
| `ransac_split` | V2's `ransac_warp_kernel` | `ransac_solve_kernel` (thread per hypothesis) + `ransac_score_kernel` (warp per hypothesis) |

## 5. Tolerances

V3 is held to V2 `best`, not to V0, and the bar is identity:

| Check | Pass if |
|---|---|
| Keypoints, descriptors, matches, H, inlier mask | identical to V2 `best` |
| Panorama | byte-identical to V2 `best` (and so PSNR against V0 is unchanged from V2) |
| Every switch alone, `all`, `best`, and each leave-one-out set | identical to V2 `best` |
| Determinism | 10 repeated runs of V3 byte-identical; the same with `streams` on, where a race would show up |
| Races | `compute-sanitizer` racecheck and synccheck clean on the small pair |
| Synthetic check | `synth_check --version 3` gives the same corner error as V2 |

## 6. Order of work

GPU steps run on Colab only, as for V1 and V2.

| Step | Task | Done when |
|---|---|---|
| 0 | **Measure the ceiling.** Time a pageable and a pinned copy of 50 MB in both directions on the Colab T4, and record the SM clock | The pinned rate is known, and the "Expected" numbers of §3.1–3.2 are updated before any code |
| 1 | Move the logic V2 and V3 share to `gpu_context.h`, `hd_math.h` and `cli.cpp`, and declare the kernels V3 launches (D3) | `make cuda`, `test_cuda` pass, and the V1 and V2 outputs are unchanged |
| 2 | `run_v3` skeleton, `--version 3`, `--opts none` = V2 `best`, the non-blocking timer (D6) | V3 `none` is byte-identical to V2 `best`, with times within noise |
| 3 | Ablation tooling in `notebooks/PanOWLrama_V3_Eval.ipynb`: interleaved V2/V3 runs (D7), each switch alone, leave-one-out, and the clock recorded with every row | `results/v3/ablation.csv` has one row per configuration with its hypothesis |
| 4 | `pinned` (after the team agrees on D2) | Copies at the rate measured in step 0, output identical |
| 5 | `streams` | nsys shows B's upload under A's kernels, and nothing on the default stream |
| 6 | `dev_rmax`, `few_syncs`, `cub` | About 4 sync points per run in nsys, output identical |
| 7 | **Re-assess**: profile V3 with steps 4–6 on | Updated ranking. The stop rule (APOD §3.3) decides on steps 8–10 |
| 8 | `kp_fused`, `ransac_split` | R and H bit-identical |
| 9 | `graph` | Kept only if it passes D8 |
| 10 | `strips` (optional) | Kept only if it is ≥ 3% faster at large |
| 11 | Freeze: set `best`, then benchmark V0, V1, V2 and V3 interleaved in one session. Save the nsys reports and write `docs/REPORT_V3.md` | Notebook "Run all" passes; `results_v3.zip` is kept |

Step 8 (`kp_fused` and `ransac_split`) touches only kernels and can be developed in parallel with steps 4–6 once step 2 is merged. It is measured after step 7, because its share of the run only grows once the copies are fast.

## 7. Expected result

These are hypotheses to check, not results.

| | small | medium | large |
|---|---|---|---|
| V2 `best` (ms) | 6.4 | 11.4 | 36.4 |
| V3 target (ms) | about 4–4.5 | about 6.5–7.5 | about 16–20 |
| V3 over V2 | about 1.4–1.6× | about 1.5–1.7× | about 1.8–2.2× |
| V3 over V1 | about 3.2–3.6× | about 3.0–3.5× | about 3.3–4.1× |

If step 0 shows that the Colab T4 copies pinned memory at well below 12 GB/s, the large-size targets drop accordingly. The report then states the measured rate as the ceiling.

## 8. What the V3 notebook expects

`notebooks/PanOWLrama_V3_Eval.ipynb`, in the same style as the V2 notebook:

| Section | Content |
|---|---|
| Setup | Same as V2, plus the pageable and pinned copy test of step 0 |
| Bottleneck | The V2 numbers of §1, re-measured in the same session |
| Per change | Idea and implementation, then its ablation rows: alone, and leave-one-out, at medium and large |
| Result | Correctness of V3 against V2 `best` (identity) and V0 (unchanged PSNR). Times of V0, V1, V2 and V3, interleaved. Speedups V3/V0, V3/V2 and V3/V1 |
| Analysis | nsys timelines of V2 and V3 at large, side by side: copy/compute overlap, the number of sync points, and work on the default stream. Expected against measured gain per change |

## 9. Changes to the V3 list in VERSIONS.md

These go into `VERSIONS.md` once the team agrees with this plan.

| VERSIONS.md item | Change | Why |
|---|---|---|
| 1 Pinned memory | Kept, first. Done with `cudaHostRegister` on the existing buffers (D2) | 71% of V2 at large |
| 2 Two streams | Kept, second | Needs `pinned` |
| 3 Strip-wise warp + download | Moved last and made optional | The warp is now only 1.4 ms, so there is little to hide |
| 4 Prefix-sum compaction and CUB sort | Only the CUB replacements are kept (`cub`). The `atomicAdd` candidate list stays | The candidates are sorted afterwards, so the `atomicAdd` order does not matter; the cost is in thrust's allocations |
| 5 Texture object for B | **Dropped** | The warp is 1.4 ms, and hardware bilinear has 8-bit weights, so it would break D1 (identity with V2) |
| 6 Kernel fusion | Narrowed to Sobel + Harris with tall tiles (`kp_fused`) | The gray + blur fusion was measured in V2 (`gray_blur_tiled`) and gave no gain |
| 7 CUDA Graph | Kept, after the sync points are reduced | It cannot capture host reads or thrust |
| 8 Refit on the device | **Dropped** | `refit_fast` on the host is exact and costs one batched read (REPORT_V2 §9) |
| new | `dev_rmax` + `few_syncs` | About 11 blocking reads per run in V2 |
| new | `ransac_split` | RANSAC is 20% of V2 at small |

## 10. Pitfalls

- **Silent synchronous copies.** `cudaMemcpyAsync` from pageable memory is synchronous. A buffer that was missed by the pinning shows up in nsys as a "Pageable" copy. Check the memory kind of every copy.
- **The legacy default stream.** Any call without a stream argument (`cudaMemset`, `cudaMemcpyToSymbol`, a thrust call, a kernel launched with `<<<g, b>>>`) synchronizes with both streams and removes the overlap without any error. Search the V3 path for launches without a stream and calls that are not `Async`.
- **Synchronizing timers.** `GpuTimer::stop()` calls `cudaEventSynchronize`. One leftover call in the V3 path serializes the pipeline (D6).
- **Shared scratch between streams.** The CUB temp storage, the mailbox fields and any `__constant__` symbol written per run (H⁻¹, blur weights) must not be shared by work that can overlap. H⁻¹ is written after the join, so only one stream is running then. Check that the blur weights are written once, before both streams start.
- **Registered memory lifetime.** Unregister before the `Image` is freed or resized (D2). Otherwise a later allocation at the same address inherits a stale registration.
- **Graph staleness.** A replayed graph uses the pointers and sizes it captured. Rebuild it whenever an image size or a buffer address changes.
- **Measuring.** Do not compare V3 with a V2 number from another session. Interleave them (D7). `--kernel-times` and `--debug` runs are not benchmarks.
- **Changing V1 or V2.** The moves of shared logic (D3) are the only edits allowed in their folders. A bug found in V2 is fixed in V2 first, and V2 is re-measured, before V3 is measured against it.
