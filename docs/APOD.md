# panOWLrama — Optimizing with the APOD Cycle

We follow the **APOD** cycle from the *CUDA C++ Best Practices Guide*: **Assess → Parallelize → Optimize → Deploy**, repeated. Each version is **one turn of the cycle**. Each turn starts from what the previous one measured and ends with a working, checked and benchmarked version. The concrete kernels of each version are in [VERSIONS.md](VERSIONS.md). This document defines **how we decide** what goes into each version and **when a change is kept**.

```
          ┌────────────────────────────────────────────────────────────┐
          ▼                                                            │
   ┌────────────┐    ┌──────────────┐    ┌────────────┐    ┌──────────┐│
   │  ASSESS    │──► │ PARALLELIZE  │──► │  OPTIMIZE  │──► │  DEPLOY  │┘
   │ profile,   │    │ map the hot  │    │ one change │    │ check vs │
   │ find hot   │    │ work to GPU  │    │ at a time, │    │ V0, bench│
   │ spot, bound│    │ threads      │    │ measure    │    │ freeze vN│
   └────────────┘    └──────────────┘    └────────────┘    └──────────┘
   Cycle 0 = V0 (assess only)   Cycle 1 = V1   Cycle 2 = V2   Cycle 3 = V3
```

| Cycle | Version | Assess (input) | Parallelize | Optimize | Deploy (output) |
|---|---|---|---|---|---|
| 0 | V0 | Per-stage CPU profile, Amdahl bound (midterm §7) | — | — | Golden outputs + CPU baseline |
| 1 | V1 | V0 profile: all six stages are needed on the GPU | **Main step**: port every stage, 1 thread per item | Deliberately none | GPU baseline, first Nsight profile |
| 2 | V2 | V1 kernel profile: which kernels are memory-, compute- or latency-bound | Remap only where parallelism is too low (warp per keypoint / hypothesis) | **Main step**: memory hierarchy per kernel | V2 + per-kernel ablation |
| 3 | V3 | V2 timeline: transfers, idle gaps, launch count, serial A/B | Concurrency *between* stages: streams for A/B, copy/compute overlap | **Main step**: pinned memory, fusion, CUB, CUDA Graph | Final version + full ablation |

---

## 1. Assess

### 1.1 What we measure

| Level | Tool | Metrics |
|---|---|---|
| Pipeline | `times.csv` (cudaEvent per stage) | Share of each stage in `end_to_end`, plus `h2d`, `d2h` |
| Timeline | Nsight Systems (`nsys profile --stats=true`) | Kernel count and launches per run, idle gaps between kernels, transfer time, overlap |
| Kernel | Nsight Compute (`ncu --set full -k <kernel>`) | Duration, DRAM throughput as % of peak, compute (SM) throughput as % of peak, achieved occupancy, top warp-stall reasons, L1/shared hit rates, branch efficiency |
| Fallback (if `ncu` lacks counter permission on Colab) | cudaEvent around each kernel | **Effective bandwidth** = bytes the kernel must read + write ÷ time, compared with the GPU's peak (T4: 320 GB/s) |

Every Assess step is run on **medium and large**, the resolutions that dominate, and its results are stored under `results/vN/profile/` so the report can show them.

### 1.2 Classifying a kernel

Use Nsight Compute's *Speed of Light* section (or the effective-bandwidth fallback):

| Observation | Bound | Typical remedy (Optimize step) |
|---|---|---|
| DRAM throughput ≳ 60% of peak, SM low | **Memory-bound** | Reuse data via shared memory or registers, coalescing, wider loads, fusion to avoid round trips |
| SM throughput high, DRAM low | **Compute-bound** | Fewer instructions: `__popc`, integer tricks, avoid redundant math, removing divergence |
| Both low, short kernel, stalls on "no instruction"/"launch" | **Latency- / launch-bound** | More parallelism per item (warp per item), fusion, CUDA Graph |
| Both low, high "long scoreboard" stalls | **Latency-bound memory** | More occupancy or more independent loads per thread, `__ldg`, shared memory |

### 1.3 Picking the next target

For each stage, compute its **headroom** = `stage_time × (1 − SOL%)`, where SOL% is the larger of DRAM% and SM%. Work on the stage with the largest headroom first. Then recompute the **Amdahl bound** for the cycle:

$$ S_{\max} = \frac{1}{(1-p) + p/s} $$

Here $p$ is the target's share of `end_to_end` and $s$ its realistic speedup. We estimate $s$ by assuming the kernel can reach about 70% SOL. A target whose $S_{\max}$ is below 1.05 is not worth a change in this cycle.

### 1.4 Expected Assess results per cycle (hypotheses to confirm)

| Cycle | Expected finding | Leads to |
|---|---|---|
| 1 (on V0) | Stages 1, 2, 6 scale with pixels and dominate at medium/large; matching dominates at small. Already measured at the midterm. | Port all stages (V1) |
| 2 (on V1) | Blur, Harris, NMS: memory-bound, each pixel read 7–81× from DRAM. Matching: compute-bound on Hamming but only K threads. Describe, RANSAC: latency-bound (≤ 2000 threads). Warp: memory-bound gather. | Shared tiles, tiled matching, warp-per-item mapping (V2) |
| 3 (on V2) | Kernels near their bound; remaining time in H2D/D2H (pageable), gaps between ~20–30 small launches, A and B processed one after the other, thrust allocations | Streams, pinned memory, fusion, CUDA Graph, CUB (V3) |

If a finding is different, the cycle's plan in [VERSIONS.md](VERSIONS.md) is reordered or changed, and the report states why.

---

## 2. Parallelize

| Cycle | What is parallelized | Rule |
|---|---|---|
| 1 | Every stage, with the most direct mapping: 1 thread per pixel, keypoint, descriptor, hypothesis or output pixel | Correctness first. No shared memory, no streams. The code must read like V0 so a reviewer can check it line by line. |
| 2 | Only the kernels that the V1 Assess step finds latency-bound from too few threads: describe (1 warp per keypoint) and RANSAC (1 warp per hypothesis); matching tiles over (A tile × B tile) | Changes the work-to-thread mapping, not the algorithm |
| 3 | Concurrency between independent work: A and B stages 1–3 on two streams, copy of strip *i* with warp of strip *i+1* | Changes the schedule, not the kernels |

The determinism rules of the method hold in every cycle: lowest-index tie-breaks, fixed seeds, integer ratio test, and order-independent atomics only (see `STITCHING_METHOD.md` §9).

---

## 3. Optimize

### 3.1 One change at a time

Every optimization goes through a small loop of its own:

1. **Hypothesis.** Write one line in `results/vN/ablation.csv` saying which metric should move. Example: "harris_tiled: DRAM bytes ÷ 20, time ÷ 4".
2. **Implement** it behind a switch (a separate kernel, or a `--opt` flag), so before and after can run on the same build.
3. **Check correctness** with `tools/compare.py` against V0.
4. **Measure** with 1 warm-up + 5 runs on medium and large, and re-profile the kernel.
5. **Keep or drop.** Keep the change if it is correct and faster by at least 3% (above run-to-run noise). Otherwise drop it and record it as a negative result, with the measured reason.

### 3.2 Optimization catalogue by bound (what each cycle draws from)

| Bound | Techniques | Cycle |
|---|---|---|
| Memory | Shared-memory tiles with halos (blur, Harris, NMS); gray + blur fusion; RGBA `uchar4` loads; `__ldg`; tiled matching (B tiles in shared memory) | 2 |
| Memory | Pinned host memory; overlapping H2D/D2H with compute; texture for the bilinear gather | 3 |
| Compute | `__popc`; matching both directions in one pass; Harris products computed once per pixel | 2 |
| Latency / parallelism | Warp per keypoint (`__ballot_sync`); warp per hypothesis (`__shfl_down_sync` reduction); shared-memory match coordinates | 2 |
| Launch / pipeline | Kernel fusion; CUB select and radix sort with preallocated temp storage; CUDA Graph; canvas size on the device | 3 |

### 3.3 Stop rule for a cycle

A cycle stops when the next candidate's Amdahl estimate (§1.3) is below 1.05 end to end. The remaining items move to the next cycle, or to "future work" in the report.

---

## 4. Deploy

Each cycle ends by freezing a version that stays runnable. The checklist:

| Item | Check |
|---|---|
| Correctness | `tools/compare.py --all` passes against V0 on every pair × size; the synthetic corner error is within 0.1 px of V0's; two GPU runs give identical outputs |
| Benchmark | Same Colab GPU session as the other versions; 1 warm-up + 5 runs; `results/vN/times.csv` |
| Profile | Nsight Systems timeline and Nsight Compute report of the top kernels in `results/vN/profile/`. This is the next cycle's Assess input. |
| Ablation | `results/vN/ablation.csv`: one row per optimization, with hypothesis, before, after, kept/dropped and reason |
| Report | A notebook section for vN: what the Assess step found, what was changed, speedup per stage and end to end (vN/vN−1 and vN/V0), what is left |
| Code | `--version N` selectable, `make cuda` builds it, previous versions unchanged |

---

## 5. Cycle summary

| | Cycle 1 → V1 | Cycle 2 → V2 | Cycle 3 → V3 |
|---|---|---|---|
| Assess input | V0 CPU profile | V1 per-kernel profile (bound type) | V2 timeline (gaps, transfers, launches) |
| Main APOD step | Parallelize | Optimize (kernels) | Optimize (pipeline) + Parallelize (streams) |
| Unit of change | Stage | Kernel | Pipeline schedule |
| Primary metric | Correct + end-to-end time | Kernel time, DRAM/SM % of peak | End-to-end time, idle gaps, overlap |
| Deploy output | GPU baseline | V2 + kernel ablation | Final version + pipeline ablation |
