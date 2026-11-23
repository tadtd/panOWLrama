/**
 * @file v3_cuda.h
 * @brief Entry points of the pipeline-level optimized CUDA version (V3), callable from host-only
 *        code such as main.cpp, and its optimization switches (--opts).
 *
 * Authors: Đỗ Tiến Đạt
 * References:
 */

#pragma once

#include "common.h"
#include "gpu_api.h"

#include <string>

namespace pan
{
    // One flag per V3 optimization (docs/PLAN_V3.md §3). Off means V2 best's way of doing that
    // step. Every switch keeps the results byte-identical to V2 best. The defaults are the "best"
    // set chosen by the V3 ablation (notebooks/PanOWLrama_V3_Eval.ipynb, section 5, and
    // docs/REPORT_V3.md): only pinned, streams and ransac_split gained in both sessions; the
    // others changed sign between sessions, so their effect is below the noise and they are off.
    struct V3Options
    {
        bool pinned = true;       // pinned (page-locked) input images and panorama, async copies
        bool streams = true;      // stages 1-3 of A and B on two streams, joined before matching
        bool dev_rmax = false;    // R_max stays on the device; NMS reads its threshold from there
        bool few_syncs = false;   // the host reads are batched, one sync per point that needs one
        bool cub = false;         // CUB sort, reduce and select with preallocated temp storage
        bool kp_fused = false;    // Sobel + Harris in one kernel with 32x32 tiles
        bool ransac_split = true; // RANSAC: one thread per hypothesis solves, one warp scores
    };

    // Documented in src/v3_cuda/pipeline.cu.
    bool v3_set_options(const std::string &list, std::string &error);
    const V3Options &v3_options();
    std::string v3_options_string();
    bool run_v3(const Image &A, const Image &B, Image &out, StageTimes &t, DebugData *debug = nullptr);
    void v3_release_host();

} // namespace pan
