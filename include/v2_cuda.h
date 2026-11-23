/**
 * @file v2_cuda.h
 * @brief Entry points of the kernel-level optimized CUDA version (V2), callable from host-only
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
    // One flag per V2 optimization (docs/PLAN_V2.md §3). Off means the V1 code of that step.
    // The default values are the "best" set: the switches kept by the V2 ablation
    // (docs/REPORT_V2.md §5). The others are correct but gave no measurable gain.
    // ransac_warp is kept although its gain alone is hidden by V1's refit: with refit_fast on,
    // removing it slows V2 down by 3-5% (every-switch-but-one runs).
    struct V2Options
    {
        bool warp_f32 = true;         // warp: per-pixel math in float
        bool warp_mem = false;        // warp: RGBA uchar4 images, __ldg, H^-1 in constant memory
        bool ransac_warp = true;      // RANSAC: one warp per hypothesis, shared-memory points
        bool refit_fast = true;       // RANSAC: refit and re-score on the host, as V0
        bool harris_tiled = false;    // keypoints: Sobel + Harris in one shared-memory tile kernel
        bool nms_tiled = false;       // keypoints: NMS from a shared-memory tile
        bool rmax_shfl = false;       // keypoints: R_max by warp shuffle + one atomicMax per block
        bool match_tiled = true;      // match: one tiled kernel for both directions
        bool describe_warp = true;    // describe: one warp per keypoint
        bool gray_blur_tiled = false; // preprocess: gray + horizontal blur fused, tiled vertical blur
    };

    // Documented in src/v2_cuda/pipeline.cu.
    bool v2_set_options(const std::string &list, std::string &error);
    const V2Options &v2_options();
    std::string v2_options_string();
    bool run_v2(const Image &A, const Image &B, Image &out, StageTimes &t, DebugData *debug = nullptr);

} // namespace pan
