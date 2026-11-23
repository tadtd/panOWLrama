/**
 * @file v1_cuda.h
 * @brief Entry points of the basic CUDA version (V1), callable from host-only code such as main.cpp.
 *
 * Authors: Đỗ Tiến Đạt
 * References:
 */

#pragma once

#include "common.h"
#include "gpu_api.h"

namespace pan
{
    // Documented in src/v1_cuda/pipeline.cu.
    bool run_v1(const Image &A, const Image &B, Image &out, StageTimes &t, DebugData *debug = nullptr);

} // namespace pan
