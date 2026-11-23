/**
 * @file v3_context.h
 * @brief State of the V3 pipeline (streams, pinned mailbox, CUB buffers) and its stage
 *        functions. CUDA-only; main.cpp uses v3_cuda.h instead.
 *
 * Authors: Đỗ Tiến Đạt
 * References:
 */

#pragma once

#include "gpu_context.h"
#include "params.h"
#include "v3_cuda.h"

namespace pan
{
    // Small values the host reads or writes in each V3 run. They live in one block of pinned
    // host memory, so every copy of them is asynchronous and can be batched with others.
    struct V3Mailbox
    {
        unsigned int count[2];                  // NMS candidate count of A and B
        float rmax[2];                          // R_max of A and B, when dev_rmax is off
        int n_matches;                          // matches kept by the CUB select
        unsigned long long packed;              // best RANSAC value: (count << 32) | ~index
        double best_h[9];                       // winning hypothesis
        int samples[params::RANSAC_ITERS * 4];  // RANSAC samples, uploaded to the device
        double pts[4 * params::MAX_KEYPOINTS];  // match coordinates for the host refit
        uint8_t mask[params::MAX_KEYPOINTS];    // final inlier mask, uploaded to the device
    };

    // Device buffers that only V3 uses, one set per image, so the two streams never share one.
    struct V3ImageBuffers
    {
        DeviceBuffer<unsigned long long> keys_sorted; // CUB radix sort output
        DeviceBuffer<float> rmax;                     // CUB reduce output (max of R)
        DeviceBuffer<uint8_t> temp;                   // CUB temp storage, grown in the warm-up run
    };

    // Everything V3 keeps between runs besides GpuContext.
    struct V3State
    {
        cudaStream_t stream[2];      // stream of A and of B (B uses stream[0] when streams is off)
        cudaEvent_t join;            // B's stages 1-3 are done; stream[0] waits for it
        V3Mailbox *box = nullptr;    // pinned host memory
        V3ImageBuffers img[2];
        DeviceBuffer<int> n_selected; // CUB select output count
        DeviceBuffer<int> hyp_ok;     // ransac_split: 1 if the hypothesis was solved
        DeviceBuffer<double> best_h;  // few_syncs: the winning hypothesis, copied on the device

        V3State();
    };

    // Documented in src/v3_cuda/*.cu.
    V3State &v3_state();
    void v3_preprocess(GpuImage &img, cudaStream_t s);
    bool v3_detect_front(GpuImage &img, V3ImageBuffers &buf, const V3Options &opt, cudaStream_t s,
                         unsigned int *count_box, float *rmax_box);
    void v3_detect_back(GpuImage &img, V3ImageBuffers &buf, const V3Options &opt, cudaStream_t s, unsigned int count);
    void v3_describe(GpuImage &img, const GpuContext &ctx, cudaStream_t s);
    void v3_match(GpuContext &ctx, V3State &st, const V3Options &opt, cudaStream_t s);
    Homog v3_estimate_homography(GpuContext &ctx, V3State &st, const V3Options &opt, cudaStream_t s, int &n_inliers);

} // namespace pan
