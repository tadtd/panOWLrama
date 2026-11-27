/**
 * @file describe.cu
 * @brief Stage 3 of V2: oriented BRIEF descriptors with one warp per keypoint (describe_warp):
 *        the centroid moments are split by row over the lanes, and each lane runs 8 of the 256
 *        binary tests, assembled with __ballot_sync.
 *
 * Authors: Tống Thanh Phúc
 * References:
 *   - E. Rublee, V. Rabaud, K. Konolige and G. Bradski, "ORB: An efficient alternative to SIFT or SURF", ICCV 2011.
 *   - P. L. Rosin, "Measuring Corner Properties", Computer Vision and Image Understanding 73(2), 1999 (intensity centroid).
 *   - NVIDIA, "CUDA C++ Programming Guide", warp vote and shuffle functions.
 */

#include "gpu_context.h"
#include "hd_math.h"
#include "params.h"
#include "v2_cuda.h"

namespace pan
{
    namespace
    {
        const char *const STAGE = "describe";
        constexpr int WARP = 32;
        constexpr unsigned int FULL_MASK = 0xFFFFFFFFu;
        constexpr int DESC_WARPS = DESC_WARPS_PER_BLOCK; // keypoints per block (8 warps = 256 threads)
        static_assert(2 * params::DESC_PATCH_RADIUS + 1 <= WARP, "one lane per patch row");
        static_assert(params::DESC_BITS == params::DESC_WORDS * WARP, "one ballot per descriptor word");
        static_assert(sizeof(PatternPair) == sizeof(int4), "a test pair is read as one int4");
    }

    /**
     * @brief Describes one keypoint per warp.
     *
     * Orientation: lane l sums row dy = l - 15 of the radius-15 disc in dx order, and the 31 row
     * sums are combined with a __shfl_down_sync tree. The tree has a fixed shape, so the result
     * is deterministic, but its summation order differs from V0's single loop, so m10 and m01
     * can differ from V0 in the last bits and an angle that falls on a bin edge can change bin
     * (covered by the descriptor tolerance, docs/PLAN_V2.md §3.5).
     * Tests: lane l runs bits l, l + 32, ..., l + 224, reading its pair of the pre-rotated
     * pattern as one int4 through __ldg; __ballot_sync then gives word j with bit l set for test
     * j * 32 + l, which is V1's bit layout.
     *
     * @param in       blurred image
     * @param kps      keypoints; angle_bin is written
     * @param desc     output descriptors
     * @param pattern  pre-rotated pattern table, [bin][bit]
     * @param n        number of keypoints
     * @param w        image width in pixels
     */
    __global__ void describe_warp_kernel(const float *__restrict__ in, Keypoint *kps, Desc *__restrict__ desc,
                                         const PatternPair *__restrict__ pattern, int n, int w)
    {
        const int lane = threadIdx.x % WARP;
        const int i = blockIdx.x * DESC_WARPS + threadIdx.x / WARP;
        if (i >= n)
            return;
        const int kx = kps[i].x;
        const int ky = kps[i].y;
        const int radius = params::DESC_PATCH_RADIUS;
        float m10 = 0.0f, m01 = 0.0f;
        if (lane <= 2 * radius)
        {
            const int dy = lane - radius;
            for (int dx = -radius; dx <= radius; ++dx)
            {
                if (dx * dx + dy * dy > radius * radius)
                    continue;
                const float v = __ldg(&in[idx(kx + dx, ky + dy, w)]);
                m10 += dx * v;
                m01 += dy * v;
            }
        }
        for (int offset = WARP / 2; offset > 0; offset /= 2)
        {
            m10 += __shfl_down_sync(FULL_MASK, m10, offset);
            m01 += __shfl_down_sync(FULL_MASK, m01, offset);
        }
        m10 = __shfl_sync(FULL_MASK, m10, 0);
        m01 = __shfl_sync(FULL_MASK, m01, 0);
        const int bin = angle_to_bin_hd(atan2f(m01, m10));
        if (lane == 0)
            kps[i].angle_bin = bin;

        const int4 *pairs = reinterpret_cast<const int4 *>(pattern) + bin * params::DESC_BITS;
        uint32_t word = 0;
        for (int j = 0; j < params::DESC_WORDS; ++j)
        {
            const int4 p = __ldg(&pairs[j * WARP + lane]);
            const float a = __ldg(&in[idx(kx + p.x, ky + p.y, w)]);
            const float b = __ldg(&in[idx(kx + p.z, ky + p.w, w)]);
            const uint32_t bits = __ballot_sync(FULL_MASK, a < b);
            if (lane == j)
                word = bits;
        }
        if (lane < params::DESC_WORDS)
            desc[i].w[lane] = word;
    }

    /**
     * @brief Runs stage 3 of V2 on one image. Writes img.desc and the angle_bin of img.kps.
     *        With describe_warp off this is v1_describe.
     *
     * @param img  image with its keypoints and blurred buffer
     * @param ctx  context holding the pattern table
     * @param opt  V2 switches (describe_warp)
     */
    void v2_describe(GpuImage &img, const GpuContext &ctx, const V2Options &opt)
    {
        if (!opt.describe_warp)
        {
            v1_describe(img, ctx);
            return;
        }
        const int n = img.n_kps;
        if (n == 0)
            return;
        const int patch = 2 * params::DESC_PATCH_RADIUS + 1;
        const unsigned long long reads = static_cast<unsigned long long>(n) *
                                         (sizeof(Keypoint) + sizeof(PatternPair) * params::DESC_BITS +
                                          sizeof(float) * (patch * patch + 2 * params::DESC_BITS));
        const unsigned long long writes = static_cast<unsigned long long>(n) * (sizeof(int) + sizeof(Desc));
        const int blocks = (n + DESC_WARPS - 1) / DESC_WARPS;
        run_kernel(STAGE, "describe_warp_kernel", reads, writes, [&]()
                   { describe_warp_kernel<<<blocks, DESC_WARPS * WARP>>>(img.blur.data(), img.kps.data(), img.desc.data(), ctx.pattern.data(), n, img.w); });
    }

} // namespace pan
