/**
 * @file describe.cu
 * @brief Stage 3 of V3: V2's describe_warp_kernel (one warp per keypoint), launched on the
 *        image's own stream.
 *
 * Authors: Tống Thanh Phúc
 * References:
 *   - E. Rublee, V. Rabaud, K. Konolige and G. Bradski, "ORB: An efficient alternative to SIFT or SURF", ICCV 2011.
 */

#include "gpu_context.h"
#include "params.h"
#include "v3_context.h"

namespace pan
{
    namespace
    {
        const char *const STAGE = "describe";
        constexpr int WARP = 32;
    }

    /**
     * @brief Runs stage 3 on one image in a stream. Writes img.desc and the angle_bin of
     *        img.kps with V2's kernel, so the descriptors are bit-identical to V2 best.
     *
     * @param img  image with its keypoints and blurred buffer
     * @param ctx  context holding the pattern table
     * @param s    stream of this image
     */
    void v3_describe(GpuImage &img, const GpuContext &ctx, cudaStream_t s)
    {
        const int n = img.n_kps;
        if (n == 0)
            return;
        const int patch = 2 * params::DESC_PATCH_RADIUS + 1;
        const unsigned long long reads = static_cast<unsigned long long>(n) *
                                         (sizeof(Keypoint) + sizeof(PatternPair) * params::DESC_BITS +
                                          sizeof(float) * (patch * patch + 2 * params::DESC_BITS));
        const unsigned long long writes = static_cast<unsigned long long>(n) * (sizeof(int) + sizeof(Desc));
        const int blocks = (n + DESC_WARPS_PER_BLOCK - 1) / DESC_WARPS_PER_BLOCK;
        run_kernel(STAGE, "describe_warp_kernel", reads, writes, [&]()
                   { describe_warp_kernel<<<blocks, DESC_WARPS_PER_BLOCK * WARP, 0, s>>>(img.blur.data(), img.kps.data(), img.desc.data(),
                                                                                       ctx.pattern.data(), n, img.w); });
    }

} // namespace pan
