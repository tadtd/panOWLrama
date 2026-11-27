/**
 * @file describe.cu
 * @brief Stage 3 of V1: keypoint orientation and rotated BRIEF descriptors, one thread per keypoint.
 *
 * Authors: Tống Thanh Phúc
 * References:
 *   - M. Calonder, V. Lepetit, C. Strecha and P. Fua, "BRIEF: Binary Robust Independent Elementary Features",
 *     ECCV 2010.
 *   - E. Rublee, V. Rabaud, K. Konolige and G. Bradski, "ORB: An efficient alternative to SIFT or SURF", ICCV 2011.
 *   - P. L. Rosin, "Measuring Corner Properties", Computer Vision and Image Understanding 73(2), 1999 (intensity centroid).
 */

#include "gpu_context.h"
#include "hd_math.h"
#include "params.h"

namespace pan
{
    namespace
    {
        const char *const STAGE = "describe";
    }

    /**
     * @brief Computes the orientation and descriptor of one keypoint per thread.
     *
     * Moments are summed in V0's dy, dx order. atan2f can differ from the CPU by an ULP, which
     * changes the result only for an angle at the edge of a bin.
     *
     * @param in       blurred image, w floats per row
     * @param kps      keypoints; angle_bin is written here
     * @param desc     one output descriptor per keypoint
     * @param pattern  pre-rotated tests, at [bin * DESC_BITS + bit]
     * @param n        number of keypoints
     * @param w        image width in pixels
     */
    __global__ void describe_kernel(const float *in, Keypoint *kps, Desc *desc, const PatternPair *pattern, int n, int w)
    {
        const int i = thread_1d();
        if (i >= n)
            return;
        const int kx = kps[i].x;
        const int ky = kps[i].y;
        const int radius = params::DESC_PATCH_RADIUS;
        float m10 = 0.0f, m01 = 0.0f;
        for (int dy = -radius; dy <= radius; ++dy)
        {
            for (int dx = -radius; dx <= radius; ++dx)
            {
                if (dx * dx + dy * dy > radius * radius)
                    continue;
                const float v = in[idx(kx + dx, ky + dy, w)];
                m10 += dx * v;
                m01 += dy * v;
            }
        }
        const int bin = angle_to_bin_hd(atan2f(m01, m10));
        kps[i].angle_bin = bin;

        uint32_t words[params::DESC_WORDS] = {};
        for (int bit = 0; bit < params::DESC_BITS; ++bit)
        {
            const PatternPair &p = pattern[bin * params::DESC_BITS + bit];
            const float a = in[idx(kx + p.x1, ky + p.y1, w)];
            const float b = in[idx(kx + p.x2, ky + p.y2, w)];
            if (a < b)
                words[bit / 32] |= (1u << (bit % 32));
        }
        for (int k = 0; k < params::DESC_WORDS; ++k)
            desc[i].w[k] = words[k];
    }

    /**
     * @brief Runs stage 3 on one image. Writes img.desc and the angle_bin of img.kps.
     *
     * @param img  image whose stage 2 result is in img.kps
     * @param ctx  context holding the pattern table
     */
    void v1_describe(GpuImage &img, const GpuContext &ctx)
    {
        const int n = img.n_kps;
        if (n == 0)
            return;
        const int patch = 2 * params::DESC_PATCH_RADIUS + 1;
        const unsigned long long reads = static_cast<unsigned long long>(n) *
                                         (sizeof(Keypoint) + sizeof(PatternPair) * params::DESC_BITS +
                                          sizeof(float) * (patch * patch + 2 * params::DESC_BITS));
        const unsigned long long writes = static_cast<unsigned long long>(n) * (sizeof(int) + sizeof(Desc));
        run_kernel(STAGE, "describe_kernel", reads, writes, [&]()
                   { describe_kernel<<<grid_1d(n), BLOCK_1D>>>(img.blur.data(), img.kps.data(), img.desc.data(), ctx.pattern.data(), n, img.w); });
    }

} // namespace pan
