/**
 * @file describe.cpp
 * @brief Stage 3 of V0: keypoint orientation and rotated BRIEF descriptors (ORB-style).
 *
 * Authors: Tống Thanh Phúc (23120158)
 * References:
 *   - M. Calonder, V. Lepetit, C. Strecha and P. Fua, "BRIEF: Binary Robust Independent Elementary Features",
 *     ECCV 2010.
 *   - E. Rublee, V. Rabaud, K. Konolige and G. Bradski, "ORB: An efficient alternative to SIFT or SURF", ICCV 2011.
 *   - P. L. Rosin, "Measuring Corner Properties", Computer Vision and Image Understanding 73(2), 1999 (intensity centroid).
 */

#include "v0_sequential.h"
#include "orb_pattern.h"
#include "params.h"

#include <cmath>

namespace pan
{
    /**
     * @brief Computes the orientation and the 256-bit rotated BRIEF descriptor of each keypoint.
     *
     * Orientation: angle of the intensity centroid, atan2(m01, m10), with the moments
     * taken over a disc of radius params::DESC_PATCH_RADIUS, quantized into one of
     * params::ANGLE_BINS bins. Descriptor: for each of the 256 test pairs (p1, p2) of
     * the pattern pre-rotated to that bin, bit = I(p1) < I(p2). Using pre-rotated
     * integer tables avoids sin/cos per keypoint and gives identical results on CPU and GPU.
     *
     * @param blurred  output of to_gray_blur() (the image the keypoints come from)
     * @param kps      keypoints from detect(); their angle_bin is written here
     * @param out      one descriptor per keypoint, in the same order as kps
     */
    void describe(const ImageF &blurred, std::vector<Keypoint> &kps, std::vector<Desc> &out)
    {
        out.clear();
        out.resize(kps.size());
        const auto &table = get_pattern_table();
        const int w = blurred.w;
        for (size_t i = 0; i < kps.size(); ++i)
        {
            auto &kp = kps[i];
            // Intensity-centroid moments over the circular patch.
            float m10 = 0.0f, m01 = 0.0f;
            for (int dy = -params::DESC_PATCH_RADIUS; dy <= params::DESC_PATCH_RADIUS; ++dy)
            {
                for (int dx = -params::DESC_PATCH_RADIUS; dx <= params::DESC_PATCH_RADIUS; ++dx)
                {
                    if (dx * dx + dy * dy > params::DESC_PATCH_RADIUS * params::DESC_PATCH_RADIUS)
                        continue;
                    const float v = blurred.data[idx(kp.x + dx, kp.y + dy, w)];
                    m10 += dx * v;
                    m01 += dy * v;
                }
            }
            kp.angle_bin = angle_to_bin(std::atan2(m01, m10));
            // Binary tests with the pattern rotated to this keypoint's orientation.
            Desc d{};
            const auto &patt = table[kp.angle_bin];
            for (int bit = 0; bit < params::DESC_BITS; ++bit)
            {
                const auto &p = patt[bit];
                const float a = blurred.data[idx(kp.x + p.x1, kp.y + p.y1, w)];
                const float b = blurred.data[idx(kp.x + p.x2, kp.y + p.y2, w)];
                if (a < b)
                    d.w[bit / 32] |= (1u << (bit % 32));
            }
            out[i] = d;
        }
    }

} // namespace pan
