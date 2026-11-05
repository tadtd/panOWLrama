/**
 * @file pipeline.cpp
 * @brief V0 pipeline: runs the six stages in order and times each one.
 *
 * Authors: Đỗ Tiến Đạt (23120119)
 * References:
 */

#include "v0_sequential.h"
#include "params.h"
#include "timer.h"

namespace pan
{

    /**
     * @brief Runs the complete V0 pipeline on one image pair and times each stage.
     *
     * Stages 1-3 run on A and then on B, and both times are summed. Stage 6 runs only
     * if RANSAC found at least params::MIN_INLIERS inliers. h2d and d2h are zero on the CPU.
     *
     * @param A      left input image
     * @param B      right input image
     * @param out    panorama (valid only when true is returned)
     * @param t      per-stage times in milliseconds
     * @param debug  optional; receives keypoints, descriptors, matches, H and inlier count
     * @return       false if no reliable homography was found or the warp failed
     */
    bool run_v0(const Image &A, const Image &B, Image &out, StageTimes &t, DebugData *debug)
    {
        CpuTimer total;
        total.start();

        CpuTimer timer;
        ImageF tmpA, tmpB;
        timer.start();
        ImageF grayA = to_gray_blur(A, tmpA);
        ImageF grayB = to_gray_blur(B, tmpB);
        t.pre = timer.stop();

        timer.start();
        std::vector<Keypoint> kpsA = detect(grayA);
        std::vector<Keypoint> kpsB = detect(grayB);
        t.kp = timer.stop();

        timer.start();
        std::vector<Desc> descA, descB;
        describe(grayA, kpsA, descA);
        describe(grayB, kpsB, descB);
        t.desc = timer.stop();

        timer.start();
        std::vector<Match> matches = match_descriptors(descA, descB);
        t.match = timer.stop();

        timer.start();
        int inliers = 0;
        std::vector<uint8_t> inlier_mask;
        Homog H = estimate_homography(kpsA, kpsB, matches, inliers, &inlier_mask);
        t.ransac = timer.stop();

        timer.start();
        const bool ok = inliers >= params::MIN_INLIERS && warp_blend(A, B, H, out);
        t.warp = timer.stop();

        t.h2d = 0.0;
        t.d2h = 0.0;
        t.kernels_total = t.pre + t.kp + t.desc + t.match + t.ransac + t.warp;
        t.end_to_end = total.stop();

        if (debug)
        {
            debug->kps_a = std::move(kpsA);
            debug->kps_b = std::move(kpsB);
            debug->desc_a = std::move(descA);
            debug->desc_b = std::move(descB);
            debug->matches = std::move(matches);
            debug->inlier_mask = std::move(inlier_mask);
            debug->H = H;
            debug->inliers = inliers;
        }
        return ok;
    }

} // namespace pan
