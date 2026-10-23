#include "v0_sequential.h"
#include "params.h"
#include "timer.h"

namespace pan
{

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
