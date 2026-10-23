#include "v0_sequential.h"
#include "homography_math.h"
#include "params.h"
#include "ransac_samples.h"

#include <vector>

namespace pan
{
    namespace
    {
        // Marks matches whose reprojection error under H is below the threshold.
        int count_inliers(const Homog &H,
                          const std::vector<Keypoint> &ka,
                          const std::vector<Keypoint> &kb,
                          const std::vector<Match> &m,
                          std::vector<uint8_t> &mask)
        {
            const double thresh2 = params::RANSAC_THRESH_PX * params::RANSAC_THRESH_PX;
            mask.assign(m.size(), 0);
            int count = 0;
            for (size_t i = 0; i < m.size(); ++i)
            {
                double x, y;
                if (!apply_h(H, kb[m[i].ib].x, kb[m[i].ib].y, x, y))
                    continue;
                const double dx = x - ka[m[i].ia].x;
                const double dy = y - ka[m[i].ia].y;
                if (dx * dx + dy * dy < thresh2)
                {
                    mask[i] = 1;
                    ++count;
                }
            }
            return count;
        }

    } // namespace

    Homog estimate_homography(const std::vector<Keypoint> &ka,
                              const std::vector<Keypoint> &kb,
                              const std::vector<Match> &m,
                              int &n_inliers,
                              std::vector<uint8_t> *inlier_mask)
    {
        Homog bestH;
        n_inliers = 0;
        std::vector<uint8_t> best_mask(m.size(), 0), mask;
        if (m.size() >= 4)
        {
            const SampleSet samples = generate_samples(static_cast<int>(m.size()), params::RANSAC_ITERS, params::RANSAC_SEED);
            for (int s = 0; s < samples.n_samples; ++s)
            {
                double src[4][2], dst[4][2];
                for (int j = 0; j < 4; ++j)
                {
                    const Match &mm = m[samples.idx[s * 4 + j]];
                    src[j][0] = kb[mm.ib].x;
                    src[j][1] = kb[mm.ib].y;
                    dst[j][0] = ka[mm.ia].x;
                    dst[j][1] = ka[mm.ia].y;
                }
                Homog H;
                if (is_degenerate4(src) || is_degenerate4(dst) || !solve_dlt_4pt(src, dst, H))
                    continue;
                const int count = count_inliers(H, ka, kb, m, mask);
                if (count > n_inliers) // strict: ties keep the lowest hypothesis index
                {
                    n_inliers = count;
                    bestH = H;
                    best_mask.swap(mask);
                }
            }
        }

        // Least-squares refit on the inliers, repeated while the inlier set
        // grows. A refit that loses inliers is rejected, so the result is never
        // worse than the best minimal-sample hypothesis.
        for (int round = 0; round < params::REFIT_ROUNDS && n_inliers >= 4; ++round)
        {
            std::vector<double> src_xy, dst_xy;
            for (size_t i = 0; i < m.size(); ++i)
            {
                if (!best_mask[i])
                    continue;
                src_xy.push_back(kb[m[i].ib].x);
                src_xy.push_back(kb[m[i].ib].y);
                dst_xy.push_back(ka[m[i].ia].x);
                dst_xy.push_back(ka[m[i].ia].y);
            }
            Homog refined;
            if (!refit_dlt_normalized(src_xy, dst_xy, refined))
                break;
            const int count = count_inliers(refined, ka, kb, m, mask);
            if (count < n_inliers)
                break;
            const bool grew = count > n_inliers;
            bestH = refined;
            n_inliers = count;
            best_mask.swap(mask);
            if (!grew)
                break;
        }
        if (inlier_mask)
            *inlier_mask = best_mask;
        return bestH;
    }

} // namespace pan
