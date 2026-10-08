#include "v0_sequential.h"
#include "homography_math.h"
#include "params.h"
#include "ransac_samples.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace pan
{

    Homog estimate_homography(const std::vector<Keypoint> &ka,
                              const std::vector<Keypoint> &kb,
                              const std::vector<Match> &m,
                              int &n_inliers,
                              std::vector<uint8_t> *inlier_mask)
    {
        Homog bestH;
        n_inliers = 0;
        if (inlier_mask)
            inlier_mask->assign(m.size(), 0);
        if (m.size() < 4)
            return bestH;

        const SampleSet samples = generate_samples(static_cast<int>(m.size()), params::RANSAC_ITERS, params::RANSAC_SEED);
        std::vector<uint8_t> best_mask(m.size(), 0);
        const float thresh2 = params::RANSAC_THRESH_PX * params::RANSAC_THRESH_PX;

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
            if (is_degenerate4(src) || is_degenerate4(dst))
                continue;
            Homog H;
            if (!solve_dlt_4pt(src, dst, H))
                continue;
            int count = 0;
            std::vector<uint8_t> mask(m.size(), 0);
            for (size_t i = 0; i < m.size(); ++i)
            {
                const auto &mm = m[i];
                double x, y;
                if (!apply_h(H, kb[mm.ib].x, kb[mm.ib].y, x, y))
                    continue;
                const double dx = x - ka[mm.ia].x;
                const double dy = y - ka[mm.ia].y;
                if (dx * dx + dy * dy < thresh2)
                {
                    mask[i] = 1;
                    ++count;
                }
            }
            if (count > n_inliers)
            {
                n_inliers = count;
                bestH = H;
                best_mask.swap(mask);
            }
        }

        if (n_inliers >= 4)
        {
            std::vector<double> src_xy, dst_xy;
            src_xy.reserve(static_cast<size_t>(n_inliers) * 2);
            dst_xy.reserve(static_cast<size_t>(n_inliers) * 2);
            for (size_t i = 0; i < m.size(); ++i)
            {
                if (!best_mask[i])
                    continue;
                const auto &mm = m[i];
                src_xy.push_back(kb[mm.ib].x);
                src_xy.push_back(kb[mm.ib].y);
                dst_xy.push_back(ka[mm.ia].x);
                dst_xy.push_back(ka[mm.ia].y);
            }
            Homog refined;
            if (refit_dlt_normalized(src_xy, dst_xy, refined))
                bestH = refined;
        }
        if (inlier_mask)
            *inlier_mask = best_mask;
        return bestH;
    }

} // namespace pan
