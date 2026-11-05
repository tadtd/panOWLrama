/**
 * @file params.cpp
 * @brief Prints the parameters of params.h.
 *
 * Authors: Đỗ Tiến Đạt (23120119)
 * References:
 */

#include "params.h"

#include <ostream>

namespace pan::params
{
    /**
     * @brief Prints all parameters on one line; logged on every run.
     *
     * @param os  output stream
     */
    void print_params(std::ostream &os)
    {
        os << "params"
           << ",blur_kernel=" << BLUR_KERNEL
           << ",blur_sigma=" << BLUR_SIGMA
           << ",harris_window=" << HARRIS_WINDOW
           << ",harris_k=" << HARRIS_K
           << ",harris_rel_thresh=" << HARRIS_REL_THRESH
           << ",nms_radius=" << NMS_RADIUS
           << ",border_margin=" << BORDER_MARGIN
           << ",max_keypoints=" << MAX_KEYPOINTS
           << ",desc_patch_radius=" << DESC_PATCH_RADIUS
           << ",angle_bins=" << ANGLE_BINS
           << ",ratio=" << RATIO_NUM << "/" << RATIO_DEN
           << ",ransac_iters=" << RANSAC_ITERS
           << ",ransac_thresh_px=" << RANSAC_THRESH_PX
           << ",refit_rounds=" << REFIT_ROUNDS
           << ",min_inliers=" << MIN_INLIERS
           << '\n';
    }

} // namespace pan::params
