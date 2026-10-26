/**
 * @file homography_math.h
 * @brief 3x3 homography math shared by every version (DLT, refit, inverse, canvas).
 *
 * Authors: Đỗ Tiến Đạt (23120119)
 * References:
 */

#pragma once

#include "common.h"

#include <vector>

namespace pan
{
  // Documented in src/common/homography_math.cpp.
  bool invert3x3(const Homog &H, Homog &inv);
  bool apply_h(const Homog &H, double x, double y, double &xo, double &yo);
  bool solve_dlt_4pt(const double src[4][2], const double dst[4][2], Homog &H);
  bool is_degenerate4(const double pts[4][2]);
  bool refit_dlt_normalized(const std::vector<double> &src_xy,
                            const std::vector<double> &dst_xy,
                            Homog &H);
  void transform_corners(const Homog &H, int w, int h, double out[4][2]);
  bool compute_canvas(const Homog &H, int wa, int ha, int wb, int hb,
                      int &W, int &Hout, int &ox, int &oy);
  double corner_error(const Homog &A, const Homog &B, int w, int h);

} // namespace pan
