/**
 * @file v0_sequential.h
 * @brief Stage functions of the sequential version (V0).
 *
 * Authors: Đàm Tiến Đạt (23120118) (stages 1-2), Tống Thanh Phúc (23120158) (stages 3-4),
 *          Đỗ Tiến Đạt (23120119) (stages 5-6, pipeline)
 * References:
 */

#pragma once

#include "common.h"

#include <vector>

namespace pan
{
  // Documented in src/v0_sequential/*.cpp.
  ImageF to_gray_blur(const Image &rgb, ImageF &tmp);
  std::vector<Keypoint> detect(const ImageF &blurred);
  void describe(const ImageF &blurred, std::vector<Keypoint> &kps, std::vector<Desc> &out);
  int hamming(const Desc &a, const Desc &b);
  std::vector<Match> match_descriptors(const std::vector<Desc> &A, const std::vector<Desc> &B);
  Homog estimate_homography(const std::vector<Keypoint> &ka,
                            const std::vector<Keypoint> &kb,
                            const std::vector<Match> &m,
                            int &n_inliers,
                            std::vector<uint8_t> *inlier_mask = nullptr);
  bool warp_blend(const Image &A, const Image &B, const Homog &H, Image &out);
  // Returns false if no homography was found or the warp failed; debug is filled either way.
  bool run_v0(const Image &A, const Image &B, Image &out, StageTimes &t,
              DebugData *debug = nullptr);

} // namespace pan
