/**
 * @file params.h
 * @brief Every parameter of the pipeline, identical in all versions so that timings are comparable.
 *
 * Authors: Đỗ Tiến Đạt (23120119); the parameters of each stage were chosen by its owner
 *          (Đàm Tiến Đạt (23120118): stages 1-2, Tống Thanh Phúc (23120158): stages 3-4).
 * References:
 */

#pragma once

#include <cstdint>
#include <iosfwd>

namespace pan::params
{
  // Stage 1: grayscale + Gaussian blur
  constexpr int BLUR_KERNEL = 7;
  constexpr float BLUR_SIGMA = 1.2f;

  // Stage 2: Harris corners, NMS, top-K
  constexpr int HARRIS_WINDOW = 5;
  constexpr float HARRIS_K = 0.04f;
  constexpr float HARRIS_REL_THRESH = 1.0e-4f;
  constexpr int NMS_RADIUS = 4;
  constexpr int BORDER_MARGIN = 16;
  constexpr int MAX_KEYPOINTS = 2000;

  // Stage 3: orientation + rotated BRIEF
  constexpr int DESC_PATCH_RADIUS = 15;
  constexpr int DESC_BITS = 256;
  constexpr int DESC_WORDS = 8;
  constexpr int ANGLE_BINS = 30;
  constexpr int PATTERN_RADIUS = 13;
  constexpr uint64_t PATTERN_SEED = 0x4f52424f574cULL;

  // Stage 4: ratio test d1 < (RATIO_NUM / RATIO_DEN) * d2, done in integers
  constexpr int RATIO_NUM = 3;
  constexpr int RATIO_DEN = 4;

  // Stage 5: RANSAC + refit
  constexpr int RANSAC_ITERS = 1024;
  constexpr float RANSAC_THRESH_PX = 3.0f;
  constexpr uint64_t RANSAC_SEED = 0x70616e4f574cULL;
  constexpr int REFIT_ROUNDS = 5;
  // A homography from fewer inliers than this is not trusted: a random 4-point
  // sample plus one lucky match already scores 5.
  constexpr int MIN_INLIERS = 12;

  // Stage 6 and program
  constexpr int MAX_CANVAS_PIXELS = 80 * 1000 * 1000;
  constexpr int DEFAULT_RUNS = 5;

  // Documented in src/common/params.cpp.
  void print_params(std::ostream &os);

} // namespace pan::params
