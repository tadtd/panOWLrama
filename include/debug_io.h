/**
 * @file debug_io.h
 * @brief Debug overlays and dumps of intermediate results.
 *
 * Authors: Đỗ Tiến Đạt (23120119)
 * References:
 */

#pragma once

#include "common.h"

#include <string>
#include <vector>

namespace pan
{
  // Documented in src/common/debug_io.cpp.
  // Overlays for visual checks.
  void draw_keypoints(Image &img, const std::vector<Keypoint> &kps);
  Image draw_matches(const Image &A, const Image &B,
                     const std::vector<Keypoint> &kpsA,
                     const std::vector<Keypoint> &kpsB,
                     const std::vector<Match> &matches,
                     const std::vector<uint8_t> &inlier_mask);

  // Binary and text dumps (golden data for comparing versions stage by stage).
  bool dump_keypoints(const std::string &path, const std::vector<Keypoint> &kps);
  bool dump_descriptors(const std::string &path, const std::vector<Desc> &desc);
  bool dump_matches(const std::string &path, const std::vector<Match> &matches);
  bool dump_homography(const std::string &path, const Homog &H);
  bool dump_stage_summary(const std::string &path, const DebugData &debug);
  bool dump_debug_outputs(const std::string &dir, const Image &A, const Image &B,
                          const Image &pano, const DebugData &debug);

} // namespace pan
