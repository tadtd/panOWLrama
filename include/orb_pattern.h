/**
 * @file orb_pattern.h
 * @brief Fixed BRIEF sampling pattern, pre-rotated into ANGLE_BINS orientations.
 *
 * Authors: Tống Thanh Phúc (23120158)
 * References:
 */

#pragma once

#include "common.h"

#include <array>

namespace pan
{
    // One binary test: compare the intensity at offset (x1, y1) with (x2, y2) from the keypoint.
    struct PatternPair
    {
        int x1 = 0;
        int y1 = 0;
        int x2 = 0;
        int y2 = 0;
    };

    // [orientation bin][bit] -> test pair.
    using PatternTable = std::array<std::array<PatternPair, 256>, 30>;

    // Documented in src/common/orb_pattern.cpp.
    int angle_to_bin(float theta_rad);
    const PatternTable &get_pattern_table();

} // namespace pan
