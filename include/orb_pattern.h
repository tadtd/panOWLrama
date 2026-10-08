#pragma once

#include "common.h"

#include <array>

namespace pan
{
    struct PatternPair
    {
        int x1 = 0;
        int y1 = 0;
        int x2 = 0;
        int y2 = 0;
    };

    using PatternTable = std::array<std::array<PatternPair, 256>, 30>;

    int angle_to_bin(float theta_rad);
    const PatternTable &get_pattern_table();

} // namespace pan
