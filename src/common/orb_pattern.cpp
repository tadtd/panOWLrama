/**
 * @file orb_pattern.cpp
 * @brief Fixed BRIEF sampling pattern and its 30 pre-rotated integer tables, shared by every version.
 *
 * Authors: Tống Thanh Phúc (23120158)
 * References:
 *   - M. Calonder, V. Lepetit, C. Strecha and P. Fua, "BRIEF: Binary Robust Independent Elementary Features",
 *     ECCV 2010
 *     (pairs sampled i.i.d. Gaussian around the center, strategy G II, with sigma 5 px).
 *   - E. Rublee, V. Rabaud, K. Konolige and G. Bradski, "ORB: An efficient alternative to SIFT or SURF", ICCV 2011
 *     (pattern pre-rotated to 30 discrete angles).
 *   - G. E. P. Box and M. E. Muller, "A Note on the Generation of Random Normal Deviates", Ann. Math. Statist. 29(2), 1958.
 */

#include "orb_pattern.h"
#include "params.h"
#include "ransac_samples.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace pan
{
    namespace
    {
        // Uniform value in (0, 1) from the shared PRNG.
        float uniform01(Rng &rng)
        {
            return (static_cast<double>(rng.next_u32()) + 0.5) / 4294967296.0;
        }

        // One coordinate ~ N(0, 5^2) (Box-Muller), rounded and clipped to the pattern radius.
        int gaussian_coord(Rng &rng)
        {
            const float u1 = std::max(1.0e-7f, uniform01(rng));
            const float u2 = uniform01(rng);
            const float r = std::sqrt(-2.0f * std::log(u1));
            const float theta = 6.2831853071795864769f * u2;
            const int v = static_cast<int>(std::lround(r * std::cos(theta) * 5.0f));
            return std::clamp(v, -params::PATTERN_RADIUS, params::PATTERN_RADIUS);
        }

        // 256 test pairs with both points Gaussian around the center and inside the pattern disc;
        // the two points of a pair are different. Fixed seed, so the pattern never changes.
        std::array<PatternPair, 256> generate_base()
        {
            std::array<PatternPair, 256> base;
            Rng rng(params::PATTERN_SEED);
            for (auto &p : base)
            {
                do
                {
                    p.x1 = gaussian_coord(rng);
                    p.y1 = gaussian_coord(rng);
                } while (p.x1 * p.x1 + p.y1 * p.y1 > params::PATTERN_RADIUS * params::PATTERN_RADIUS);
                do
                {
                    p.x2 = gaussian_coord(rng);
                    p.y2 = gaussian_coord(rng);
                } while (p.x2 * p.x2 + p.y2 * p.y2 > params::PATTERN_RADIUS * params::PATTERN_RADIUS ||
                         (p.x1 == p.x2 && p.y1 == p.y2));
            }
            return base;
        }

        // Rotates the base pattern to each of the ANGLE_BINS angles and rounds the offsets once,
        // here on the CPU, so every version uses exactly the same integer offsets.
        PatternTable build_table()
        {
            const auto base = generate_base();
            PatternTable table{};
            for (int b = 0; b < params::ANGLE_BINS; ++b)
            {
                const double theta = (2.0 * 3.14159265358979323846 * b) / params::ANGLE_BINS;
                const double c = std::cos(theta);
                const double s = std::sin(theta);
                for (int i = 0; i < params::DESC_BITS; ++i)
                {
                    auto rot = [&](int x, int y, int &xo, int &yo)
                    {
                        xo = static_cast<int>(std::lround(c * x - s * y));
                        yo = static_cast<int>(std::lround(s * x + c * y));
                        xo = std::clamp(xo, -params::PATTERN_RADIUS, params::PATTERN_RADIUS);
                        yo = std::clamp(yo, -params::PATTERN_RADIUS, params::PATTERN_RADIUS);
                    };
                    rot(base[i].x1, base[i].y1, table[b][i].x1, table[b][i].y1);
                    rot(base[i].x2, base[i].y2, table[b][i].x2, table[b][i].y2);
                }
            }
            return table;
        }

    } // namespace

    /**
     * @brief Quantizes an angle in radians (any range) to the nearest of params::ANGLE_BINS bins,
     *        in [0, ANGLE_BINS). Shared so every version uses the same rule.
     */
    int angle_to_bin(float theta_rad)
    {
        constexpr float two_pi = 6.2831853071795864769f;
        float t = std::fmod(theta_rad, two_pi);
        if (t < 0.0f)
            t += two_pi;
        int bin = static_cast<int>(std::floor(t * params::ANGLE_BINS / two_pi + 0.5f));
        if (bin >= params::ANGLE_BINS)
            bin -= params::ANGLE_BINS;
        return bin;
    }

    /**
     * @brief Pre-rotated pattern: table[bin][bit] gives the two sampling offsets of that bit.
     *        Built once on first use; the GPU versions copy this same table to the device.
     */
    const PatternTable &get_pattern_table()
    {
        static const PatternTable table = build_table();
        return table;
    }

} // namespace pan
