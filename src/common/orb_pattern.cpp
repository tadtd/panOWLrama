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
        float uniform01(Rng &rng)
        {
            return (static_cast<double>(rng.next_u32()) + 0.5) / 4294967296.0;
        }

        int gaussian_coord(Rng &rng)
        {
            const float u1 = std::max(1.0e-7f, uniform01(rng));
            const float u2 = uniform01(rng);
            const float r = std::sqrt(-2.0f * std::log(u1));
            const float theta = 6.2831853071795864769f * u2;
            const int v = static_cast<int>(std::lround(r * std::cos(theta) * 5.0f));
            return std::clamp(v, -params::PATTERN_RADIUS, params::PATTERN_RADIUS);
        }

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

    const PatternTable &get_pattern_table()
    {
        static const PatternTable table = build_table();
        return table;
    }

} // namespace pan
