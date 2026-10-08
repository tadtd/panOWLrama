#include "v0_sequential.h"
#include "orb_pattern.h"
#include "params.h"

#include <cmath>

namespace pan
{
    void describe(const ImageF &blurred, std::vector<Keypoint> &kps, std::vector<Desc> &out)
    {
        out.clear();
        out.resize(kps.size());
        const auto &table = get_pattern_table();
        const int w = blurred.w;
        for (size_t i = 0; i < kps.size(); ++i)
        {
            auto &kp = kps[i];
            float m10 = 0.0f, m01 = 0.0f;
            for (int dy = -params::DESC_PATCH_RADIUS; dy <= params::DESC_PATCH_RADIUS; ++dy)
            {
                for (int dx = -params::DESC_PATCH_RADIUS; dx <= params::DESC_PATCH_RADIUS; ++dx)
                {
                    if (dx * dx + dy * dy > params::DESC_PATCH_RADIUS * params::DESC_PATCH_RADIUS)
                        continue;
                    const float v = blurred.data[idx(kp.x + dx, kp.y + dy, w)];
                    m10 += dx * v;
                    m01 += dy * v;
                }
            }
            kp.angle_bin = angle_to_bin(std::atan2(m01, m10));
            Desc d{};
            const auto &patt = table[kp.angle_bin];
            for (int bit = 0; bit < params::DESC_BITS; ++bit)
            {
                const auto &p = patt[bit];
                const float a = blurred.data[idx(kp.x + p.x1, kp.y + p.y1, w)];
                const float b = blurred.data[idx(kp.x + p.x2, kp.y + p.y2, w)];
                if (a < b)
                    d.w[bit / 32] |= (1u << (bit % 32));
            }
            out[i] = d;
        }
    }

} // namespace pan
