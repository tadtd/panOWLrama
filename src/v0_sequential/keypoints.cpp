#include "v0_sequential.h"
#include "image_io.h"
#include "params.h"

#include <algorithm>
#include <cmath>

namespace pan
{
    std::vector<Keypoint> detect(const ImageF &blurred)
    {
        const int w = blurred.w, h = blurred.h;
        std::vector<Keypoint> out;
        if (w <= 2 * params::BORDER_MARGIN || h <= 2 * params::BORDER_MARGIN)
            return out;

        ImageF ix = make_imagef(w, h), iy = make_imagef(w, h), resp = make_imagef(w, h);
        for (int y = 1; y < h - 1; ++y)
        {
            for (int x = 1; x < w - 1; ++x)
            {
                const float gx = -blurred.data[idx(x - 1, y - 1, w)] + blurred.data[idx(x + 1, y - 1, w)] - 2.0f * blurred.data[idx(x - 1, y, w)] + 2.0f * blurred.data[idx(x + 1, y, w)] - blurred.data[idx(x - 1, y + 1, w)] + blurred.data[idx(x + 1, y + 1, w)];
                const float gy = -blurred.data[idx(x - 1, y - 1, w)] - 2.0f * blurred.data[idx(x, y - 1, w)] - blurred.data[idx(x + 1, y - 1, w)] + blurred.data[idx(x - 1, y + 1, w)] + 2.0f * blurred.data[idx(x, y + 1, w)] + blurred.data[idx(x + 1, y + 1, w)];
                ix.data[idx(x, y, w)] = gx;
                iy.data[idx(x, y, w)] = gy;
            }
        }

        const int R = params::HARRIS_WINDOW / 2;
        float max_r = 0.0f;
        for (int y = params::BORDER_MARGIN; y < h - params::BORDER_MARGIN; ++y)
        {
            for (int x = params::BORDER_MARGIN; x < w - params::BORDER_MARGIN; ++x)
            {
                float sxx = 0.0f, syy = 0.0f, sxy = 0.0f;
                for (int yy = y - R; yy <= y + R; ++yy)
                    for (int xx = x - R; xx <= x + R; ++xx)
                    {
                        const float gx = ix.data[idx(xx, yy, w)];
                        const float gy = iy.data[idx(xx, yy, w)];
                        sxx += gx * gx;
                        syy += gy * gy;
                        sxy += gx * gy;
                    }
                const float det = sxx * syy - sxy * sxy;
                const float tr = sxx + syy;
                const float rscore = det - params::HARRIS_K * tr * tr;
                resp.data[idx(x, y, w)] = rscore;
                max_r = std::max(max_r, rscore);
            }
        }
        if (max_r <= 0.0f)
            return out;
        const float thresh = max_r * params::HARRIS_REL_THRESH;
        std::vector<Keypoint> candidates;
        for (int y = params::BORDER_MARGIN; y < h - params::BORDER_MARGIN; ++y)
        {
            for (int x = params::BORDER_MARGIN; x < w - params::BORDER_MARGIN; ++x)
            {
                const float s = resp.data[idx(x, y, w)];
                if (s < thresh)
                    continue;
                bool keep = true;
                const int center = idx(x, y, w);
                for (int yy = y - params::NMS_RADIUS; yy <= y + params::NMS_RADIUS && keep; ++yy)
                {
                    for (int xx = x - params::NMS_RADIUS; xx <= x + params::NMS_RADIUS; ++xx)
                    {
                        if (xx == x && yy == y)
                            continue;
                        const int j = idx(xx, yy, w);
                        const float other = resp.data[j];
                        if (other > s || (other == s && j < center))
                        {
                            keep = false;
                            break;
                        }
                    }
                }
                if (keep)
                    candidates.push_back({x, y, s, 0});
            }
        }
        auto cmp = [w](const Keypoint &a, const Keypoint &b)
        {
            if (a.score != b.score)
                return a.score > b.score;
            return idx(a.x, a.y, w) < idx(b.x, b.y, w);
        };
        if (static_cast<int>(candidates.size()) > params::MAX_KEYPOINTS)
        {
            std::partial_sort(candidates.begin(), candidates.begin() + params::MAX_KEYPOINTS, candidates.end(), cmp);
            candidates.resize(params::MAX_KEYPOINTS);
        }
        std::sort(candidates.begin(), candidates.end(), cmp);
        return candidates;
    }

} // namespace pan
