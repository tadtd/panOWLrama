#include "v0_sequential.h"
#include "homography_math.h"
#include "image_io.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace pan
{
    namespace
    {
        bool bilinear(const Image &img, double x, double y, double rgb[3])
        {
            if (x < 0.0 || y < 0.0 || x > img.w - 1.0 || y > img.h - 1.0)
                return false;
            const int x0 = static_cast<int>(std::floor(x));
            const int y0 = static_cast<int>(std::floor(y));
            const int x1 = std::min(x0 + 1, img.w - 1);
            const int y1 = std::min(y0 + 1, img.h - 1);
            const double tx = x - x0;
            const double ty = y - y0;
            for (int c = 0; c < 3; ++c)
            {
                const double v00 = img.data[static_cast<size_t>(idx(x0, y0, img.w)) * img.c + c];
                const double v10 = img.data[static_cast<size_t>(idx(x1, y0, img.w)) * img.c + c];
                const double v01 = img.data[static_cast<size_t>(idx(x0, y1, img.w)) * img.c + c];
                const double v11 = img.data[static_cast<size_t>(idx(x1, y1, img.w)) * img.c + c];
                rgb[c] = (1.0 - tx) * (1.0 - ty) * v00 + tx * (1.0 - ty) * v10 + (1.0 - tx) * ty * v01 + tx * ty * v11;
            }
            return true;
        }

        int border_weight(double x, double y, int w, int h)
        {
            const int d = static_cast<int>(std::floor(std::min(std::min(x, w - 1.0 - x), std::min(y, h - 1.0 - y))));
            return std::max(1, d + 1);
        }

    } // namespace

    Image warp_blend(const Image &A, const Image &B, const Homog &H)
    {
        int W = 0, Hout = 0, ox = 0, oy = 0;
        if (!compute_canvas(H, A.w, A.h, B.w, B.h, W, Hout, ox, oy))
            return A;
        Homog inv;
        if (!invert3x3(H, inv))
            return A;
        Image out = make_image(W, Hout, 3);
        for (int y = 0; y < Hout; ++y)
        {
            for (int x = 0; x < W; ++x)
            {
                const double wx = x - ox;
                const double wy = y - oy;
                bool va = wx >= 0.0 && wy >= 0.0 && wx <= A.w - 1.0 && wy <= A.h - 1.0;
                double ca[3] = {}, cb[3] = {};
                if (va)
                {
                    const int ax = static_cast<int>(std::round(wx));
                    const int ay = static_cast<int>(std::round(wy));
                    const size_t p = static_cast<size_t>(idx(std::clamp(ax, 0, A.w - 1), std::clamp(ay, 0, A.h - 1), A.w)) * A.c;
                    ca[0] = A.data[p];
                    ca[1] = A.data[p + 1];
                    ca[2] = A.data[p + 2];
                }
                double bx = 0.0, by = 0.0;
                bool vb = apply_h(inv, wx, wy, bx, by) && bilinear(B, bx, by, cb);
                const size_t op = static_cast<size_t>(idx(x, y, W)) * 3;
                if (va && vb)
                {
                    const int wa = border_weight(wx, wy, A.w, A.h);
                    const int wb = border_weight(bx, by, B.w, B.h);
                    for (int c = 0; c < 3; ++c)
                        out.data[op + c] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround((wa * ca[c] + wb * cb[c]) / (wa + wb))), 0, 255));
                }
                else if (va)
                {
                    for (int c = 0; c < 3; ++c)
                        out.data[op + c] = static_cast<uint8_t>(ca[c]);
                }
                else if (vb)
                {
                    for (int c = 0; c < 3; ++c)
                        out.data[op + c] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(cb[c])), 0, 255));
                }
            }
        }
        return out;
    }

} // namespace pan
