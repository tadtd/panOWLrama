#include "v0_sequential.h"
#include "image_io.h"
#include "params.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace pan
{

    ImageF to_gray_blur(const Image &rgb, ImageF &tmp)
    {
        ImageF gray = make_imagef(rgb.w, rgb.h);
        tmp = make_imagef(rgb.w, rgb.h);
        ImageF out = make_imagef(rgb.w, rgb.h);
        if (rgb.w <= 0 || rgb.h <= 0 || rgb.c < 3)
            return out;

        for (int y = 0; y < rgb.h; ++y)
        {
            for (int x = 0; x < rgb.w; ++x)
            {
                const size_t p = static_cast<size_t>(idx(x, y, rgb.w)) * rgb.c;
                gray.data[idx(x, y, rgb.w)] = 0.299f * rgb.data[p] + 0.587f * rgb.data[p + 1] + 0.114f * rgb.data[p + 2];
            }
        }

        constexpr int K = params::BLUR_KERNEL;
        constexpr int R = K / 2;
        std::array<float, K> kernel{};
        float sum = 0.0f;
        for (int i = -R; i <= R; ++i)
        {
            const float v = std::exp(-(i * i) / (2.0f * params::BLUR_SIGMA * params::BLUR_SIGMA));
            kernel[i + R] = v;
            sum += v;
        }
        for (float &v : kernel)
            v /= sum;

        for (int y = 0; y < rgb.h; ++y)
        {
            for (int x = 0; x < rgb.w; ++x)
            {
                float acc = 0.0f;
                for (int k = -R; k <= R; ++k)
                {
                    const int xx = std::clamp(x + k, 0, rgb.w - 1);
                    acc += kernel[k + R] * gray.data[idx(xx, y, rgb.w)];
                }
                tmp.data[idx(x, y, rgb.w)] = acc;
            }
        }
        for (int y = 0; y < rgb.h; ++y)
        {
            for (int x = 0; x < rgb.w; ++x)
            {
                float acc = 0.0f;
                for (int k = -R; k <= R; ++k)
                {
                    const int yy = std::clamp(y + k, 0, rgb.h - 1);
                    acc += kernel[k + R] * tmp.data[idx(x, yy, rgb.w)];
                }
                out.data[idx(x, y, rgb.w)] = acc;
            }
        }
        return out;
    }

} // namespace pan
