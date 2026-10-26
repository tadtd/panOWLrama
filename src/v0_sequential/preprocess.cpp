/**
 * @file preprocess.cpp
 * @brief Stage 1 of V0: RGB to grayscale and separable Gaussian blur.
 *
 * Authors: Đàm Tiến Đạt (23120118)
 * References:
 *   - ITU-R Recommendation BT.601 (luma weights 0.299, 0.587, 0.114).
 */

#include "v0_sequential.h"
#include "image_io.h"
#include "params.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace pan
{

    /**
     * @brief Converts an RGB image to grayscale and blurs it with a separable Gaussian.
     *
     * gray = 0.299 R + 0.587 G + 0.114 B. The blur uses a normalized kernel of
     * params::BLUR_KERNEL taps (sigma params::BLUR_SIGMA), applied as a horizontal pass
     * into tmp and then a vertical pass into the result, with clamped borders. This is
     * the same as the 2D convolution, with 2 * 7 instead of 7 * 7 taps per pixel.
     *
     * @param rgb  input image, 8-bit, at least 3 channels
     * @param tmp  scratch image for the horizontal pass (resized here)
     * @return     blurred grayscale image of the same size (all zero if rgb is empty)
     */
    ImageF to_gray_blur(const Image &rgb, ImageF &tmp)
    {
        ImageF gray = make_imagef(rgb.w, rgb.h);
        tmp = make_imagef(rgb.w, rgb.h);
        ImageF out = make_imagef(rgb.w, rgb.h);
        if (rgb.w <= 0 || rgb.h <= 0 || rgb.c < 3)
            return out;

        // Grayscale (BT.601 luma weights).
        for (int y = 0; y < rgb.h; ++y)
        {
            for (int x = 0; x < rgb.w; ++x)
            {
                const size_t p = static_cast<size_t>(idx(x, y, rgb.w)) * rgb.c;
                gray.data[idx(x, y, rgb.w)] = 0.299f * rgb.data[p] + 0.587f * rgb.data[p + 1] + 0.114f * rgb.data[p + 2];
            }
        }

        // 1D Gaussian weights, normalized to sum to 1.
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

        // Horizontal pass: gray -> tmp.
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
        // Vertical pass: tmp -> out.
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
