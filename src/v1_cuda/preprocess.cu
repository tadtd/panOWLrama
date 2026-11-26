/**
 * @file preprocess.cu
 * @brief Stage 1 of V1: RGB to grayscale and separable Gaussian blur, one thread per pixel.
 *
 * Authors: Đàm Tiến Đạt
 * References:
 *   - ITU-R Recommendation BT.601 (luma weights 0.299, 0.587, 0.114).
 */

#include "gpu_context.h"
#include "hd_math.h"
#include "params.h"

namespace pan
{
    namespace
    {
        const char *const STAGE = "preprocess";
    }

    /**
     * @brief Converts one RGB pixel to grayscale per thread, with the same expression as V0.
     *
     * @param rgb   interleaved 8-bit input
     * @param gray  output image, w * h floats
     * @param w     image width in pixels
     * @param h     image height in pixels
     * @param c     channels of rgb, at least 3
     */
    __global__ void gray_kernel(const uint8_t *rgb, float *gray, int w, int h, int c)
    {
        const int x = thread_x();
        const int y = thread_y();
        if (x >= w || y >= h)
            return;
        const size_t p = static_cast<size_t>(idx(x, y, w)) * c;
        gray[idx(x, y, w)] = 0.299f * rgb[p] + 0.587f * rgb[p + 1] + 0.114f * rgb[p + 2];
    }

    /**
     * @brief Horizontal blur pass: one thread per output pixel, with clamped reads at the borders.
     *
     * @param in       input image, w * h floats
     * @param out      output image, w * h floats
     * @param w        image width in pixels
     * @param h        image height in pixels
     * @param weights  normalized Gaussian weights
     */
    __global__ void blur_h_kernel(const float *in, float *out, int w, int h, BlurWeights weights)
    {
        const int x = thread_x();
        const int y = thread_y();
        if (x >= w || y >= h)
            return;
        const int R = params::BLUR_KERNEL / 2;
        float acc = 0.0f;
        for (int k = -R; k <= R; ++k)
        {
            const int xx = hd_clamp(x + k, 0, w - 1);
            acc += weights.w[k + R] * in[idx(xx, y, w)];
        }
        out[idx(x, y, w)] = acc;
    }

    /**
     * @brief Vertical blur pass: one thread per output pixel, with clamped reads at the borders.
     *
     * @param in       input image, w * h floats
     * @param out      output image, w * h floats
     * @param w        image width in pixels
     * @param h        image height in pixels
     * @param weights  normalized Gaussian weights
     */
    __global__ void blur_v_kernel(const float *in, float *out, int w, int h, BlurWeights weights)
    {
        const int x = thread_x();
        const int y = thread_y();
        if (x >= w || y >= h)
            return;
        const int R = params::BLUR_KERNEL / 2;
        float acc = 0.0f;
        for (int k = -R; k <= R; ++k)
        {
            const int yy = hd_clamp(y + k, 0, h - 1);
            acc += weights.w[k + R] * in[idx(x, yy, w)];
        }
        out[idx(x, y, w)] = acc;
    }

    /**
     * @brief Runs stage 1 on one image. The result is written to img.blur.
     *
     * @param img  image whose pixels were uploaded to img.rgb
     */
    void v1_preprocess(GpuImage &img)
    {
        const int w = img.w, h = img.h, c = img.c;
        const unsigned long long n = static_cast<unsigned long long>(w) * h;
        const dim3 grid = grid_2d(w, h);
        const dim3 block(BLOCK_2D_X, BLOCK_2D_Y);

        BlurWeights weights;
        gaussian_weights(weights.w);

        run_kernel(STAGE, "gray_kernel", n * 3, n * sizeof(float), [&]()
                   { gray_kernel<<<grid, block>>>(img.rgb.data(), img.gray.data(), w, h, c); });
        run_kernel(STAGE, "blur_h_kernel", n * params::BLUR_KERNEL * sizeof(float), n * sizeof(float), [&]()
                   { blur_h_kernel<<<grid, block>>>(img.gray.data(), img.tmp.data(), w, h, weights); });
        run_kernel(STAGE, "blur_v_kernel", n * params::BLUR_KERNEL * sizeof(float), n * sizeof(float), [&]()
                   { blur_v_kernel<<<grid, block>>>(img.tmp.data(), img.blur.data(), w, h, weights); });
    }

} // namespace pan
