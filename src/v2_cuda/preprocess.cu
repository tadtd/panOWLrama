/**
 * @file preprocess.cu
 * @brief Stage 1 of V2: grayscale conversion fused with the horizontal blur in one
 *        shared-memory tile kernel, and a tiled vertical blur (gray_blur_tiled), with the blur
 *        weights in constant memory.
 *
 * Authors: Đàm Tiến Đạt
 * References:
 *   - ITU-R Recommendation BT.601 (luma weights).
 *   - D. B. Kirk and W. W. Hwu, "Programming Massively Parallel Processors", 4th ed., Morgan Kaufmann,
 *     2022, ch. 7 "Convolution" (tiled convolution with halo cells, constant memory for the filter).
 */

#include "gpu_context.h"
#include "hd_math.h"
#include "params.h"
#include "v2_cuda.h"

namespace pan
{
    namespace
    {
        const char *const STAGE = "preprocess";
        constexpr int TX = BLOCK_2D_X;
        constexpr int TY = BLOCK_2D_Y;
        constexpr int R = params::BLUR_KERNEL / 2; // blur radius (3)
    }

    // Blur weights; every thread of a warp reads the same tap at the same time.
    __constant__ float c_blur[params::BLUR_KERNEL];

    /**
     * @brief Converts a row tile of RGB to gray once in shared memory (with a 3 px halo, clamped
     *        columns) and blurs it horizontally from there, one output pixel per thread.
     *
     * Gray uses V1's expression and the taps are summed in V1's order k = -R..R with clamped
     * columns, so the output is bit-identical to gray_kernel followed by blur_h_kernel.
     *
     * @param rgb  input pixels with c >= 3 channels
     * @param out  output, horizontally blurred gray image
     * @param w    image width in pixels
     * @param h    image height in pixels
     * @param c    number of input channels
     */
    __global__ void gray_blur_h_kernel(const uint8_t *__restrict__ rgb, float *__restrict__ out, int w, int h, int c)
    {
        constexpr int SW = TX + 2 * R;
        __shared__ float s[TY][SW];
        const int tid = threadIdx.y * TX + threadIdx.x;
        const int x0 = blockIdx.x * TX - R;
        for (int k = tid; k < TY * SW; k += TX * TY)
        {
            const int ly = k / SW, lx = k % SW;
            const int gy = blockIdx.y * TY + ly;
            if (gy < h)
            {
                const size_t p = static_cast<size_t>(idx(hd_clamp(x0 + lx, 0, w - 1), gy, w)) * c;
                s[ly][lx] = 0.299f * rgb[p] + 0.587f * rgb[p + 1] + 0.114f * rgb[p + 2];
            }
        }
        __syncthreads();
        const int x = thread_x();
        const int y = thread_y();
        if (x >= w || y >= h)
            return;
        float acc = 0.0f;
        for (int k = -R; k <= R; ++k)
            acc += c_blur[k + R] * s[threadIdx.y][threadIdx.x + R + k];
        out[idx(x, y, w)] = acc;
    }

    /**
     * @brief Vertical blur from a shared-memory tile with a 3 px halo above and below (clamped
     *        rows), one output pixel per thread; bit-identical to V1's blur_v_kernel.
     *
     * @param in   horizontally blurred image
     * @param out  output, blurred image
     * @param w    image width in pixels
     * @param h    image height in pixels
     */
    __global__ void blur_v_tiled_kernel(const float *__restrict__ in, float *__restrict__ out, int w, int h)
    {
        constexpr int SH = TY + 2 * R;
        __shared__ float s[SH][TX];
        const int tid = threadIdx.y * TX + threadIdx.x;
        const int y0 = blockIdx.y * TY - R;
        for (int k = tid; k < SH * TX; k += TX * TY)
        {
            const int ly = k / TX, lx = k % TX;
            const int gx = blockIdx.x * TX + lx;
            if (gx < w)
                s[ly][lx] = in[idx(gx, hd_clamp(y0 + ly, 0, h - 1), w)];
        }
        __syncthreads();
        const int x = thread_x();
        const int y = thread_y();
        if (x >= w || y >= h)
            return;
        float acc = 0.0f;
        for (int k = -R; k <= R; ++k)
            acc += c_blur[k + R] * s[threadIdx.y + R + k][threadIdx.x];
        out[idx(x, y, w)] = acc;
    }

    /**
     * @brief Runs stage 1 of V2 on one image: img.rgb -> img.tmp -> img.blur. img.gray is not
     *        written (no later stage reads it). With gray_blur_tiled off this is v1_preprocess.
     *
     * @param img  image whose rgb buffer is filled
     * @param opt  V2 switches (gray_blur_tiled)
     */
    void v2_preprocess(GpuImage &img, const V2Options &opt)
    {
        if (!opt.gray_blur_tiled)
        {
            v1_preprocess(img);
            return;
        }
        static bool weights_ready = false;
        if (!weights_ready)
        {
            float weights[params::BLUR_KERNEL];
            gaussian_weights(weights);
            CUDA_CHECK(cudaMemcpyToSymbol(c_blur, weights, sizeof(weights)));
            weights_ready = true;
        }
        const int w = img.w, h = img.h, c = img.c;
        const unsigned long long n = static_cast<unsigned long long>(w) * h;
        const dim3 grid = grid_2d(w, h);
        const dim3 block(TX, TY);
        const unsigned long long blocks = static_cast<unsigned long long>(grid.x) * grid.y;
        run_kernel(STAGE, "gray_blur_h_kernel", blocks * TY * (TX + 2 * R) * 3, n * sizeof(float), [&]()
                   { gray_blur_h_kernel<<<grid, block>>>(img.rgb.data(), img.tmp.data(), w, h, c); });
        run_kernel(STAGE, "blur_v_tiled_kernel", blocks * (TY + 2 * R) * TX * sizeof(float), n * sizeof(float), [&]()
                   { blur_v_tiled_kernel<<<grid, block>>>(img.tmp.data(), img.blur.data(), w, h); });
    }

} // namespace pan
