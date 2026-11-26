/**
 * @file keypoints.cu
 * @brief Stage 2 of V2: Sobel + Harris in one shared-memory tile kernel (harris_tiled), R_max by
 *        warp shuffle (rmax_shfl) and non-maximum suppression from a shared-memory tile
 *        (nms_tiled). The candidate list, sort and top-K are V1's.
 *
 * Authors: Đàm Tiến Đạt
 * References:
 *   - C. Harris and M. Stephens, "A Combined Corner and Edge Detector", Alvey Vision Conference, 1988.
 *   - D. B. Kirk and W. W. Hwu, "Programming Massively Parallel Processors", 4th ed., Morgan Kaufmann,
 *     2022, ch. 7 "Convolution" (tiled stencils with halo cells).
 *   - NVIDIA, "CUDA C++ Programming Guide", warp shuffle functions.
 */

#include "gpu_context.h"
#include "hd_math.h"
#include "params.h"
#include "v2_cuda.h"

#include <cstring>
#include <thrust/functional.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>
#include <thrust/system/cuda/execution_policy.h>

namespace pan
{
    namespace
    {
        const char *const STAGE = "keypoints";
        constexpr int WARP = 32;
        constexpr unsigned int FULL_MASK = 0xFFFFFFFFu;
        constexpr int TX = BLOCK_2D_X;
        constexpr int TY = BLOCK_2D_Y;
        constexpr int HR = params::HARRIS_WINDOW / 2; // Harris window radius (2)
        constexpr int GX = TX + 2 * HR;               // gradient tile width (36)
        constexpr int GY = TY + 2 * HR;               // gradient tile height (12)
        constexpr int BX = GX + 2;                    // blurred tile width, +1 px Sobel halo per side (38)
        constexpr int BY = GY + 2;                    // blurred tile height (14)
        constexpr int NR = params::NMS_RADIUS;        // NMS radius (4)
        constexpr int NX = TX + 2 * NR;               // response tile width (40)
        constexpr int NY = TY + 2 * NR;               // response tile height (16)

        static_assert(params::BORDER_MARGIN >= HR + 1, "the Harris window must not reach the Sobel border");
        static_assert(params::BORDER_MARGIN >= NR, "the NMS window must stay inside the image");
    }

    /**
     * @brief Computes the Harris response of one pixel per thread from a shared-memory tile:
     *        Sobel, the gradient products and the 5x5 window sums in one kernel.
     *
     * The block loads its blurred tile with a 3 px halo (clamped to the image), computes Ix and
     * Iy once per tile position with V1's expression, stores Ix^2, Iy^2 and IxIy in shared
     * memory, and each thread sums its window in V1's yy, xx order. Every pixel inside the 16 px
     * margin uses only gradients of pixels at least 13 px from the border, where V1's Sobel is
     * not zeroed, so R is bit-identical to V1 and V0. Pixels inside the margin are written 0.
     *
     * @param in    blurred image
     * @param resp  output Harris response
     * @param w     image width in pixels
     * @param h     image height in pixels
     */
    __global__ void harris_tiled_kernel(const float *__restrict__ in, float *__restrict__ resp, int w, int h)
    {
        __shared__ float s_in[BY][BX];
        __shared__ float s_xx[GY][GX];
        __shared__ float s_yy[GY][GX];
        __shared__ float s_xy[GY][GX];
        const int tid = threadIdx.y * TX + threadIdx.x;
        const int x0 = blockIdx.x * TX - HR - 1;
        const int y0 = blockIdx.y * TY - HR - 1;
        for (int k = tid; k < BX * BY; k += TX * TY)
        {
            const int ly = k / BX, lx = k % BX;
            s_in[ly][lx] = in[idx(hd_clamp(x0 + lx, 0, w - 1), hd_clamp(y0 + ly, 0, h - 1), w)];
        }
        __syncthreads();
        for (int k = tid; k < GX * GY; k += TX * TY)
        {
            const int ly = k / GX + 1, lx = k % GX + 1;
            const float gx = -s_in[ly - 1][lx - 1] + s_in[ly - 1][lx + 1] - 2.0f * s_in[ly][lx - 1] + 2.0f * s_in[ly][lx + 1] - s_in[ly + 1][lx - 1] + s_in[ly + 1][lx + 1];
            const float gy = -s_in[ly - 1][lx - 1] - 2.0f * s_in[ly - 1][lx] - s_in[ly - 1][lx + 1] + s_in[ly + 1][lx - 1] + 2.0f * s_in[ly + 1][lx] + s_in[ly + 1][lx + 1];
            s_xx[ly - 1][lx - 1] = gx * gx;
            s_yy[ly - 1][lx - 1] = gy * gy;
            s_xy[ly - 1][lx - 1] = gx * gy;
        }
        __syncthreads();

        const int x = thread_x();
        const int y = thread_y();
        if (x >= w || y >= h)
            return;
        const int margin = params::BORDER_MARGIN;
        if (x < margin || y < margin || x >= w - margin || y >= h - margin)
        {
            resp[idx(x, y, w)] = 0.0f;
            return;
        }
        float sxx = 0.0f, syy = 0.0f, sxy = 0.0f;
        for (int dy = 0; dy < params::HARRIS_WINDOW; ++dy)
            for (int dx = 0; dx < params::HARRIS_WINDOW; ++dx)
            {
                sxx += s_xx[threadIdx.y + dy][threadIdx.x + dx];
                syy += s_yy[threadIdx.y + dy][threadIdx.x + dx];
                sxy += s_xy[threadIdx.y + dy][threadIdx.x + dx];
            }
        const float det = sxx * syy - sxy * sxy;
        const float tr = sxx + syy;
        resp[idx(x, y, w)] = det - params::HARRIS_K * tr * tr;
    }

    /**
     * @brief Computes max(0, max R) over the image: a grid-stride loop per thread, a warp-shuffle
     *        maximum, then one atomicMax per warp on the float bits. Values are clamped to
     *        >= 0 first, where the unsigned bit order is the value order. The maximum is exact
     *        whatever the order, so it equals thrust::reduce with init 0.
     *
     * @param resp  Harris response
     * @param n     number of pixels
     * @param out   bits of the maximum, set to 0 by the host
     */
    __global__ void rmax_shfl_kernel(const float *__restrict__ resp, int n, unsigned int *out)
    {
        float m = 0.0f;
        for (int i = thread_1d(); i < n; i += gridDim.x * blockDim.x)
        {
            const float v = resp[i];
            if (v > m)
                m = v;
        }
        for (int offset = WARP / 2; offset > 0; offset /= 2)
        {
            const float o = __shfl_down_sync(FULL_MASK, m, offset);
            if (o > m)
                m = o;
        }
        if (threadIdx.x % WARP == 0 && m > 0.0f)
            atomicMax(out, __float_as_uint(m));
    }

    /**
     * @brief V1's non-maximum suppression read from a shared-memory tile of R with a 4 px halo
     *        (clamped loads; every pixel past the margin test only reads in-image values).
     *        Same strict-maximum rule, lower-index tie-break, threshold and 64-bit key as V1.
     *
     * @param resp      Harris response
     * @param keys      output candidate keys (~bits(R) << 32) | index, in any order
     * @param count     number of candidates, set to 0 by the host
     * @param capacity  size of keys; candidates past it are counted but not written
     * @param w         image width in pixels
     * @param h         image height in pixels
     * @param thresh    absolute response threshold
     */
    __global__ void nms_tiled_kernel(const float *__restrict__ resp, unsigned long long *keys, unsigned int *count,
                                     unsigned int capacity, int w, int h, float thresh)
    {
        __shared__ float s_r[NY][NX];
        const int tid = threadIdx.y * TX + threadIdx.x;
        const int x0 = blockIdx.x * TX - NR;
        const int y0 = blockIdx.y * TY - NR;
        for (int k = tid; k < NX * NY; k += TX * TY)
        {
            const int ly = k / NX, lx = k % NX;
            s_r[ly][lx] = resp[idx(hd_clamp(x0 + lx, 0, w - 1), hd_clamp(y0 + ly, 0, h - 1), w)];
        }
        __syncthreads();

        const int x = thread_x();
        const int y = thread_y();
        const int margin = params::BORDER_MARGIN;
        if (x < margin || y < margin || x >= w - margin || y >= h - margin)
            return;
        const int center = idx(x, y, w);
        const float s = s_r[threadIdx.y + NR][threadIdx.x + NR];
        if (s < thresh)
            return;
        for (int dy = -NR; dy <= NR; ++dy)
        {
            for (int dx = -NR; dx <= NR; ++dx)
            {
                if (dx == 0 && dy == 0)
                    continue;
                const int j = idx(x + dx, y + dy, w);
                const float other = s_r[threadIdx.y + NR + dy][threadIdx.x + NR + dx];
                if (other > s || (other == s && j < center))
                    return;
            }
        }
        const unsigned int slot = atomicAdd(count, 1u);
        if (slot < capacity)
            keys[slot] = (static_cast<unsigned long long>(~__float_as_uint(s)) << 32) | static_cast<unsigned int>(center);
    }

    /**
     * @brief Runs stage 2 of V2 on one image. Writes img.kps and img.n_kps.
     *
     * Each switch replaces one V1 step: harris_tiled replaces sobel_kernel + harris_kernel (Ix
     * and Iy are then not written; no later stage reads them), rmax_shfl replaces
     * thrust::reduce, nms_tiled replaces nms_kernel. The candidate count check, thrust::sort and
     * the unpack of the first MAX_KEYPOINTS keys are V1's. With every switch off this is v1_detect.
     *
     * @param img  image whose blurred buffer is filled
     * @param opt  V2 switches (harris_tiled, rmax_shfl, nms_tiled)
     */
    void v2_detect(GpuImage &img, const V2Options &opt)
    {
        if (!opt.harris_tiled && !opt.rmax_shfl && !opt.nms_tiled)
        {
            v1_detect(img);
            return;
        }
        const int w = img.w, h = img.h;
        img.n_kps = 0;
        if (w <= 2 * params::BORDER_MARGIN || h <= 2 * params::BORDER_MARGIN)
            return;

        const unsigned long long n = static_cast<unsigned long long>(w) * h;
        const unsigned long long inner = static_cast<unsigned long long>(w - 2 * params::BORDER_MARGIN) * (h - 2 * params::BORDER_MARGIN);
        const dim3 grid = grid_2d(w, h);
        const dim3 block(BLOCK_2D_X, BLOCK_2D_Y);
        const unsigned long long blocks = static_cast<unsigned long long>(grid.x) * grid.y;

        if (opt.harris_tiled)
        {
            run_kernel(STAGE, "harris_tiled_kernel", blocks * BX * BY * sizeof(float), n * sizeof(float), [&]()
                       { harris_tiled_kernel<<<grid, block>>>(img.blur.data(), img.resp.data(), w, h); });
        }
        else
        {
            const unsigned long long window = static_cast<unsigned long long>(params::HARRIS_WINDOW) * params::HARRIS_WINDOW;
            run_kernel(STAGE, "sobel_kernel", n * 8 * sizeof(float), n * 2 * sizeof(float), [&]()
                       { sobel_kernel<<<grid, block>>>(img.blur.data(), img.ix.data(), img.iy.data(), w, h); });
            run_kernel(STAGE, "harris_kernel", inner * window * 2 * sizeof(float), n * sizeof(float), [&]()
                       { harris_kernel<<<grid, block>>>(img.ix.data(), img.iy.data(), img.resp.data(), w, h); });
        }

        float max_r = 0.0f;
        if (opt.rmax_shfl)
        {
            CUDA_CHECK(cudaMemset(img.rmax.data(), 0, sizeof(unsigned int)));
            const int rblocks = static_cast<int>((n + BLOCK_1D - 1) / BLOCK_1D < 1024 ? (n + BLOCK_1D - 1) / BLOCK_1D : 1024);
            run_kernel(STAGE, "rmax_shfl_kernel", n * sizeof(float), sizeof(unsigned int), [&]()
                       { rmax_shfl_kernel<<<rblocks, BLOCK_1D>>>(img.resp.data(), static_cast<int>(n), img.rmax.data()); });
            unsigned int bits = 0;
            CUDA_CHECK(cudaMemcpy(&bits, img.rmax.data(), sizeof(bits), cudaMemcpyDeviceToHost));
            std::memcpy(&max_r, &bits, sizeof(max_r));
        }
        else
        {
            run_kernel(STAGE, "thrust_reduce", n * sizeof(float), 0, [&]()
                       { max_r = thrust::reduce(thrust::cuda::par, img.resp.data(), img.resp.data() + n, 0.0f, thrust::maximum<float>()); });
        }
        if (max_r <= 0.0f)
            return;
        const float thresh = max_r * params::HARRIS_REL_THRESH;

        const unsigned int capacity = static_cast<unsigned int>(img.key_capacity);
        CUDA_CHECK(cudaMemset(img.key_count.data(), 0, sizeof(unsigned int)));
        if (opt.nms_tiled)
            run_kernel(STAGE, "nms_tiled_kernel", blocks * NX * NY * sizeof(float), 0, [&]()
                       { nms_tiled_kernel<<<grid, block>>>(img.resp.data(), img.keys.data(), img.key_count.data(), capacity, w, h, thresh); });
        else
            run_kernel(STAGE, "nms_kernel", inner * sizeof(float), 0, [&]()
                       { nms_kernel<<<grid, block>>>(img.resp.data(), img.keys.data(), img.key_count.data(), capacity, w, h, thresh); });

        unsigned int count = 0;
        CUDA_CHECK(cudaMemcpy(&count, img.key_count.data(), sizeof(unsigned int), cudaMemcpyDeviceToHost));
        if (count > capacity)
        {
            std::fprintf(stderr, "keypoint candidates (%u) exceed the buffer (%u)\n", count, capacity);
            std::exit(1);
        }
        if (count == 0)
            return;

        const unsigned long long key_bytes = static_cast<unsigned long long>(count) * sizeof(unsigned long long);
        run_kernel(STAGE, "thrust_sort", key_bytes, key_bytes, [&]()
                   { thrust::sort(thrust::cuda::par, img.keys.data(), img.keys.data() + count); });

        const int kept = count < static_cast<unsigned int>(params::MAX_KEYPOINTS) ? static_cast<int>(count) : params::MAX_KEYPOINTS;
        run_kernel(STAGE, "unpack_kernel", static_cast<unsigned long long>(kept) * sizeof(unsigned long long),
                   static_cast<unsigned long long>(kept) * sizeof(Keypoint), [&]()
                   { unpack_kernel<<<grid_1d(kept), BLOCK_1D>>>(img.keys.data(), img.kps.data(), kept, w); });
        img.n_kps = kept;
    }

} // namespace pan
