/**
 * @file keypoints.cu
 * @brief Stage 2 of V3: Sobel + Harris fused with 32x32 output tiles (kp_fused), R_max kept on
 *        the device for NMS (dev_rmax), and CUB's reduce and radix sort with preallocated temp
 *        storage (cub). Split in two so the host can issue both images before it waits for a
 *        candidate count.
 *
 * Authors: Đàm Tiến Đạt
 * References:
 *   - C. Harris and M. Stephens, "A Combined Corner and Edge Detector", Alvey Vision Conference, 1988.
 *   - D. B. Kirk and W. W. Hwu, "Programming Massively Parallel Processors", 4th ed., Morgan Kaufmann,
 *     2022, ch. 7 "Convolution" (tiled stencils with halo cells).
 *   - NVIDIA, "CUB" documentation: DeviceReduce::Max and DeviceRadixSort::SortKeys.
 */

#include "gpu_context.h"
#include "hd_math.h"
#include "params.h"
#include "v3_context.h"

#include <cub/cub.cuh>
#include <thrust/functional.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>
#include <thrust/system/cuda/execution_policy.h>

#include <cstdio>
#include <cstdlib>

namespace pan
{
    namespace
    {
        const char *const STAGE = "keypoints";
        constexpr int TX = BLOCK_2D_X;                // threads per row of a block (32)
        constexpr int TY = BLOCK_2D_Y;                // thread rows of a block (8)
        constexpr int FX = TX;                        // output columns per tile (32)
        constexpr int FY = 32;                        // output rows per tile
        constexpr int ROWS = FY / TY;                 // output rows per thread (4)
        constexpr int HR = params::HARRIS_WINDOW / 2; // Harris window radius (2)
        constexpr int GX = FX + 2 * HR;               // gradient tile width (36)
        constexpr int GY = FY + 2 * HR;               // gradient tile height (36)
        constexpr int BX = GX + 2;                    // blurred tile width, +1 px Sobel halo per side (38)
        constexpr int BY = GY + 2;                    // blurred tile height (38)

        static_assert(FY % TY == 0, "the tile height must be a multiple of the block height");
        static_assert(params::BORDER_MARGIN >= HR + 1, "the Harris window must not reach the Sobel border");
    }

    /**
     * @brief Computes the Harris response of a 32x32 tile per block: Sobel, the gradient
     *        products and the 5x5 window sums in one kernel (kp_fused).
     *
     * Same method as V2's harris_tiled_kernel, but each block covers 32x32 outputs instead of
     * 32x8, so the 38x38 blurred tile it loads is 1.4x its outputs instead of 2.1x. Each of the
     * 256 threads computes 4 output rows. Ix and Iy use V1's expression, the products are
     * stored once in shared memory, and each window is summed in V0's yy, xx order, so R is
     * bit-identical to V1 (the build uses -fmad=false). Every pixel inside the 16 px margin
     * only uses gradients of pixels at least 13 px from the border, where V1's Sobel is not
     * zeroed, so the clamped tile loads do not change it. Pixels in the margin are written 0.
     *
     * @param in    blurred image, w * h floats
     * @param resp  output Harris response, w * h floats
     * @param w     image width in pixels
     * @param h     image height in pixels
     */
    __global__ void harris_fused_kernel(const float *__restrict__ in, float *__restrict__ resp, int w, int h)
    {
        __shared__ float s_in[BY][BX];
        __shared__ float s_xx[GY][GX];
        __shared__ float s_yy[GY][GX];
        __shared__ float s_xy[GY][GX];
        const int tid = threadIdx.y * TX + threadIdx.x;
        const int x0 = blockIdx.x * FX - HR - 1;
        const int y0 = blockIdx.y * FY - HR - 1;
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

        const int x = blockIdx.x * FX + threadIdx.x;
        const int margin = params::BORDER_MARGIN;
        for (int r = 0; r < ROWS; ++r)
        {
            const int ty = threadIdx.y + r * TY;
            const int y = blockIdx.y * FY + ty;
            if (x >= w || y >= h)
                continue;
            if (x < margin || y < margin || x >= w - margin || y >= h - margin)
            {
                resp[idx(x, y, w)] = 0.0f;
                continue;
            }
            float sxx = 0.0f, syy = 0.0f, sxy = 0.0f;
            for (int dy = 0; dy < params::HARRIS_WINDOW; ++dy)
                for (int dx = 0; dx < params::HARRIS_WINDOW; ++dx)
                {
                    sxx += s_xx[ty + dy][threadIdx.x + dx];
                    syy += s_yy[ty + dy][threadIdx.x + dx];
                    sxy += s_xy[ty + dy][threadIdx.x + dx];
                }
            const float det = sxx * syy - sxy * sxy;
            const float tr = sxx + syy;
            resp[idx(x, y, w)] = det - params::HARRIS_K * tr * tr;
        }
    }

    /**
     * @brief V1's non-maximum suppression with the threshold computed on the device from
     *        R_max (dev_rmax), so the host does not have to read R_max first.
     *
     * The threshold is rmax * HARRIS_REL_THRESH in float, the same single multiplication the
     * host does in V1 and V2. If R_max is not positive no thread appends anything, which is
     * the same result as V1's early return (no keypoints).
     *
     * @param resp      response image, w * h floats
     * @param keys      output keys, capacity entries
     * @param count     number of appended keys, set to 0 before the launch
     * @param capacity  number of slots in keys
     * @param w         image width in pixels
     * @param h         image height in pixels
     * @param rmax      device pointer to max(R) over the image (>= 0)
     */
    __global__ void nms_dev_kernel(const float *resp, unsigned long long *keys, unsigned int *count,
                                   unsigned int capacity, int w, int h, const float *rmax)
    {
        const float r = *rmax;
        if (!(r > 0.0f))
            return;
        nms_candidate(resp, keys, count, capacity, w, h, r * params::HARRIS_REL_THRESH);
    }

    /**
     * @brief First half of stage 2 on one image: Harris response, R_max, NMS, and an async copy
     *        of the candidate count into the pinned mailbox. Nothing here waits for the GPU
     *        unless dev_rmax or few_syncs is off.
     *
     * Switches: kp_fused picks harris_fused_kernel over V1's sobel_kernel + harris_kernel.
     * cub computes R_max with cub::DeviceReduce::Max (exact, so the same value as
     * thrust::reduce with init 0: the zeroed margin makes the maximum at least 0); without cub,
     * dev_rmax uses V2's rmax_shfl_kernel and neither uses thrust::reduce. dev_rmax off reads
     * R_max back and launches V1's nms_kernel with the threshold computed on the host.
     * few_syncs off waits for the count right away, as V2 does.
     *
     * @param img        image whose stage 1 result is in img.blur; img.n_kps is set to 0
     * @param buf        V3 buffers of this image (CUB temp storage, R_max)
     * @param opt        V3 switches
     * @param s          stream of this image
     * @param count_box  pinned host slot that receives the candidate count
     * @param rmax_box   pinned host slot for R_max when dev_rmax is off
     * @return           false if the image cannot have keypoints (smaller than the margins, or
     *                   R_max known on the host to be <= 0); *count_box is then not written
     */
    bool v3_detect_front(GpuImage &img, V3ImageBuffers &buf, const V3Options &opt, cudaStream_t s,
                         unsigned int *count_box, float *rmax_box)
    {
        const int w = img.w, h = img.h;
        img.n_kps = 0;
        if (w <= 2 * params::BORDER_MARGIN || h <= 2 * params::BORDER_MARGIN)
            return false;

        const unsigned long long n = static_cast<unsigned long long>(w) * h;
        const unsigned long long inner = static_cast<unsigned long long>(w - 2 * params::BORDER_MARGIN) * (h - 2 * params::BORDER_MARGIN);
        const dim3 grid = grid_2d(w, h);
        const dim3 block(TX, TY);

        if (opt.kp_fused)
        {
            const dim3 fgrid((w + FX - 1) / FX, (h + FY - 1) / FY);
            const unsigned long long blocks = static_cast<unsigned long long>(fgrid.x) * fgrid.y;
            run_kernel(STAGE, "harris_fused_kernel", blocks * BX * BY * sizeof(float), n * sizeof(float), [&]()
                       { harris_fused_kernel<<<fgrid, block, 0, s>>>(img.blur.data(), img.resp.data(), w, h); });
        }
        else
        {
            const unsigned long long window = static_cast<unsigned long long>(params::HARRIS_WINDOW) * params::HARRIS_WINDOW;
            run_kernel(STAGE, "sobel_kernel", n * 8 * sizeof(float), n * 2 * sizeof(float), [&]()
                       { sobel_kernel<<<grid, block, 0, s>>>(img.blur.data(), img.ix.data(), img.iy.data(), w, h); });
            run_kernel(STAGE, "harris_kernel", inner * window * 2 * sizeof(float), n * sizeof(float), [&]()
                       { harris_kernel<<<grid, block, 0, s>>>(img.ix.data(), img.iy.data(), img.resp.data(), w, h); });
        }

        const float *rmax_dev = nullptr;
        float max_r = 0.0f;
        if (opt.cub)
        {
            size_t bytes = 0;
            CUDA_CHECK(cub::DeviceReduce::Max(nullptr, bytes, img.resp.data(), buf.rmax.data(), static_cast<int>(n), s));
            buf.temp.reserve(bytes > 0 ? bytes : 1); // a null pointer would turn the call into a size query
            run_kernel(STAGE, "cub_reduce_max", n * sizeof(float), sizeof(float), [&]()
                       { CUDA_CHECK(cub::DeviceReduce::Max(buf.temp.data(), bytes, img.resp.data(), buf.rmax.data(), static_cast<int>(n), s)); });
            rmax_dev = buf.rmax.data();
        }
        else if (opt.dev_rmax)
        {
            CUDA_CHECK(cudaMemsetAsync(img.rmax.data(), 0, sizeof(unsigned int), s));
            const unsigned long long nb = (n + BLOCK_1D - 1) / BLOCK_1D;
            const int rblocks = static_cast<int>(nb < 1024 ? nb : 1024);
            run_kernel(STAGE, "rmax_shfl_kernel", n * sizeof(float), sizeof(unsigned int), [&]()
                       { rmax_shfl_kernel<<<rblocks, BLOCK_1D, 0, s>>>(img.resp.data(), static_cast<int>(n), img.rmax.data()); });
            // rmax_shfl_kernel stores the bits of a value >= 0, which read as that float.
            rmax_dev = reinterpret_cast<const float *>(img.rmax.data());
        }
        else
        {
            run_kernel(STAGE, "thrust_reduce", n * sizeof(float), 0, [&]()
                       { max_r = thrust::reduce(thrust::cuda::par.on(s), img.resp.data(), img.resp.data() + n, 0.0f, thrust::maximum<float>()); });
        }
        if (!opt.dev_rmax && rmax_dev != nullptr)
        {
            CUDA_CHECK(cudaMemcpyAsync(rmax_box, rmax_dev, sizeof(float), cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            max_r = *rmax_box;
            rmax_dev = nullptr;
        }
        if (rmax_dev == nullptr && max_r <= 0.0f)
            return false;

        const unsigned int capacity = static_cast<unsigned int>(img.key_capacity);
        CUDA_CHECK(cudaMemsetAsync(img.key_count.data(), 0, sizeof(unsigned int), s));
        if (rmax_dev != nullptr)
            run_kernel(STAGE, "nms_dev_kernel", inner * sizeof(float), 0, [&]()
                       { nms_dev_kernel<<<grid, block, 0, s>>>(img.resp.data(), img.keys.data(), img.key_count.data(), capacity, w, h, rmax_dev); });
        else
        {
            const float thresh = max_r * params::HARRIS_REL_THRESH;
            run_kernel(STAGE, "nms_kernel", inner * sizeof(float), 0, [&]()
                       { nms_kernel<<<grid, block, 0, s>>>(img.resp.data(), img.keys.data(), img.key_count.data(), capacity, w, h, thresh); });
        }
        CUDA_CHECK(cudaMemcpyAsync(count_box, img.key_count.data(), sizeof(unsigned int), cudaMemcpyDeviceToHost, s));
        if (!opt.few_syncs)
            CUDA_CHECK(cudaStreamSynchronize(s));
        return true;
    }

    /**
     * @brief Second half of stage 2 on one image: sorts the candidates and keeps the first
     *        MAX_KEYPOINTS as keypoints. Writes img.kps and img.n_kps.
     *
     * The keys are distinct 64-bit values (the pixel index is part of the key), so CUB's
     * radix sort (cub) and thrust::sort give the same order: score descending, then index
     * ascending, as in V0. Too many candidates for the buffer would break the spacing bound of
     * GpuImage::prepare(), so it stops the program, as in V1 and V2.
     *
     * @param img    image after v3_detect_front
     * @param buf    V3 buffers of this image (sorted keys, CUB temp storage)
     * @param opt    V3 switches (cub)
     * @param s      stream of this image
     * @param count  candidate count read by the host (0 if v3_detect_front returned false)
     */
    void v3_detect_back(GpuImage &img, V3ImageBuffers &buf, const V3Options &opt, cudaStream_t s, unsigned int count)
    {
        const unsigned int capacity = static_cast<unsigned int>(img.key_capacity);
        if (count > capacity)
        {
            std::fprintf(stderr, "keypoint candidates (%u) exceed the buffer (%u)\n", count, capacity);
            std::exit(1);
        }
        if (count == 0)
            return;

        const unsigned long long key_bytes = static_cast<unsigned long long>(count) * sizeof(unsigned long long);
        const unsigned long long *sorted = img.keys.data();
        if (opt.cub)
        {
            buf.keys_sorted.reserve(img.key_capacity);
            size_t bytes = 0;
            CUDA_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, bytes, img.keys.data(), buf.keys_sorted.data(), static_cast<int>(count), 0, 64, s));
            buf.temp.reserve(bytes > 0 ? bytes : 1); // a null pointer would turn the call into a size query
            run_kernel(STAGE, "cub_radix_sort", key_bytes, key_bytes, [&]()
                       { CUDA_CHECK(cub::DeviceRadixSort::SortKeys(buf.temp.data(), bytes, img.keys.data(), buf.keys_sorted.data(), static_cast<int>(count), 0, 64, s)); });
            sorted = buf.keys_sorted.data();
        }
        else
        {
            run_kernel(STAGE, "thrust_sort", key_bytes, key_bytes, [&]()
                       { thrust::sort(thrust::cuda::par.on(s), img.keys.data(), img.keys.data() + count); });
        }

        const int kept = count < static_cast<unsigned int>(params::MAX_KEYPOINTS) ? static_cast<int>(count) : params::MAX_KEYPOINTS;
        const int w = img.w;
        run_kernel(STAGE, "unpack_kernel", static_cast<unsigned long long>(kept) * sizeof(unsigned long long),
                   static_cast<unsigned long long>(kept) * sizeof(Keypoint), [&]()
                   { unpack_kernel<<<grid_1d(kept), BLOCK_1D, 0, s>>>(sorted, img.kps.data(), kept, w); });
        img.n_kps = kept;
    }

} // namespace pan
