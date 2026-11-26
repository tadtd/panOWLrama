/**
 * @file keypoints.cu
 * @brief Stage 2 of V1: Harris corners, non-maximum suppression and top-K selection.
 *
 * Authors: Đàm Tiến Đạt
 * References:
 *   - C. Harris and M. Stephens, "A Combined Corner and Edge Detector", Proc. 4th Alvey Vision Conference, 1988.
 *   - I. Sobel and G. Feldman, "A 3x3 Isotropic Gradient Operator for Image Processing", Stanford AI Project, 1968 (Sobel operator).
 */

#include "gpu_context.h"
#include "hd_math.h"
#include "params.h"

#include <thrust/functional.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>
#include <thrust/system/cuda/execution_policy.h>

namespace pan
{
    namespace
    {
        const char *const STAGE = "keypoints";
    }

    /**
     * @brief Computes the Sobel gradients of one pixel per thread. The 1-pixel frame gets 0,
     *        because the buffers are reused between runs and V0's frame is 0.
     *
     * @param in  blurred image, w * h floats
     * @param ix  x gradient, w * h floats
     * @param iy  y gradient, w * h floats
     * @param w   image width in pixels
     * @param h   image height in pixels
     */
    __global__ void sobel_kernel(const float *in, float *ix, float *iy, int w, int h)
    {
        const int x = thread_x();
        const int y = thread_y();
        if (x >= w || y >= h)
            return;
        if (x < 1 || y < 1 || x >= w - 1 || y >= h - 1)
        {
            ix[idx(x, y, w)] = 0.0f;
            iy[idx(x, y, w)] = 0.0f;
            return;
        }
        const float gx = -in[idx(x - 1, y - 1, w)] + in[idx(x + 1, y - 1, w)] - 2.0f * in[idx(x - 1, y, w)] + 2.0f * in[idx(x + 1, y, w)] - in[idx(x - 1, y + 1, w)] + in[idx(x + 1, y + 1, w)];
        const float gy = -in[idx(x - 1, y - 1, w)] - 2.0f * in[idx(x, y - 1, w)] - in[idx(x + 1, y - 1, w)] + in[idx(x - 1, y + 1, w)] + 2.0f * in[idx(x, y + 1, w)] + in[idx(x + 1, y + 1, w)];
        ix[idx(x, y, w)] = gx;
        iy[idx(x, y, w)] = gy;
    }

    /**
     * @brief Computes the Harris response of one pixel per thread, summing the window in V0's
     *        yy, xx order. Pixels closer than BORDER_MARGIN to the border get 0.
     *
     * @param ix    x gradient, w * h floats
     * @param iy    y gradient, w * h floats
     * @param resp  response image, w * h floats
     * @param w     image width in pixels
     * @param h     image height in pixels
     */
    __global__ void harris_kernel(const float *ix, const float *iy, float *resp, int w, int h)
    {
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
        const int R = params::HARRIS_WINDOW / 2;
        float sxx = 0.0f, syy = 0.0f, sxy = 0.0f;
        for (int yy = y - R; yy <= y + R; ++yy)
            for (int xx = x - R; xx <= x + R; ++xx)
            {
                const float gx = ix[idx(xx, yy, w)];
                const float gy = iy[idx(xx, yy, w)];
                sxx += gx * gx;
                syy += gy * gy;
                sxy += gx * gy;
            }
        const float det = sxx * syy - sxy * sxy;
        const float tr = sxx + syy;
        resp[idx(x, y, w)] = det - params::HARRIS_K * tr * tr;
    }

    /**
     * @brief Tests one pixel per thread and appends it if it is a keypoint candidate.
     *
     * A candidate reaches thresh and is the strict maximum of its window; on equal scores the
     * lower pixel index wins. The candidate is written as the key (~bits(R) << 32) | index:
     * R is positive, so ascending keys mean score descending, then index ascending. Threads
     * append in any order, and the sort that follows makes the result deterministic.
     *
     * @param resp      response image, w * h floats
     * @param keys      output keys, capacity entries
     * @param count     number of appended keys; it can pass capacity, which the host reports
     * @param capacity  number of slots in keys
     * @param w         image width in pixels
     * @param h         image height in pixels
     * @param thresh    lowest response of a candidate
     */
    __global__ void nms_kernel(const float *resp, unsigned long long *keys, unsigned int *count,
                               unsigned int capacity, int w, int h, float thresh)
    {
        // The test is shared with V3's nms_dev_kernel (gpu_context.h).
        nms_candidate(resp, keys, count, capacity, w, h, thresh);
    }

    /**
     * @brief Turns one sorted key into a keypoint per thread.
     *
     * @param keys  sorted keys
     * @param kps   output keypoints; angle_bin is set to 0 and filled by stage 3
     * @param n     number of keypoints to write
     * @param w     image width in pixels
     */
    __global__ void unpack_kernel(const unsigned long long *keys, Keypoint *kps, int n, int w)
    {
        const int i = thread_1d();
        if (i >= n)
            return;
        const unsigned long long key = keys[i];
        const int index = static_cast<int>(key & 0xFFFFFFFFull);
        kps[i].x = index % w;
        kps[i].y = index / w;
        kps[i].score = __uint_as_float(~static_cast<unsigned int>(key >> 32));
        kps[i].angle_bin = 0;
    }

    /**
     * @brief Runs stage 2 on one image. The result is written to img.kps and img.n_kps.
     *
     * Keypoints are sorted by score (descending), then by pixel index, as in V0. There are none
     * if the image is too small for the margin or max(R) is not positive. Too many candidates
     * for the buffer would break the spacing bound of GpuImage::prepare(), so it stops the program.
     *
     * @param img  image whose stage 1 result is in img.blur
     */
    void v1_detect(GpuImage &img)
    {
        const int w = img.w, h = img.h;
        img.n_kps = 0;
        if (w <= 2 * params::BORDER_MARGIN || h <= 2 * params::BORDER_MARGIN)
            return;

        const unsigned long long n = static_cast<unsigned long long>(w) * h;
        const unsigned long long inner = static_cast<unsigned long long>(w - 2 * params::BORDER_MARGIN) * (h - 2 * params::BORDER_MARGIN);
        const unsigned long long window = static_cast<unsigned long long>(params::HARRIS_WINDOW) * params::HARRIS_WINDOW;
        const dim3 grid = grid_2d(w, h);
        const dim3 block(BLOCK_2D_X, BLOCK_2D_Y);

        run_kernel(STAGE, "sobel_kernel", n * 8 * sizeof(float), n * 2 * sizeof(float), [&]()
                   { sobel_kernel<<<grid, block>>>(img.blur.data(), img.ix.data(), img.iy.data(), w, h); });
        run_kernel(STAGE, "harris_kernel", inner * window * 2 * sizeof(float), n * sizeof(float), [&]()
                   { harris_kernel<<<grid, block>>>(img.ix.data(), img.iy.data(), img.resp.data(), w, h); });

        float max_r = 0.0f;
        run_kernel(STAGE, "thrust_reduce", n * sizeof(float), 0, [&]()
                   { max_r = thrust::reduce(thrust::cuda::par, img.resp.data(), img.resp.data() + n, 0.0f, thrust::maximum<float>()); });
        if (max_r <= 0.0f)
            return;
        const float thresh = max_r * params::HARRIS_REL_THRESH;

        const unsigned int capacity = static_cast<unsigned int>(img.key_capacity);
        CUDA_CHECK(cudaMemset(img.key_count.data(), 0, sizeof(unsigned int)));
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
