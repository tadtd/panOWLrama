/**
 * @file gpu_context.h
 * @brief Device buffers of the GPU versions, allocated once per image size and reused between runs,
 *        and the stage functions of V1 and V2.
 *
 * Authors: Đỗ Tiến Đạt
 * References:
 */

#pragma once

#include "common.h"
#include "cuda_utils.h"
#include "orb_pattern.h"
#include "params.h"

#include <vector>

namespace pan
{
    // Warps per block of the V2 kernels that give one warp to each work item. V3 launches the
    // same kernels and must use the same shape, because the kernels index with it.
    constexpr int DESC_WARPS_PER_BLOCK = 8;   // describe_warp_kernel: keypoints per block
    constexpr int RANSAC_WARPS_PER_BLOCK = 8; // ransac_warp_kernel: hypotheses per block

    // Blur weights, passed to the V1 blur kernels by value.
    struct BlurWeights
    {
        float w[params::BLUR_KERNEL];
    };

    // Best and second-best match in B of one descriptor of A.
    struct MatchAB
    {
        int b1;
        int b2;
        int d1;
        int d2;
    };

    // Device buffers of one input image, for stages 1-3.
    struct GpuImage
    {
        int w = 0;
        int h = 0;
        int c = 3;
        int n_kps = 0;
        DeviceBuffer<uint8_t> rgb;
        DeviceBuffer<float> gray;
        DeviceBuffer<float> tmp;
        DeviceBuffer<float> blur;
        DeviceBuffer<float> ix;
        DeviceBuffer<float> iy;
        DeviceBuffer<float> resp;
        DeviceBuffer<unsigned long long> keys;
        DeviceBuffer<unsigned int> key_count;
        DeviceBuffer<Keypoint> kps;
        DeviceBuffer<Desc> desc;
        DeviceBuffer<uchar4> rgba;           // V2 warp_mem: the image as RGBA, one 4-byte load per pixel
        DeviceBuffer<unsigned int> rmax;     // V2 rmax_shfl: bits of max(R, 0)
        size_t key_capacity = 0;

        void prepare(int width, int height, int channels);
        void upload(const Image &img);
    };

    // Every device buffer of the pipeline.
    struct GpuContext
    {
        GpuImage a;
        GpuImage b;
        DeviceBuffer<PatternPair> pattern;
        DeviceBuffer<MatchAB> match_ab;
        DeviceBuffer<int> best_a_for_b;
        DeviceBuffer<Match> match_slots;
        DeviceBuffer<Match> matches;
        DeviceBuffer<int> samples;
        DeviceBuffer<double> hypotheses;
        DeviceBuffer<unsigned long long> best_packed;
        DeviceBuffer<uint8_t> mask;
        DeviceBuffer<uint8_t> best_mask;
        DeviceBuffer<double> refit_src;
        DeviceBuffer<double> refit_dst;
        DeviceBuffer<double> refit_h;
        DeviceBuffer<int> refit_ok;
        DeviceBuffer<uint8_t> canvas;
        DeviceBuffer<unsigned int> col_best; // V2 match_tiled: (dist << 16) | ia of the best A per B
        DeviceBuffer<double> pts;            // V2 RANSAC: bx, by, ax, ay of every match, as doubles
        int n_matches = 0;
        int canvas_w = 0;
        int canvas_h = 0;
        GpuTimer stage_timer;
        GpuTimer total_timer;

        GpuContext();
    };

    // Documented in src/common/gpu_context.cu and src/v1_cuda/*.cu.
    GpuContext &gpu_context();
    void read_debug(const GpuContext &ctx, const Homog &H, int inliers, DebugData &debug);
    void v1_preprocess(GpuImage &img);
    void v1_detect(GpuImage &img);
    void v1_describe(GpuImage &img, const GpuContext &ctx);
    void v1_match(GpuContext &ctx);
    Homog v1_estimate_homography(GpuContext &ctx, int &n_inliers);
    int v1_ransac_hypotheses(GpuContext &ctx, Homog &best_h);
    int read_best_hypothesis(GpuContext &ctx, Homog &best_h);
    void v1_refit(GpuContext &ctx, Homog &best_h, int &n_inliers);
    bool v1_warp_blend(GpuContext &ctx, const Homog &H);

    // V1 kernels that V2 and V3 launch again. Documented in src/v1_cuda/*.cu.
    __global__ void gray_kernel(const uint8_t *rgb, float *gray, int w, int h, int c);
    __global__ void blur_h_kernel(const float *in, float *out, int w, int h, BlurWeights weights);
    __global__ void blur_v_kernel(const float *in, float *out, int w, int h, BlurWeights weights);
    __global__ void sobel_kernel(const float *in, float *ix, float *iy, int w, int h);
    __global__ void harris_kernel(const float *ix, const float *iy, float *resp, int w, int h);
    __global__ void nms_kernel(const float *resp, unsigned long long *keys, unsigned int *count,
                               unsigned int capacity, int w, int h, float thresh);
    __global__ void unpack_kernel(const unsigned long long *keys, Keypoint *kps, int n, int w);

    // V2 kernels and helpers that V3 uses on its own streams. Documented in src/v2_cuda/*.cu.
    __global__ void rmax_shfl_kernel(const float *__restrict__ resp, int n, unsigned int *out);
    __global__ void describe_warp_kernel(const float *__restrict__ in, Keypoint *kps, Desc *__restrict__ desc,
                                         const PatternPair *__restrict__ pattern, int n, int w);
    __global__ void match_tiled_kernel(const Desc *__restrict__ da, const Desc *__restrict__ db, int na, int nb,
                                       MatchAB *__restrict__ out, unsigned int *col_best);
    __global__ void filter_packed_kernel(const MatchAB *__restrict__ ab, const unsigned int *__restrict__ col_best, Match *__restrict__ slots, int na);
    __global__ void gather_points_kernel(const Match *__restrict__ matches, int m, const Keypoint *__restrict__ ka,
                                         const Keypoint *__restrict__ kb, double *__restrict__ pts);
    __global__ void ransac_warp_kernel(const double *__restrict__ pts, int m, const int *__restrict__ samples, int n_samples,
                                       double *__restrict__ hyps, unsigned long long *best, double thresh2);
    void refit_on_host(const double *pts, int m, Homog &best_h, int &n_inliers, std::vector<uint8_t> &best_mask);

    // Keeps the match slots that filter_packed_kernel accepted (ia >= 0). Used by
    // thrust::copy_if in V2 and V3 and by cub::DeviceSelect::If in V3.
    struct MatchAccepted
    {
        /**
         * @brief Tells whether a slot holds an accepted match.
         *
         * @param m  the slot
         * @return   true if m.ia >= 0
         */
        __host__ __device__ bool operator()(const Match &m) const
        {
            return m.ia >= 0;
        }
    };

    /**
     * @brief Non-maximum suppression test of the calling thread's pixel (2D launch), shared by
     *        V1's nms_kernel and V3's nms_dev_kernel.
     *
     * A candidate reaches thresh and is the strict maximum of its window; on equal scores the
     * lower pixel index wins. It is appended as the key (~bits(R) << 32) | index: R is positive,
     * so ascending keys mean score descending, then index ascending. Threads append in any
     * order, and the sort that follows makes the result deterministic.
     *
     * @param resp      response image, w * h floats
     * @param keys      output keys, capacity entries
     * @param count     number of appended keys; it can pass capacity, which the host reports
     * @param capacity  number of slots in keys
     * @param w         image width in pixels
     * @param h         image height in pixels
     * @param thresh    lowest response of a candidate
     */
    __device__ inline void nms_candidate(const float *resp, unsigned long long *keys, unsigned int *count,
                                         unsigned int capacity, int w, int h, float thresh)
    {
        const int x = thread_x();
        const int y = thread_y();
        const int margin = params::BORDER_MARGIN;
        if (x < margin || y < margin || x >= w - margin || y >= h - margin)
            return;
        const int center = idx(x, y, w);
        const float s = resp[center];
        if (s < thresh)
            return;
        const int radius = params::NMS_RADIUS;
        for (int yy = y - radius; yy <= y + radius; ++yy)
        {
            for (int xx = x - radius; xx <= x + radius; ++xx)
            {
                if (xx == x && yy == y)
                    continue;
                const int j = idx(xx, yy, w);
                const float other = resp[j];
                if (other > s || (other == s && j < center))
                    return;
            }
        }
        const unsigned int slot = atomicAdd(count, 1u);
        if (slot < capacity)
            keys[slot] = (static_cast<unsigned long long>(~__float_as_uint(s)) << 32) | static_cast<unsigned int>(center);
    }

    // Documented in src/v2_cuda/*.cu. Each one runs the V2 kernels whose switch is on and V1's
    // code for the others.
    struct V2Options;
    void v2_preprocess(GpuImage &img, const V2Options &opt);
    void v2_detect(GpuImage &img, const V2Options &opt);
    void v2_describe(GpuImage &img, const GpuContext &ctx, const V2Options &opt);
    void v2_match(GpuContext &ctx, const V2Options &opt);
    Homog v2_estimate_homography(GpuContext &ctx, const V2Options &opt, int &n_inliers);
    bool v2_warp_blend(GpuContext &ctx, const Homog &H, const V2Options &opt, cudaStream_t s = 0);

} // namespace pan
