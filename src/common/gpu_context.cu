/**
 * @file gpu_context.cu
 * @brief Allocates the device buffers of the GPU versions, uploads the descriptor pattern, and
 *        holds the version-neutral helpers (device name, per-kernel profile).
 *
 * Authors: Đỗ Tiến Đạt
 * References:
 */

#include "gpu_api.h"
#include "gpu_context.h"
#include "params.h"

#include <filesystem>
#include <fstream>

namespace pan
{
    /**
     * @brief Makes sure the buffers fit an image of this size.
     *
     * Non-maximum suppression keeps pixels at least NMS_RADIUS + 1 = 5 px apart on one axis,
     * so (w / 5 + 2) * (h / 5 + 2) candidate slots are always enough.
     *
     * @param width     image width in pixels
     * @param height    image height in pixels
     * @param channels  image channels
     */
    void GpuImage::prepare(int width, int height, int channels)
    {
        w = width;
        h = height;
        c = channels;
        const size_t n = static_cast<size_t>(w) * h;
        const int spacing = params::NMS_RADIUS + 1;
        key_capacity = static_cast<size_t>(w / spacing + 2) * (h / spacing + 2);
        rgb.reserve(n * c);
        gray.reserve(n);
        tmp.reserve(n);
        blur.reserve(n);
        ix.reserve(n);
        iy.reserve(n);
        resp.reserve(n);
        keys.reserve(key_capacity);
        key_count.reserve(1);
        kps.reserve(params::MAX_KEYPOINTS);
        desc.reserve(params::MAX_KEYPOINTS);
        rgba.reserve(n);
        rmax.reserve(1);
    }

    /**
     * @brief Prepares the buffers for an image and copies its pixels to the device.
     *
     * @param img  image to upload
     */
    void GpuImage::upload(const Image &img)
    {
        prepare(img.w, img.h, img.c);
        CUDA_CHECK(cudaMemcpy(rgb.data(), img.data.data(), img.data.size(), cudaMemcpyHostToDevice));
    }

    /** @brief Allocates the fixed-size buffers and uploads the pre-rotated descriptor pattern. */
    GpuContext::GpuContext()
    {
        static_assert(sizeof(PatternTable) == sizeof(PatternPair) * params::ANGLE_BINS * params::DESC_BITS,
                      "the pattern table must be a flat array");
        const size_t k = params::MAX_KEYPOINTS;
        pattern.reserve(static_cast<size_t>(params::ANGLE_BINS) * params::DESC_BITS);
        CUDA_CHECK(cudaMemcpy(pattern.data(), get_pattern_table().data(), sizeof(PatternTable), cudaMemcpyHostToDevice));
        match_ab.reserve(k);
        best_a_for_b.reserve(k);
        match_slots.reserve(k);
        matches.reserve(k);
        samples.reserve(static_cast<size_t>(params::RANSAC_ITERS) * 4);
        hypotheses.reserve(static_cast<size_t>(params::RANSAC_ITERS) * 9);
        best_packed.reserve(1);
        mask.reserve(k);
        best_mask.reserve(k);
        refit_src.reserve(k * 2);
        refit_dst.reserve(k * 2);
        refit_h.reserve(9);
        refit_ok.reserve(1);
        col_best.reserve(k);
        pts.reserve(k * 4);
    }

    /**
     * @brief Returns the program's single context, created on first use. It is never destroyed,
     *        so its buffers are not freed after the CUDA runtime has shut down at exit.
     *
     * @return the context
     */
    GpuContext &gpu_context()
    {
        static GpuContext *ctx = new GpuContext();
        return *ctx;
    }

    /**
     * @brief Reads the debug data of the last run back from the device (keypoints, descriptors,
     *        matches, inlier mask) and stores H and the inlier count. Called after the timers stop.
     *
     * @param ctx      context of the last run
     * @param H        homography returned by stage 5
     * @param inliers  inlier count returned by stage 5
     * @param debug    output debug data
     */
    void read_debug(const GpuContext &ctx, const Homog &H, int inliers, DebugData &debug)
    {
        read_back(ctx.a.kps.data(), ctx.a.n_kps, debug.kps_a);
        read_back(ctx.b.kps.data(), ctx.b.n_kps, debug.kps_b);
        read_back(ctx.a.desc.data(), ctx.a.n_kps, debug.desc_a);
        read_back(ctx.b.desc.data(), ctx.b.n_kps, debug.desc_b);
        read_back(ctx.matches.data(), ctx.n_matches, debug.matches);
        read_back(ctx.best_mask.data(), ctx.n_matches, debug.inlier_mask);
        debug.H = H;
        debug.inliers = inliers;
    }

    /**
     * @brief Returns the name of the GPU, written in the CSV.
     *
     * @return the device name. A machine without a usable GPU stops the program with an error.
     */
    std::string gpu_device_name()
    {
        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
        return prop.name;
    }

    /** @brief Turns on per-kernel timing for the following run, starting from an empty profile. */
    void gpu_profile_begin()
    {
        KernelProfiler &profiler = kernel_profiler();
        profiler.rows.clear();
        profiler.enabled = true;
    }

    /**
     * @brief Turns per-kernel timing off and writes the profile as CSV, creating the folder if needed.
     *
     * @param path  output file; columns stage,kernel,calls,ms,read_bytes,write_bytes
     * @return      false if the file cannot be written
     */
    bool gpu_profile_write(const std::string &path)
    {
        KernelProfiler &profiler = kernel_profiler();
        profiler.enabled = false;
        const std::filesystem::path parent = std::filesystem::path(path).parent_path();
        std::error_code ec;
        if (!parent.empty())
            std::filesystem::create_directories(parent, ec);
        std::ofstream os(path);
        if (!os)
            return false;
        os << "stage,kernel,calls,ms,read_bytes,write_bytes\n";
        for (const KernelRow &row : profiler.rows)
            os << row.stage << ',' << row.kernel << ',' << row.calls << ',' << row.ms << ','
               << row.read_bytes << ',' << row.write_bytes << '\n';
        return static_cast<bool>(os);
    }

} // namespace pan
