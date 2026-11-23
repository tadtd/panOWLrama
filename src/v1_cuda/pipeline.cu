/**
 * @file pipeline.cu
 * @brief V1 pipeline: runs the six stages on the GPU, times each one and reads debug data back.
 *
 * Authors: Đỗ Tiến Đạt
 * References:
 */

#include "gpu_context.h"
#include "image_io.h"
#include "params.h"
#include "v1_cuda.h"


namespace pan
{
    /**
     * @brief Runs the complete V1 pipeline on one image pair and times each stage.
     *
     * Times come from CUDA events, and each stage synchronizes when its timer stops. Stages 1-3
     * run on A and then on B, as in V0. t_h2d and t_d2h count only the input images and the
     * panorama; smaller transfers are inside their stage. Debug data is read after the
     * end-to-end timer stops, so it does not change the timings.
     *
     * @param A      left input image
     * @param B      right input image
     * @param out    panorama (valid only when true is returned); reused if it has the right size
     * @param t      per-stage times in milliseconds
     * @param debug  optional; receives keypoints, descriptors, matches, H and inlier count
     * @return       false if an image has fewer than 3 channels, no reliable homography was
     *               found or the warp failed
     */
    bool run_v1(const Image &A, const Image &B, Image &out, StageTimes &t, DebugData *debug)
    {
        if (A.c < 3 || B.c < 3)
        {
            std::fprintf(stderr, "V1 needs images with at least 3 channels\n");
            return false;
        }
        GpuContext &ctx = gpu_context();
        GpuTimer &timer = ctx.stage_timer;
        ctx.total_timer.start();

        timer.start();
        ctx.a.upload(A);
        ctx.b.upload(B);
        t.h2d = timer.stop();

        timer.start();
        v1_preprocess(ctx.a);
        v1_preprocess(ctx.b);
        t.pre = timer.stop();

        timer.start();
        v1_detect(ctx.a);
        v1_detect(ctx.b);
        t.kp = timer.stop();

        timer.start();
        v1_describe(ctx.a, ctx);
        v1_describe(ctx.b, ctx);
        t.desc = timer.stop();

        timer.start();
        v1_match(ctx);
        t.match = timer.stop();

        timer.start();
        int inliers = 0;
        const Homog H = v1_estimate_homography(ctx, inliers);
        t.ransac = timer.stop();

        timer.start();
        const bool ok = inliers >= params::MIN_INLIERS && v1_warp_blend(ctx, H);
        t.warp = timer.stop();

        t.d2h = 0.0;
        if (ok)
        {
            if (out.w != ctx.canvas_w || out.h != ctx.canvas_h || out.c != 3)
                out = make_image(ctx.canvas_w, ctx.canvas_h, 3);
            timer.start();
            CUDA_CHECK(cudaMemcpy(out.data.data(), ctx.canvas.data(), out.data.size(), cudaMemcpyDeviceToHost));
            t.d2h = timer.stop();
        }
        t.kernels_total = t.pre + t.kp + t.desc + t.match + t.ransac + t.warp;
        t.end_to_end = ctx.total_timer.stop();

        if (debug)
            read_debug(ctx, H, inliers, *debug);
        return ok;
    }

} // namespace pan
