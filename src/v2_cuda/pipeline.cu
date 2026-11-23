/**
 * @file pipeline.cu
 * @brief V2 pipeline: the same six stages, launch order, single default stream and timers as
 *        V1, with each stage running its V2 kernels when their --opts switch is on.
 *
 * Authors: Đỗ Tiến Đạt
 * References:
 */

#include "cli.h"
#include "gpu_context.h"
#include "image_io.h"
#include "params.h"
#include "v2_cuda.h"

#include <vector>

namespace pan
{
    namespace
    {
        // Name and flag of every switch, in the order of docs/PLAN_V2.md §3.
        struct OptionName
        {
            const char *name;
            bool V2Options::*flag;
        };

        const OptionName OPTION_NAMES[] = {
            {"warp_f32", &V2Options::warp_f32},
            {"warp_mem", &V2Options::warp_mem},
            {"ransac_warp", &V2Options::ransac_warp},
            {"refit_fast", &V2Options::refit_fast},
            {"harris_tiled", &V2Options::harris_tiled},
            {"nms_tiled", &V2Options::nms_tiled},
            {"rmax_shfl", &V2Options::rmax_shfl},
            {"match_tiled", &V2Options::match_tiled},
            {"describe_warp", &V2Options::describe_warp},
            {"gray_blur_tiled", &V2Options::gray_blur_tiled},
        };

        /**
         * @brief Returns the switches of the program: the "best" set (V2Options' defaults) until
         *        v2_set_options() is called.
         *
         * @return the program's single V2Options
         */
        V2Options &options()
        {
            static V2Options opt;
            return opt;
        }
    }

    /**
     * @brief Parses --opts and sets the switches used by run_v2.
     *
     * The list is comma-separated. "best" sets the switches kept by the ablation (V2Options'
     * defaults, the program's default), "all" turns every switch on and "none" turns every
     * switch off (V1's kernels). A name turns that switch on, and -name turns it off. If the
     * first item is a name, the list starts from none; if it is -name, it starts from all.
     * Examples: "best", "all", "none", "warp_f32", "best,warp_mem", "-warp_f32" (everything
     * except warp_f32).
     *
     * @param list   the --opts value
     * @param error  message for an empty list or an unknown name (unchanged on success)
     * @return       false, leaving the switches unchanged, if the list is invalid
     */
    bool v2_set_options(const std::string &list, std::string &error)
    {
        std::vector<std::string> names;
        std::vector<bool> best, on;
        const V2Options defaults{};
        for (const OptionName &o : OPTION_NAMES)
        {
            names.push_back(o.name);
            best.push_back(defaults.*o.flag);
        }
        if (!parse_switch_list(list, names, best, on, error))
            return false;
        V2Options opt;
        for (size_t i = 0; i < names.size(); ++i)
            opt.*OPTION_NAMES[i].flag = on[i];
        options() = opt;
        return true;
    }

    /**
     * @brief Returns the switches that run_v2 uses.
     *
     * @return the current switches
     */
    const V2Options &v2_options()
    {
        return options();
    }

    /**
     * @brief Lists the switches that are on, for the log and for ablation.csv.
     *
     * @return comma-separated names in the order of OPTION_NAMES, "none" if every switch is off
     */
    std::string v2_options_string()
    {
        std::string out;
        for (const OptionName &o : OPTION_NAMES)
        {
            if (options().*o.flag)
            {
                if (!out.empty())
                    out += ',';
                out += o.name;
            }
        }
        return out.empty() ? "none" : out;
    }

    /**
     * @brief Runs the complete V2 pipeline on one image pair and times each stage.
     *
     * Same structure and timers as run_v1: stages 1-3 run on A and then on B, t_h2d and t_d2h
     * count only the input images and the panorama, smaller transfers are inside their stage,
     * and debug data is read after the end-to-end timer stops. Each stage uses the switches set
     * by v2_set_options(); with every switch off the kernels are V1's.
     *
     * @param A      left input image
     * @param B      right input image
     * @param out    panorama (valid only when true is returned); reused if it has the right size
     * @param t      per-stage times in milliseconds
     * @param debug  optional; receives keypoints, descriptors, matches, H and inlier count
     * @return       false if an image has fewer than 3 channels, no reliable homography was
     *               found or the warp failed
     */
    bool run_v2(const Image &A, const Image &B, Image &out, StageTimes &t, DebugData *debug)
    {
        if (A.c < 3 || B.c < 3)
        {
            std::fprintf(stderr, "V2 needs images with at least 3 channels\n");
            return false;
        }
        const V2Options &opt = options();
        GpuContext &ctx = gpu_context();
        GpuTimer &timer = ctx.stage_timer;
        ctx.total_timer.start();

        timer.start();
        ctx.a.upload(A);
        ctx.b.upload(B);
        t.h2d = timer.stop();

        timer.start();
        v2_preprocess(ctx.a, opt);
        v2_preprocess(ctx.b, opt);
        t.pre = timer.stop();

        timer.start();
        v2_detect(ctx.a, opt);
        v2_detect(ctx.b, opt);
        t.kp = timer.stop();

        timer.start();
        v2_describe(ctx.a, ctx, opt);
        v2_describe(ctx.b, ctx, opt);
        t.desc = timer.stop();

        timer.start();
        v2_match(ctx, opt);
        t.match = timer.stop();

        timer.start();
        int inliers = 0;
        const Homog H = v2_estimate_homography(ctx, opt, inliers);
        t.ransac = timer.stop();

        timer.start();
        const bool ok = inliers >= params::MIN_INLIERS && v2_warp_blend(ctx, H, opt);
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
