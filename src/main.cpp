/**
 * @file main.cpp
 * @brief Entry point of the stitch program.
 *
 * Authors: Đỗ Tiến Đạt
 * References:
 */

#include "cli.h"
#include "debug_io.h"
#include "image_io.h"
#include "params.h"
#include "timer.h"
#include "v0_sequential.h"
#ifdef PAN_WITH_CUDA
#include "v1_cuda.h"
#include "v2_cuda.h"
#include "v3_cuda.h"
#endif

#include <iostream>
#include <string>
#include <vector>

/**
 * @brief stitch <left> <right> <out> --version 0|1|2|3 [--runs N] [--pair NAME] [--size NAME] [--debug --dump-dir DIR] [--kernel-times FILE] [--opts LIST]
 *
 * Loads the pair, does one untimed warm-up run, then --runs timed runs (one CSV row
 * each on stdout), saves the panorama and prints the mean/min summary on stderr.
 * Image loading and saving are not timed. --kernel-times adds one more run, not part
 * of the timed runs, that synchronizes after every kernel and writes their times.
 * --opts picks the V2 or V3 optimizations (best by default: for V2 the switches kept by the
 * ablation, for V3 every switch until its ablation has run; all turns every switch on; none
 * runs V1's kernels for V2 and V2 best for V3).
 *
 * @param argc  argument count
 * @param argv  arguments, see the usage above
 * @return      0 on success, 2 on invalid arguments, 1 if loading, stitching or saving failed
 */
int main(int argc, char** argv) {
    pan::Options opt;
    if (!pan::parse_args(argc, argv, opt)) return 2;

    pan::Image A, B;
    if (!pan::load_pair(opt.left, opt.right, A, B)) return 1;

    bool (*run)(const pan::Image&, const pan::Image&, pan::Image&, pan::StageTimes&, pan::DebugData*) = pan::run_v0;
    std::string device = "CPU";
    const std::string version = "v" + std::to_string(opt.version_num);
#ifdef PAN_WITH_CUDA
    if (opt.version_num == 1) {
        run = pan::run_v1;
        device = pan::gpu_device_name();
    } else if (opt.version_num == 2) {
        std::string error;
        if (!pan::v2_set_options(opt.opts, error)) {
            std::cerr << error << '\n';
            return 2;
        }
        run = pan::run_v2;
        device = pan::gpu_device_name();
    } else if (opt.version_num == 3) {
        std::string error;
        if (!pan::v3_set_options(opt.opts, error)) {
            std::cerr << error << '\n';
            return 2;
        }
        run = pan::run_v3;
        device = pan::gpu_device_name();
    }
#endif

    std::cerr << "device " << device << (opt.version_num == 0 ? " g++ single-thread" : "") << '\n';
#ifdef PAN_WITH_CUDA
    if (opt.version_num == 2) std::cerr << "v2 opts " << pan::v2_options_string() << '\n';
    if (opt.version_num == 3) std::cerr << "v3 opts " << pan::v3_options_string() << '\n';
#endif
    std::cerr << "left " << A.w << "x" << A.h << " right " << B.w << "x" << B.h << '\n';
    pan::params::print_params(std::cerr);

    // Warm-up run; also tells us early whether the pair can be stitched at all.
    pan::Image out;
#ifdef PAN_WITH_CUDA
    // V3 page-locks A, B and out. Declared after them, so it is destroyed first and
    // unregisters them on every return path before they are freed.
    struct HostPinRelease {
        ~HostPinRelease() { pan::v3_release_host(); }
    } host_pin_release;
#endif
    pan::StageTimes warm_t;
    pan::DebugData debug;
    if (!run(A, B, out, warm_t, &debug)) {
        std::cerr << "stitching failed: keypoints A=" << debug.kps_a.size()
                  << " B=" << debug.kps_b.size()
                  << " matches=" << debug.matches.size()
                  << " inliers=" << debug.inliers << " (need >= " << pan::params::MIN_INLIERS << ")\n";
        if (opt.debug) pan::dump_debug_outputs(opt.dump_dir, A, B, A, debug);
        return 1;
    }

    // Timed runs; the debug data is collected on the last one.
    std::vector<pan::StageTimes> times;
    if (opt.csv) std::cout << pan::csv_header() << '\n';
    for (int r = 0; r < opt.runs; ++r) {
        pan::StageTimes t;
        pan::DebugData* dbg = (opt.debug && r == opt.runs - 1) ? &debug : nullptr;
        if (!run(A, B, out, t, dbg)) return 1;
        times.push_back(t);
        if (opt.csv) std::cout << pan::csv_row(device, version, opt.pair, opt.size, r, t) << '\n';
    }

    if (!pan::save_image(opt.out, out)) return 1;
    if (opt.debug) {
        if (!pan::dump_debug_outputs(opt.dump_dir, A, B, out, debug)) {
            std::cerr << "warning: failed to write some debug outputs\n";
        }
        std::cerr << "keypoints A=" << debug.kps_a.size()
                  << " B=" << debug.kps_b.size()
                  << " matches=" << debug.matches.size()
                  << " inliers=" << debug.inliers << '\n';
    }
    pan::print_summary(std::cerr, times);

#ifdef PAN_WITH_CUDA
    if (!opt.kernel_times.empty()) {
        pan::StageTimes profile_t;
        pan::gpu_profile_begin();
        if (!run(A, B, out, profile_t, nullptr)) return 1;
        if (!pan::gpu_profile_write(opt.kernel_times)) {
            std::cerr << "failed to write " << opt.kernel_times << '\n';
            return 1;
        }
    }
#endif
    return 0;
}
