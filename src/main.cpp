/**
 * @file main.cpp
 * @brief Entry point of the stitch program.
 *
 * Authors: Đỗ Tiến Đạt (23120119)
 * References:
 */

#include "cli.h"
#include "debug_io.h"
#include "image_io.h"
#include "params.h"
#include "timer.h"
#include "v0_sequential.h"

#include <iostream>
#include <vector>

/**
 * @brief stitch <left> <right> <out> --version 0 [--runs N] [--pair NAME] [--size NAME] [--debug --dump-dir DIR]
 *
 * Loads the pair, does one untimed warm-up run, then --runs timed runs (one CSV row
 * each on stdout), saves the panorama and prints the mean/min summary on stderr.
 * Image loading and saving are not timed.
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

    std::cerr << "device CPU g++ single-thread\n";
    std::cerr << "left " << A.w << "x" << A.h << " right " << B.w << "x" << B.h << '\n';
    pan::params::print_params(std::cerr);

    // Warm-up run; also tells us early whether the pair can be stitched at all.
    pan::Image out;
    pan::StageTimes warm_t;
    pan::DebugData debug;
    if (!pan::run_v0(A, B, out, warm_t, &debug)) {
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
        if (!pan::run_v0(A, B, out, t, dbg)) return 1;
        times.push_back(t);
        if (opt.csv) std::cout << pan::csv_row("CPU", "v0", opt.pair, opt.size, r, t) << '\n';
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
    return 0;
}
