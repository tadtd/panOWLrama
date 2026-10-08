#include "cli.h"
#include "debug_io.h"
#include "image_io.h"
#include "params.h"
#include "timer.h"
#include "v0_sequential.h"

#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    pan::Options opt;
    if (!pan::parse_args(argc, argv, opt)) return 2;

    pan::Image A, B;
    if (!pan::load_pair(opt.left, opt.right, A, B)) return 1;

    std::cerr << "device CPU g++ single-thread\n";
    std::cerr << "left " << A.w << "x" << A.h << " right " << B.w << "x" << B.h << '\n';
    pan::params::print_params(std::cerr);

    pan::Image warm;
    pan::StageTimes warm_t;
    pan::run_v0(A, B, warm, warm_t, nullptr);

    std::vector<pan::StageTimes> times;
    pan::Image out;
    pan::DebugData debug;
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
