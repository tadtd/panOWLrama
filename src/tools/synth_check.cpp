/**
 * @file synth_check.cpp
 * @brief synth_check: correctness check of V0 against a known homography.
 *        Builds a synthetic image B from A with a ground-truth H (B -> A, same convention as the
 *        pipeline), runs the V0 pipeline once, and prints the max corner error of the estimated H.
 *
 * usage: synth_check <image_A> <out_dir>
 * output (stdout): one CSV row  size,kp_a,kp_b,matches,inliers,max_corner_error_px
 * files: <out_dir>/B.png, panorama.png, H_true.txt, H_est.txt
 *
 * Authors: Đỗ Tiến Đạt (23120119)
 * References:
 */

#include "debug_io.h"
#include "homography_math.h"
#include "image_io.h"
#include "v0_sequential.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <string>

using namespace pan;

namespace
{
    /**
     * @brief Builds the ground-truth homography, with the same geometry at every resolution:
     *        shift by a quarter of the width, small rotation and perspective.
     *
     * @param w  image width in pixels, which scales the translation and perspective terms
     * @return   homography mapping B coordinates to A coordinates
     */
    Homog ground_truth(int w)
    {
        const double s = w / 1280.0;
        Homog H;
        const double h[9] = {0.97, -0.03, 320.0 * s, 0.02, 0.99, 15.0 * s, 4.0e-5 / s, -1.0e-5 / s, 1.0};
        for (int i = 0; i < 9; ++i)
            H.h[i] = h[i];
        return H;
    }

    /**
     * @brief Warps A into a new image: B(x, y) = A(H [x, y, 1]) with bilinear sampling.
     *
     * @param A  source RGB image
     * @param H  homography mapping B coordinates to A coordinates
     * @return   B, the same size as A; black where the point falls outside A
     */
    Image warp_by(const Image &A, const Homog &H)
    {
        Image B = make_image(A.w, A.h, 3);
        for (int y = 0; y < A.h; ++y)
            for (int x = 0; x < A.w; ++x)
            {
                double ax, ay;
                if (!apply_h(H, x, y, ax, ay) || ax < 0.0 || ay < 0.0 || ax > A.w - 1.0 || ay > A.h - 1.0)
                    continue;
                const int x0 = std::min(static_cast<int>(ax), A.w - 2);
                const int y0 = std::min(static_cast<int>(ay), A.h - 2);
                const double tx = ax - x0, ty = ay - y0;
                for (int c = 0; c < 3; ++c)
                {
                    auto P = [&](int xx, int yy)
                    { return static_cast<double>(A.data[static_cast<size_t>(idx(xx, yy, A.w)) * 3 + c]); };
                    const double v = (1 - tx) * (1 - ty) * P(x0, y0) + tx * (1 - ty) * P(x0 + 1, y0) +
                                     (1 - tx) * ty * P(x0, y0 + 1) + tx * ty * P(x0 + 1, y0 + 1);
                    B.data[static_cast<size_t>(idx(x, y, A.w)) * 3 + c] = static_cast<uint8_t>(std::lround(v));
                }
            }
        return B;
    }

} // namespace

/**
 * @brief Runs the synthetic check and prints its CSV row (see the file header for the output).
 *
 * @param argc  argument count
 * @param argv  arguments: <image_A> <out_dir>
 * @return      0 on success, 2 on wrong usage, 1 if the image could not be loaded or stitching failed
 */
int main(int argc, char **argv)
{
    if (argc != 3)
    {
        std::cerr << "usage: " << argv[0] << " <image_A> <out_dir>\n";
        return 2;
    }
    const std::string dir = argv[2];
    std::filesystem::create_directories(dir);

    Image A;
    if (!load_image(argv[1], A))
        return 1;
    const Homog Ht = ground_truth(A.w);
    const Image B = warp_by(A, Ht);
    save_image(dir + "/B.png", B);
    dump_homography(dir + "/H_true.txt", Ht);

    Image pano;
    StageTimes t;
    DebugData dbg;
    const bool ok = run_v0(A, B, pano, t, &dbg);
    if (ok)
    {
        save_image(dir + "/panorama.png", pano);
        dump_homography(dir + "/H_est.txt", dbg.H);
    }
    std::printf("%dx%d,%zu,%zu,%zu,%d,", A.w, A.h, dbg.kps_a.size(), dbg.kps_b.size(), dbg.matches.size(), dbg.inliers);
    if (ok)
        std::printf("%.4f\n", corner_error(Ht, dbg.H, B.w, B.h));
    else
        std::printf("FAILED\n");
    return ok ? 0 : 1;
}
