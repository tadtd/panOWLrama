/**
 * @file test_common.cpp
 * @brief Unit tests of the shared helpers (run with `make test`).
 *
 * Authors: Đỗ Tiến Đạt
 * References:
 */

#include "cli.h"
#include "homography_math.h"
#include "image_io.h"
#include "orb_pattern.h"
#include "params.h"
#include "ransac_samples.h"
#include "v0_sequential.h"

#include <cassert>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

using namespace pan;

int main() {
    // Blur: a single bright pixel stays brighter than the far corner.
    Image img = make_image(8, 8, 3);
    img.data[static_cast<size_t>(idx(4, 4, 8)) * 3] = 255;
    ImageF tmp;
    ImageF blur = to_gray_blur(img, tmp);
    assert(blur.w == 8 && blur.h == 8);
    assert(blur.data[idx(4, 4, 8)] > blur.data[idx(0, 0, 8)]);

    // 3x3 inverse: H^-1 (H p) = p.
    Homog H;
    H.h[0] = 1.1; H.h[1] = 0.2; H.h[2] = 10.0;
    H.h[3] = -0.1; H.h[4] = 0.9; H.h[5] = 4.0;
    H.h[6] = 0.0005; H.h[7] = -0.0002; H.h[8] = 1.0;
    Homog inv;
    assert(invert3x3(H, inv));
    double x, y, xx, yy;
    assert(apply_h(H, 20.0, 30.0, x, y));
    assert(apply_h(inv, x, y, xx, yy));
    assert(std::hypot(xx - 20.0, yy - 30.0) < 1.0e-8);

    // 4-point DLT recovers H from 4 exact correspondences.
    double src[4][2] = {{0,0},{10,0},{10,10},{0,10}};
    double dst[4][2];
    for (int i = 0; i < 4; ++i) assert(apply_h(H, src[i][0], src[i][1], dst[i][0], dst[i][1]));
    Homog fit;
    assert(solve_dlt_4pt(src, dst, fit));
    assert(corner_error(H, fit, 11, 11) < 1.0e-5);

    // Degenerate-sample rejection.
    assert(!is_degenerate4(src));
    double collinear3[4][2] = {{0,0},{100,100},{200,200},{300,0}};
    assert(is_degenerate4(collinear3));

    // RANSAC samples: same seed -> same samples, 4 distinct valid indices each.
    SampleSet a = generate_samples(20, 8, 1234);
    SampleSet b = generate_samples(20, 8, 1234);
    assert(a.idx == b.idx);
    for (int s = 0; s < a.n_samples; ++s) {
        for (int i = 0; i < 4; ++i) {
            assert(a.idx[s * 4 + i] >= 0 && a.idx[s * 4 + i] < 20);
            for (int j = i + 1; j < 4; ++j) assert(a.idx[s * 4 + i] != a.idx[s * 4 + j]);
        }
    }

    // The descriptor pattern stays inside its radius (and so inside the border margin).
    const auto& table = get_pattern_table();
    for (const auto& bin : table) for (const auto& p : bin) {
        assert(std::abs(p.x1) <= params::PATTERN_RADIUS);
        assert(std::abs(p.y1) <= params::PATTERN_RADIUS);
        assert(std::abs(p.x2) <= params::PATTERN_RADIUS);
        assert(std::abs(p.y2) <= params::PATTERN_RADIUS);
    }

    // Hamming distance.
    Desc d1{}, d2{};
    d2.w[0] = 1u;
    assert(hamming(d1, d1) == 0);
    assert(hamming(d1, d2) == 1);

    // --opts switch lists (shared by V2 and V3).
    const std::vector<std::string> names = {"a", "b", "c"};
    const std::vector<bool> best = {true, false, true};
    std::vector<bool> on;
    std::string error;
    assert(parse_switch_list("best", names, best, on, error) && on == best);
    assert(parse_switch_list("all", names, best, on, error) && on == std::vector<bool>({true, true, true}));
    assert(parse_switch_list("b", names, best, on, error) && on == std::vector<bool>({false, true, false}));
    assert(parse_switch_list("-b", names, best, on, error) && on == std::vector<bool>({true, false, true}));
    assert(parse_switch_list("best,b,-c", names, best, on, error) && on == std::vector<bool>({true, true, false}));
    assert(parse_switch_list("none,c", names, best, on, error) && on == std::vector<bool>({false, false, true}));
    const std::vector<bool> before = on;
    assert(!parse_switch_list("a,bogus", names, best, on, error) && !error.empty() && on == before);
    assert(!parse_switch_list(",", names, best, on, error));

    std::cout << "test_common passed\n";
    return 0;
}
