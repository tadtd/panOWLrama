#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace pan
{
    struct Image
    {
        int w = 0;
        int h = 0;
        int c = 3;
        std::vector<uint8_t> data;
    };

    struct ImageF
    {
        int w = 0;
        int h = 0;
        std::vector<float> data;
    };

    struct Keypoint
    {
        int x = 0;
        int y = 0;
        float score = 0.0f;
        int angle_bin = 0;
    };

    struct Desc
    {
        uint32_t w[8] = {};
    };

    struct Match
    {
        int ia = 0;
        int ib = 0;
        int dist = 0;
    };

    struct Homog
    {
        double h[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    };

    struct StageTimes
    {
        double pre = 0.0;
        double kp = 0.0;
        double desc = 0.0;
        double match = 0.0;
        double ransac = 0.0;
        double warp = 0.0;
        double h2d = 0.0;
        double d2h = 0.0;
        double kernels_total = 0.0;
        double end_to_end = 0.0;
    };

    struct DebugData
    {
        std::vector<Keypoint> kps_a;
        std::vector<Keypoint> kps_b;
        std::vector<Desc> desc_a;
        std::vector<Desc> desc_b;
        std::vector<Match> matches;
        std::vector<uint8_t> inlier_mask;
        Homog H;
        int inliers = 0;
    };

    inline int idx(int x, int y, int w)
    {
        return y * w + x;
    }

} // namespace pan
