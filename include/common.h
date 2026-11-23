/**
 * @file common.h
 * @brief Data types shared by every version of the pipeline.
 *        Images are flat row-major arrays: pixel (x, y) is at index y * w + x (see idx()).
 *
 * Authors: Đỗ Tiến Đạt
 * References:
 */

#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

// Marks a function usable on both the CPU and the GPU; empty when compiled with g++.
#if defined(__CUDACC__)
#define PAN_HD __host__ __device__
#else
#define PAN_HD
#endif

namespace pan
{
    // 8-bit interleaved image (RGB when c = 3): channel k of (x, y) is data[(y * w + x) * c + k].
    struct Image
    {
        int w = 0;
        int h = 0;
        int c = 3;
        std::vector<uint8_t> data;
    };

    // Single-channel float image (grayscale, used by stages 1-3).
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
        float score = 0.0f; // Harris response
        int angle_bin = 0;  // orientation bin in [0, ANGLE_BINS), set by describe()
    };

    // 256-bit binary descriptor: bit i is (w[i / 32] >> (i % 32)) & 1.
    struct Desc
    {
        uint32_t w[8] = {};
    };

    struct Match
    {
        int ia = 0;   // index into the keypoints of A
        int ib = 0;   // index into the keypoints of B
        int dist = 0; // Hamming distance of the two descriptors
    };

    // 3x3 homography, row-major, normalized so h[8] = 1. Maps B coordinates to A coordinates.
    struct Homog
    {
        double h[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    };

    // Times of one run in milliseconds. h2d, d2h and kernels_total are filled by the GPU versions.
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

    // Intermediate results of one run, kept for the debug overlays and dumps.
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

    /**
     * @brief Computes the index of a pixel in a flat row-major array.
     *
     * @param x  pixel column
     * @param y  pixel row
     * @param w  image width in pixels
     * @return   y * w + x
     */
    PAN_HD inline int idx(int x, int y, int w)
    {
        return y * w + x;
    }

} // namespace pan
