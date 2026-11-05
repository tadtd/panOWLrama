/**
 * @file debug_io.cpp
 * @brief Debug overlays (keypoints, matches) and binary/text dumps of intermediate results.
 *
 * Authors: Đỗ Tiến Đạt (23120119)
 * References:
 *   - J. E. Bresenham, "Algorithm for Computer Control of a Digital Plotter", IBM Systems Journal 4(1), 1965.
 */

#include "debug_io.h"
#include "image_io.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>

namespace pan
{
    namespace
    {

        /**
         * @brief Sets one pixel, ignoring points outside the image.
         *
         * @param img  image to draw on; left unchanged if it has fewer than 3 channels
         * @param x    pixel column
         * @param y    pixel row
         * @param r    red value
         * @param g    green value
         * @param b    blue value
         */
        void set_px(Image &img, int x, int y, uint8_t r, uint8_t g, uint8_t b)
        {
            if (x < 0 || y < 0 || x >= img.w || y >= img.h || img.c < 3)
                return;
            const size_t p = static_cast<size_t>(idx(x, y, img.w)) * img.c;
            img.data[p] = r;
            img.data[p + 1] = g;
            img.data[p + 2] = b;
        }

        /**
         * @brief Draws a Bresenham line from (x0, y0) to (x1, y1), clipped to the image.
         *
         * @param img  image to draw on
         * @param x0   start column
         * @param y0   start row
         * @param x1   end column
         * @param y1   end row
         * @param r    red value
         * @param g    green value
         * @param b    blue value
         */
        void line(Image &img, int x0, int y0, int x1, int y1, uint8_t r, uint8_t g, uint8_t b)
        {
            const int dx = std::abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
            const int dy = -std::abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
            int err = dx + dy;
            while (true)
            {
                set_px(img, x0, y0, r, g, b);
                if (x0 == x1 && y0 == y1)
                    break;
                const int e2 = 2 * err;
                if (e2 >= dy)
                {
                    err += dy;
                    x0 += sx;
                }
                if (e2 <= dx)
                {
                    err += dx;
                    y0 += sy;
                }
            }
        }

    } // namespace

    /**
     * @brief Draws a red 9x9 cross on every keypoint.
     *
     * @param img  image to draw on
     * @param kps  keypoints to mark
     */
    void draw_keypoints(Image &img, const std::vector<Keypoint> &kps)
    {
        for (const auto &kp : kps)
        {
            for (int d = -4; d <= 4; ++d)
            {
                set_px(img, kp.x + d, kp.y, 255, 0, 0);
                set_px(img, kp.x, kp.y + d, 255, 0, 0);
            }
        }
    }

    /**
     * @brief Draws A and B side by side with one line per match: green = RANSAC inlier, red = outlier.
     *
     * Matches with out-of-range keypoint indices are skipped.
     *
     * @param A            left image
     * @param B            right image
     * @param kpsA         keypoints of A
     * @param kpsB         keypoints of B
     * @param matches      matches to draw
     * @param inlier_mask  non-zero for inlier matches; a match past its end counts as an outlier
     * @return             RGB image of size (A.w + B.w) x max(A.h, B.h)
     */
    Image draw_matches(const Image &A, const Image &B,
                       const std::vector<Keypoint> &kpsA,
                       const std::vector<Keypoint> &kpsB,
                       const std::vector<Match> &matches,
                       const std::vector<uint8_t> &inlier_mask)
    {
        Image out = make_image(A.w + B.w, std::max(A.h, B.h), 3);
        for (int y = 0; y < A.h; ++y)
            for (int x = 0; x < A.w; ++x)
            {
                const size_t s = static_cast<size_t>(idx(x, y, A.w)) * A.c;
                const size_t d = static_cast<size_t>(idx(x, y, out.w)) * 3;
                out.data[d] = A.data[s];
                out.data[d + 1] = A.data[s + 1];
                out.data[d + 2] = A.data[s + 2];
            }
        for (int y = 0; y < B.h; ++y)
            for (int x = 0; x < B.w; ++x)
            {
                const size_t s = static_cast<size_t>(idx(x, y, B.w)) * B.c;
                const size_t d = static_cast<size_t>(idx(x + A.w, y, out.w)) * 3;
                out.data[d] = B.data[s];
                out.data[d + 1] = B.data[s + 1];
                out.data[d + 2] = B.data[s + 2];
            }
        for (size_t i = 0; i < matches.size(); ++i)
        {
            const auto &m = matches[i];
            if (m.ia < 0 || m.ib < 0 || m.ia >= static_cast<int>(kpsA.size()) || m.ib >= static_cast<int>(kpsB.size()))
                continue;
            const bool inlier = i < inlier_mask.size() && inlier_mask[i];
            line(out, kpsA[m.ia].x, kpsA[m.ia].y, A.w + kpsB[m.ib].x, kpsB[m.ib].y,
                 inlier ? 0 : 255, inlier ? 255 : 0, 0);
        }
        return out;
    }

    /**
     * @brief Writes keypoints as a binary dump: uint64 count, then the raw structs.
     *
     * @param path  output file
     * @param kps   keypoints to write
     * @return      false if the file could not be written
     */
    bool dump_keypoints(const std::string &path, const std::vector<Keypoint> &kps)
    {
        std::ofstream out(path, std::ios::binary);
        if (!out)
            return false;
        const uint64_t n = kps.size();
        out.write(reinterpret_cast<const char *>(&n), sizeof(n));
        out.write(reinterpret_cast<const char *>(kps.data()), static_cast<std::streamsize>(kps.size() * sizeof(Keypoint)));
        return static_cast<bool>(out);
    }

    /**
     * @brief Writes descriptors as a binary dump: uint64 count, then the raw structs.
     *
     * @param path  output file
     * @param desc  descriptors to write
     * @return      false if the file could not be written
     */
    bool dump_descriptors(const std::string &path, const std::vector<Desc> &desc)
    {
        std::ofstream out(path, std::ios::binary);
        if (!out)
            return false;
        const uint64_t n = desc.size();
        out.write(reinterpret_cast<const char *>(&n), sizeof(n));
        out.write(reinterpret_cast<const char *>(desc.data()), static_cast<std::streamsize>(desc.size() * sizeof(Desc)));
        return static_cast<bool>(out);
    }

    /**
     * @brief Writes matches as a binary dump: uint64 count, then the raw structs.
     *
     * @param path     output file
     * @param matches  matches to write
     * @return         false if the file could not be written
     */
    bool dump_matches(const std::string &path, const std::vector<Match> &matches)
    {
        std::ofstream out(path, std::ios::binary);
        if (!out)
            return false;
        const uint64_t n = matches.size();
        out.write(reinterpret_cast<const char *>(&n), sizeof(n));
        out.write(reinterpret_cast<const char *>(matches.data()), static_cast<std::streamsize>(matches.size() * sizeof(Match)));
        return static_cast<bool>(out);
    }

    /**
     * @brief Writes H as 3 text rows with full double precision.
     *
     * @param path  output file
     * @param H     homography to write
     * @return      false if the file could not be written
     */
    bool dump_homography(const std::string &path, const Homog &H)
    {
        std::ofstream out(path);
        if (!out)
            return false;
        out << std::setprecision(17);
        for (int r = 0; r < 3; ++r)
        {
            out << H.h[r * 3] << ' ' << H.h[r * 3 + 1] << ' ' << H.h[r * 3 + 2] << '\n';
        }
        return static_cast<bool>(out);
    }

    /**
     * @brief Writes the counts of each stage, one per line, then the 3 rows of H (read by the notebook).
     *
     * @param path   output file
     * @param debug  results of the run
     * @return       false if the file could not be written
     */
    bool dump_stage_summary(const std::string &path, const DebugData &debug)
    {
        std::ofstream out(path);
        if (!out)
            return false;
        out << "keypoints_a " << debug.kps_a.size() << '\n'
            << "keypoints_b " << debug.kps_b.size() << '\n'
            << "descriptors_a " << debug.desc_a.size() << '\n'
            << "descriptors_b " << debug.desc_b.size() << '\n'
            << "matches " << debug.matches.size() << '\n'
            << "inliers " << debug.inliers << '\n';
        for (int r = 0; r < 3; ++r)
            out << debug.H.h[r * 3] << ' ' << debug.H.h[r * 3 + 1] << ' ' << debug.H.h[r * 3 + 2] << '\n';
        return static_cast<bool>(out);
    }

    /**
     * @brief Writes every debug output of one run into dir.
     *
     * Images: keypoints_A/B.png, matches.png, panorama.png. Binary dumps (golden data
     * used to check the GPU versions stage by stage): keypoints_A/B.bin, desc_A/B.bin,
     * matches.bin. Text: H.txt and summary.txt.
     *
     * @param dir    output folder (created if missing)
     * @param A      left input image
     * @param B      right input image
     * @param pano   panorama to save
     * @param debug  intermediate results of the run
     * @return       false if any file could not be written
     */
    bool dump_debug_outputs(const std::string &dir, const Image &A, const Image &B,
                            const Image &pano, const DebugData &debug)
    {
        std::filesystem::create_directories(dir);
        Image ka = A;
        Image kb = B;
        draw_keypoints(ka, debug.kps_a);
        draw_keypoints(kb, debug.kps_b);
        bool ok = true;
        ok = save_image(dir + "/keypoints_A.png", ka) && ok;
        ok = save_image(dir + "/keypoints_B.png", kb) && ok;
        ok = save_image(dir + "/matches.png", draw_matches(A, B, debug.kps_a, debug.kps_b, debug.matches, debug.inlier_mask)) && ok;
        ok = save_image(dir + "/panorama.png", pano) && ok;
        ok = dump_keypoints(dir + "/keypoints_A.bin", debug.kps_a) && ok;
        ok = dump_keypoints(dir + "/keypoints_B.bin", debug.kps_b) && ok;
        ok = dump_descriptors(dir + "/desc_A.bin", debug.desc_a) && ok;
        ok = dump_descriptors(dir + "/desc_B.bin", debug.desc_b) && ok;
        ok = dump_matches(dir + "/matches.bin", debug.matches) && ok;
        ok = dump_homography(dir + "/H.txt", debug.H) && ok;
        ok = dump_stage_summary(dir + "/summary.txt", debug) && ok;
        return ok;
    }

} // namespace pan
