/**
 * @file cli.h
 * @brief Command-line options of the stitch program.
 *
 * Authors: Đỗ Tiến Đạt (23120119)
 * References:
 */

#pragma once

#include <string>

namespace pan
{
    struct Options
    {
        std::string left;             // left image (A)
        std::string right;            // right image (B)
        std::string out;              // output panorama
        std::string version = "0";    // implementation to run (only V0 so far)
        int runs = 5;                 // timed runs after the warm-up run
        bool debug = false;           // write overlays and binary dumps
        bool csv = true;              // print one CSV timing row per run on stdout
        std::string dump_dir;         // folder for debug outputs (default results/debug)
        std::string pair = "pair";    // pair name written in the CSV
        std::string size = "unknown"; // size name written in the CSV
    };

    // Documented in src/common/cli.cpp.
    void print_usage(const char *argv0);
    bool parse_args(int argc, char **argv, Options &out);

} // namespace pan
