/**
 * @file cli.h
 * @brief Command-line options of the stitch program.
 *
 * Authors: Đỗ Tiến Đạt
 * References:
 */

#pragma once

#include <string>
#include <vector>

namespace pan
{
    struct Options
    {
        std::string left;             // left image (A)
        std::string right;            // right image (B)
        std::string out;              // output panorama
        std::string version = "0";    // implementation to run, as given on the command line
        int version_num = 0;          // the same as a number
        int runs = 5;                 // timed runs after the warm-up run
        bool debug = false;           // write overlays and binary dumps
        bool csv = true;              // print one CSV timing row per run on stdout
        std::string dump_dir;         // folder for debug outputs (default results/debug)
        std::string pair = "pair";    // pair name written in the CSV
        std::string size = "unknown"; // size name written in the CSV
        std::string kernel_times;     // file for the per-kernel profile of one extra run (GPU only)
        std::string opts = "best";    // V2 or V3 optimizations to turn on: best, all, none or a comma-separated list
        bool opts_given = false;      // --opts was on the command line
    };

    // Documented in src/common/cli.cpp.
    void print_usage(const char *argv0);
    bool parse_args(int argc, char **argv, Options &out);
    bool parse_switch_list(const std::string &list, const std::vector<std::string> &names,
                           const std::vector<bool> &best, std::vector<bool> &on, std::string &error);

} // namespace pan
