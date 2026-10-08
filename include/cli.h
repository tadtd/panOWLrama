#pragma once

#include <string>

namespace pan
{
    struct Options
    {
        std::string left;
        std::string right;
        std::string out;
        std::string version = "0";
        int runs = 5;
        bool debug = false;
        bool csv = true;
        std::string dump_dir;
        std::string pair = "pair";
        std::string size = "unknown";
    };

    void print_usage(const char *argv0);
    bool parse_args(int argc, char **argv, Options &out);

} // namespace pan
