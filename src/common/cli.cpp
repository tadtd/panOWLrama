/**
 * @file cli.cpp
 * @brief Command-line parsing of the stitch program.
 *
 * Authors: Đỗ Tiến Đạt (23120119)
 * References:
 */

#include "cli.h"
#include "params.h"

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

namespace pan
{
    /**
     * @brief Prints the usage line to stderr.
     *
     * @param argv0  program name to show
     */
    void print_usage(const char *argv0)
    {
        std::cerr << "usage: " << argv0 << " <left> <right> <out> --version 0 [--runs N] [--debug] [--dump-dir DIR] [--pair NAME] [--size NAME] [--no-csv]\n";
    }

    /**
     * @brief Parses the command line into out; prints an error to stderr on failure.
     *
     * @param argc  argument count from main()
     * @param argv  arguments from main()
     * @param out   parsed options
     * @return      false on too few arguments, a missing or invalid value, an unknown option,
     *              an unsupported version, --runs below 1, or a missing input file
     */
    bool parse_args(int argc, char **argv, Options &out)
    {
        out.runs = params::DEFAULT_RUNS;
        if (argc < 4)
        {
            print_usage(argv[0]);
            return false;
        }
        out.left = argv[1];
        out.right = argv[2];
        out.out = argv[3];
        for (int i = 4; i < argc; ++i)
        {
            const std::string arg = argv[i];
            auto need_value = [&](const char *name) -> const char *
            {
                if (i + 1 >= argc)
                {
                    std::cerr << name << " needs a value\n";
                    return nullptr;
                }
                return argv[++i];
            };
            if (arg == "--version")
            {
                const char *v = need_value("--version");
                if (!v)
                    return false;
                out.version = v;
            }
            else if (arg == "--runs")
            {
                const char *v = need_value("--runs");
                if (!v)
                    return false;
                try
                {
                    out.runs = std::stoi(v);
                }
                catch (const std::exception &)
                {
                    std::cerr << "--runs needs an integer\n";
                    return false;
                }
            }
            else if (arg == "--debug")
            {
                out.debug = true;
            }
            else if (arg == "--dump-dir")
            {
                const char *v = need_value("--dump-dir");
                if (!v)
                    return false;
                out.dump_dir = v;
            }
            else if (arg == "--pair")
            {
                const char *v = need_value("--pair");
                if (!v)
                    return false;
                out.pair = v;
            }
            else if (arg == "--size")
            {
                const char *v = need_value("--size");
                if (!v)
                    return false;
                out.size = v;
            }
            else if (arg == "--no-csv")
            {
                out.csv = false;
            }
            else
            {
                std::cerr << "unknown option: " << arg << '\n';
                print_usage(argv[0]);
                return false;
            }
        }
        if (out.version != "0" && out.version != "v0")
        {
            std::cerr << "only --version 0 is implemented\n";
            return false;
        }
        if (out.runs < 1)
        {
            std::cerr << "--runs must be >= 1\n";
            return false;
        }
        if (!std::filesystem::exists(out.left) || !std::filesystem::exists(out.right))
        {
            std::cerr << "input image does not exist\n";
            return false;
        }
        if (out.debug && out.dump_dir.empty())
            out.dump_dir = "results/debug";
        return true;
    }

} // namespace pan
