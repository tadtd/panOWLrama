/**
 * @file cli.cpp
 * @brief Command-line parsing of the stitch program and of the --opts switch lists of V2 and V3.
 *
 * Authors: Đỗ Tiến Đạt
 * References:
 */

#include "cli.h"
#include "params.h"

#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace pan
{
    /**
     * @brief Prints the usage line to stderr.
     *
     * @param argv0  program name to show
     */
    void print_usage(const char *argv0)
    {
        std::cerr << "usage: " << argv0 << " <left> <right> <out> --version 0|1|2|3 [--runs N] [--debug] [--dump-dir DIR] [--pair NAME] [--size NAME] [--no-csv] [--kernel-times FILE] [--opts best|all|none|NAME,...]\n";
    }

    /**
     * @brief Parses the command line into out; prints an error to stderr on failure.
     *
     * @param argc  argument count from main()
     * @param argv  arguments from main()
     * @param out   parsed options
     * @return      false on too few arguments, a missing or invalid value, an unknown option,
     *              an unsupported version, --opts without --version 2 or 3, --runs below 1,
     *              or a missing input file. The --opts names are checked by v2_set_options()
     *              and v3_set_options()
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
            else if (arg == "--kernel-times")
            {
                const char *v = need_value("--kernel-times");
                if (!v)
                    return false;
                out.kernel_times = v;
            }
            else if (arg == "--opts")
            {
                const char *v = need_value("--opts");
                if (!v)
                    return false;
                out.opts = v;
                out.opts_given = true;
            }
            else
            {
                std::cerr << "unknown option: " << arg << '\n';
                print_usage(argv[0]);
                return false;
            }
        }
        if (out.version == "0" || out.version == "v0")
        {
            out.version_num = 0;
        }
        else if (out.version == "1" || out.version == "v1")
        {
            out.version_num = 1;
#ifndef PAN_WITH_CUDA
            std::cerr << "--version 1 needs the GPU build: this program was built without CUDA, use `make cuda`\n";
            return false;
#endif
        }
        else if (out.version == "2" || out.version == "v2")
        {
            out.version_num = 2;
#ifndef PAN_WITH_CUDA
            std::cerr << "--version 2 needs the GPU build: this program was built without CUDA, use `make cuda`\n";
            return false;
#endif
        }
        else if (out.version == "3" || out.version == "v3")
        {
            out.version_num = 3;
#ifndef PAN_WITH_CUDA
            std::cerr << "--version 3 needs the GPU build: this program was built without CUDA, use `make cuda`\n";
            return false;
#endif
        }
        else
        {
            std::cerr << "unknown --version: " << out.version << " (versions 0, 1, 2 and 3 are implemented)\n";
            return false;
        }
        if (out.opts_given && out.version_num != 2 && out.version_num != 3)
        {
            std::cerr << "--opts is only for --version 2 or 3\n";
            return false;
        }
        if (!out.kernel_times.empty() && out.version_num == 0)
        {
            std::cerr << "--kernel-times needs a GPU version\n";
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

    /**
     * @brief Parses an --opts list into one on/off value per switch. Shared by V2 and V3, which
     *        differ only in their switch names and their "best" set.
     *
     * The list is comma-separated. "best" sets the best values, "all" turns every switch on and
     * "none" turns every switch off. A name turns that switch on, and -name turns it off. If
     * the first item is a name, the list starts from none; if it is -name, it starts from all.
     * Later items override earlier ones. Examples: "best", "all", "none", "a,b", "best,c", "-a".
     *
     * @param list   the --opts value
     * @param names  the switch names, in the order of the output
     * @param best   the "best" value of each switch, same size as names
     * @param on     output, the value of each switch (unchanged on failure)
     * @param error  message for an empty list or an unknown name (unchanged on success)
     * @return       false if the list is empty or holds an unknown name
     */
    bool parse_switch_list(const std::string &list, const std::vector<std::string> &names,
                           const std::vector<bool> &best, std::vector<bool> &on, std::string &error)
    {
        std::vector<std::string> items;
        std::stringstream ss(list);
        std::string item;
        while (std::getline(ss, item, ','))
            if (!item.empty())
                items.push_back(item);
        if (items.empty())
        {
            error = "--opts needs at least one name";
            return false;
        }
        std::vector<bool> value(names.size(), items[0][0] == '-');
        for (const std::string &it : items)
        {
            if (it == "best")
            {
                value = best;
                continue;
            }
            if (it == "all" || it == "none")
            {
                value.assign(names.size(), it == "all");
                continue;
            }
            const bool enable = it[0] != '-';
            const std::string name = enable ? it : it.substr(1);
            bool found = false;
            for (size_t i = 0; i < names.size(); ++i)
            {
                if (name == names[i])
                {
                    value[i] = enable;
                    found = true;
                }
            }
            if (!found)
            {
                error = "unknown --opts name: " + name + " (known: best, all, none";
                for (const std::string &n : names)
                    error += ", " + n;
                error += ")";
                return false;
            }
        }
        on = value;
        return true;
    }

} // namespace pan
