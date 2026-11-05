/**
 * @file timer.h
 * @brief CPU stopwatch and CSV output of the per-stage times.
 *
 * Authors: Đỗ Tiến Đạt (23120119)
 * References:
 */

#pragma once

#include "common.h"

#include <chrono>
#include <iosfwd>
#include <string>
#include <vector>

namespace pan
{
    // Wall-clock stopwatch in milliseconds (std::chrono::high_resolution_clock).
    class CpuTimer
    {
    public:
        /** @brief Records the current time as the start of the measurement. */
        void start() { t0_ = clock::now(); }

        /**
         * @brief Reads the elapsed time; the timer keeps its start, so it can be read again.
         *
         * @return milliseconds since the last start()
         */
        double stop() const
        {
            const auto t1 = clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0_).count();
        }

    private:
        using clock = std::chrono::high_resolution_clock;
        clock::time_point t0_;
    };

    // Documented in src/common/timer.cpp.
    const char *csv_header();
    std::string csv_row(const std::string &device, const std::string &version,
                        const std::string &pair, const std::string &size, int run,
                        const StageTimes &t);
    StageTimes summarize_mean(const std::vector<StageTimes> &runs);
    StageTimes summarize_min(const std::vector<StageTimes> &runs);
    void print_summary(std::ostream &os, const std::vector<StageTimes> &runs);

} // namespace pan
