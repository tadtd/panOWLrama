/**
 * @file timer.cpp
 * @brief CSV output and summaries of the per-stage times.
 *
 * Authors: Đỗ Tiến Đạt (23120119)
 * References:
 */

#include "timer.h"

#include <iomanip>
#include <numeric>
#include <ostream>
#include <sstream>

namespace pan
{
    // CSV columns shared by every version (the GPU-only columns are 0 for V0).
    const char *csv_header()
    {
        return "device,version,pair,size,run,t_preprocess,t_keypoints,t_describe,t_match,t_ransac,t_warp_blend,t_kernels_total,t_h2d,t_d2h,t_end_to_end";
    }

    // One CSV row, times in ms with 3 decimals.
    std::string csv_row(const std::string &device, const std::string &version,
                        const std::string &pair, const std::string &size, int run,
                        const StageTimes &t)
    {
        std::ostringstream os;
        os << std::fixed << std::setprecision(3)
           << device << ',' << version << ',' << pair << ',' << size << ',' << run << ','
           << t.pre << ',' << t.kp << ',' << t.desc << ',' << t.match << ','
           << t.ransac << ',' << t.warp << ',' << t.kernels_total << ','
           << t.h2d << ',' << t.d2h << ',' << t.end_to_end;
        return os.str();
    }

    // Per-column mean over the runs.
    StageTimes summarize_mean(const std::vector<StageTimes> &runs)
    {
        StageTimes out;
        if (runs.empty())
            return out;
        for (const auto &t : runs)
        {
            out.pre += t.pre;
            out.kp += t.kp;
            out.desc += t.desc;
            out.match += t.match;
            out.ransac += t.ransac;
            out.warp += t.warp;
            out.h2d += t.h2d;
            out.d2h += t.d2h;
            out.kernels_total += t.kernels_total;
            out.end_to_end += t.end_to_end;
        }
        const double n = static_cast<double>(runs.size());
        out.pre /= n;
        out.kp /= n;
        out.desc /= n;
        out.match /= n;
        out.ransac /= n;
        out.warp /= n;
        out.h2d /= n;
        out.d2h /= n;
        out.kernels_total /= n;
        out.end_to_end /= n;
        return out;
    }

    // Per-column minimum over the runs (each column independently).
    StageTimes summarize_min(const std::vector<StageTimes> &runs)
    {
        if (runs.empty())
            return {};
        StageTimes out = runs.front();
        for (const auto &t : runs)
        {
            if (t.pre < out.pre)
                out.pre = t.pre;
            if (t.kp < out.kp)
                out.kp = t.kp;
            if (t.desc < out.desc)
                out.desc = t.desc;
            if (t.match < out.match)
                out.match = t.match;
            if (t.ransac < out.ransac)
                out.ransac = t.ransac;
            if (t.warp < out.warp)
                out.warp = t.warp;
            if (t.kernels_total < out.kernels_total)
                out.kernels_total = t.kernels_total;
            if (t.h2d < out.h2d)
                out.h2d = t.h2d;
            if (t.d2h < out.d2h)
                out.d2h = t.d2h;
            if (t.end_to_end < out.end_to_end)
                out.end_to_end = t.end_to_end;
        }
        return out;
    }

    // Mean and min of every stage, on two lines.
    void print_summary(std::ostream &os, const std::vector<StageTimes> &runs)
    {
        const StageTimes mean = summarize_mean(runs);
        const StageTimes best = summarize_min(runs);
        os << std::fixed << std::setprecision(3)
           << "mean_ms preprocess=" << mean.pre << " keypoints=" << mean.kp
           << " describe=" << mean.desc << " match=" << mean.match
           << " ransac=" << mean.ransac << " warp=" << mean.warp
           << " end_to_end=" << mean.end_to_end << '\n'
           << "min_ms preprocess=" << best.pre << " keypoints=" << best.kp
           << " describe=" << best.desc << " match=" << best.match
           << " ransac=" << best.ransac << " warp=" << best.warp
           << " end_to_end=" << best.end_to_end << '\n';
    }

} // namespace pan
