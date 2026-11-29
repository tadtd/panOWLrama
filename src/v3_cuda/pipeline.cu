/**
 * @file pipeline.cu
 * @brief V3 pipeline: V2 best's kernels run with pinned host memory and asynchronous copies,
 *        stages 1-3 of A and B on two streams, fewer host synchronizations and CUB, each behind
 *        an --opts switch. The stage times come from events that are read after the run, so
 *        the timing itself does not serialize the streams.
 *
 * Authors: Đỗ Tiến Đạt
 * References:
 *   - NVIDIA, "CUDA C++ Programming Guide", sections on page-locked host memory, streams,
 *     events and the default stream.
 *   - NVIDIA, "CUDA C++ Best Practices Guide", section on asynchronous and overlapping transfers.
 */

#include "cli.h"
#include "gpu_context.h"
#include "image_io.h"
#include "params.h"
#include "v2_cuda.h"
#include "v3_context.h"

#include <cstdio>
#include <cstring>
#include <vector>

namespace pan
{
    namespace
    {
        // Name and flag of every switch, in the order of docs/PLAN_V3.md §3.
        struct OptionName
        {
            const char *name;
            bool V3Options::*flag;
        };

        const OptionName OPTION_NAMES[] = {
            {"pinned", &V3Options::pinned},
            {"streams", &V3Options::streams},
            {"dev_rmax", &V3Options::dev_rmax},
            {"few_syncs", &V3Options::few_syncs},
            {"cub", &V3Options::cub},
            {"kp_fused", &V3Options::kp_fused},
            {"ransac_split", &V3Options::ransac_split},
        };

        /**
         * @brief Returns the switches of the program: V3Options' defaults until
         *        v3_set_options() is called.
         *
         * @return the program's single V3Options
         */
        V3Options &options()
        {
            static V3Options opt;
            return opt;
        }

        // One host range registered with cudaHostRegister.
        struct PinnedRange
        {
            void *ptr;
            size_t bytes;
        };

        /**
         * @brief Returns the host ranges that V3 has registered. Never destroyed, like the
         *        GPU context.
         *
         * @return the list of registered ranges
         */
        std::vector<PinnedRange> &pinned_ranges()
        {
            static std::vector<PinnedRange> *ranges = new std::vector<PinnedRange>();
            return *ranges;
        }

        /**
         * @brief Unregisters the range that starts at p, if V3 registered one.
         *
         * @param p  start of the range
         */
        void unpin_host(const void *p)
        {
            std::vector<PinnedRange> &ranges = pinned_ranges();
            for (size_t i = 0; i < ranges.size(); ++i)
            {
                if (ranges[i].ptr == p)
                {
                    CUDA_CHECK(cudaHostUnregister(ranges[i].ptr));
                    ranges.erase(ranges.begin() + static_cast<long>(i));
                    return;
                }
            }
        }

        /**
         * @brief Page-locks a host range so the copy engine reads or writes it directly (D2).
         *
         * Registering is slow (milliseconds for a large image), so it is done once per buffer:
         * a range already registered with the same size is left alone, and one with the same
         * start but another size is registered again. Memory that the driver reports as
         * already registered (by someone else) is used as it is.
         *
         * @param p      start of the range
         * @param bytes  length of the range; 0 does nothing
         */
        void pin_host(const void *p, size_t bytes)
        {
            if (p == nullptr || bytes == 0)
                return;
            for (const PinnedRange &r : pinned_ranges())
                if (r.ptr == p && r.bytes == bytes)
                    return;
            unpin_host(p);
            void *ptr = const_cast<void *>(p);
            const cudaError_t err = cudaHostRegister(ptr, bytes, cudaHostRegisterDefault);
            if (err == cudaErrorHostMemoryAlreadyRegistered)
            {
                cudaGetLastError();
                return;
            }
            CUDA_CHECK(err);
            pinned_ranges().push_back({ptr, bytes});
        }

        // Timed parts of a run. Stages 1-3 and the upload have one interval per image. Stage 2
        // also has its two halves (front: Harris to the candidate count; back: sort and top-K),
        // because the host issues the other image's front between them.
        enum Slot
        {
            SLOT_H2D,
            SLOT_PRE,
            SLOT_KP,
            SLOT_KP_FRONT,
            SLOT_KP_BACK,
            SLOT_DESC,
            SLOT_MATCH,
            SLOT_RANSAC,
            SLOT_WARP,
            SLOT_D2H,
            N_SLOTS
        };

        // Events of one run (D6). Nothing waits on them until the run's last event, so the
        // timing does not serialize the two streams.
        struct StageClock
        {
            cudaEvent_t base;
            cudaEvent_t end;
            cudaEvent_t ev[N_SLOTS][2][2]; // slot, image, start / stop
            bool used[N_SLOTS][2];

            /** @brief Creates every event. Needs a working CUDA context. */
            StageClock()
            {
                CUDA_CHECK(cudaEventCreate(&base));
                CUDA_CHECK(cudaEventCreate(&end));
                for (int s = 0; s < N_SLOTS; ++s)
                    for (int i = 0; i < 2; ++i)
                        for (int k = 0; k < 2; ++k)
                            CUDA_CHECK(cudaEventCreate(&ev[s][i][k]));
                reset();
            }

            /** @brief Forgets the intervals of the previous run. */
            void reset()
            {
                for (int s = 0; s < N_SLOTS; ++s)
                    used[s][0] = used[s][1] = false;
            }

            /**
             * @brief Records the start of an interval in a stream.
             *
             * @param slot    timed part
             * @param image   0 for A (and the single-stream parts), 1 for B
             * @param stream  stream the part runs on
             */
            void start(Slot slot, int image, cudaStream_t stream)
            {
                CUDA_CHECK(cudaEventRecord(ev[slot][image][0], stream));
            }

            /**
             * @brief Records the end of an interval in a stream.
             *
             * @param slot    timed part
             * @param image   0 for A (and the single-stream parts), 1 for B
             * @param stream  stream the part runs on
             */
            void stop(Slot slot, int image, cudaStream_t stream)
            {
                CUDA_CHECK(cudaEventRecord(ev[slot][image][1], stream));
                used[slot][image] = true;
            }

            /**
             * @brief Milliseconds from the start of the run to an event. Call after `end` completed.
             *
             * @param e  a recorded event
             * @return   time since `base`
             */
            double at(cudaEvent_t e) const
            {
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, base, e));
                return ms;
            }

            /**
             * @brief Length of a timed part: from its earliest start to its latest stop over both
             *        images. With two streams the parts of A and B overlap, so the parts of a run
             *        can add up to more than the run.
             *
             * @param slot  timed part
             * @return      milliseconds, 0 if the part did not run
             */
            double span(Slot slot) const
            {
                double first = 0.0, last = 0.0;
                bool any = false;
                for (int i = 0; i < 2; ++i)
                {
                    if (!used[slot][i])
                        continue;
                    const double a = at(ev[slot][i][0]);
                    const double b = at(ev[slot][i][1]);
                    first = any && first < a ? first : a;
                    last = any && last > b ? last : b;
                    any = true;
                }
                return any ? last - first : 0.0;
            }

            /**
             * @brief Time a part took on its own streams: the length of A's interval plus the
             *        length of B's. Each image's start event fires only when its own stream reaches
             *        it, after that image's previous stage, so unlike span() this leaves out the
             *        time one image waits for the other (for example B's upload queued behind A's
             *        on the single copy engine). It is the quantity V2 measures for stages 1-3,
             *        where A and B run one after the other. It still includes the slowdown when
             *        A's and B's kernels share the SMs. The interval must hold no wait for the
             *        other image: for keypoints, sum the front and back halves instead of the
             *        whole stage, whose interval holds the other image's front. Use span() for
             *        the upload, whose start event fires before the copy engine is free.
             *
             * @param slot  timed part
             * @return      milliseconds, 0 if the part did not run
             */
            double own(Slot slot) const
            {
                double sum = 0.0;
                for (int i = 0; i < 2; ++i)
                    if (used[slot][i])
                        sum += at(ev[slot][i][1]) - at(ev[slot][i][0]);
                return sum;
            }
        };

        /**
         * @brief Returns the program's single V3 clock, created on first use and never destroyed.
         *
         * @return the clock
         */
        StageClock &stage_clock()
        {
            static StageClock *clock = new StageClock();
            return *clock;
        }
    }

    /**
     * @brief Creates the two streams, the join event, the pinned mailbox and the small device
     *        buffers of V3.
     *
     * Nothing in a V3 run goes to the default stream. The streams are still ordinary
     * (blocking) streams, so the work that does use the default stream outside the timed run
     * (the --kernel-times profiler's events, read_debug's copies) stays ordered with them.
     */
    V3State::V3State()
    {
        for (cudaStream_t &s : stream)
            CUDA_CHECK(cudaStreamCreate(&s));
        CUDA_CHECK(cudaEventCreateWithFlags(&join, cudaEventDisableTiming));
        void *p = nullptr;
        CUDA_CHECK(cudaHostAlloc(&p, sizeof(V3Mailbox), cudaHostAllocDefault));
        box = static_cast<V3Mailbox *>(p);
        std::memset(box, 0, sizeof(V3Mailbox));
        n_selected.reserve(1);
        hyp_ok.reserve(params::RANSAC_ITERS);
        best_h.reserve(9);
        for (V3ImageBuffers &b : img)
            b.rmax.reserve(1);
    }

    /**
     * @brief Returns the program's single V3 state, created on first use. It is never destroyed,
     *        so its streams and pinned memory are not released after the CUDA runtime shut down.
     *
     * @return the state
     */
    V3State &v3_state()
    {
        static V3State *state = new V3State();
        return *state;
    }

    /**
     * @brief Parses --opts and sets the switches used by run_v3. Same syntax as V2 (see
     *        parse_switch_list): "best" is V3Options' defaults, "none" runs V2 best on the V3
     *        code path, a name turns one switch on and -name turns it off.
     *
     * @param list   the --opts value
     * @param error  message for an empty list or an unknown name (unchanged on success)
     * @return       false, leaving the switches unchanged, if the list is invalid
     */
    bool v3_set_options(const std::string &list, std::string &error)
    {
        std::vector<std::string> names;
        std::vector<bool> best, on;
        const V3Options defaults{};
        for (const OptionName &o : OPTION_NAMES)
        {
            names.push_back(o.name);
            best.push_back(defaults.*o.flag);
        }
        if (!parse_switch_list(list, names, best, on, error))
            return false;
        V3Options opt;
        for (size_t i = 0; i < names.size(); ++i)
            opt.*OPTION_NAMES[i].flag = on[i];
        options() = opt;
        return true;
    }

    /**
     * @brief Returns the switches that run_v3 uses.
     *
     * @return the current switches
     */
    const V3Options &v3_options()
    {
        return options();
    }

    /**
     * @brief Lists the switches that are on, for the log and for ablation.csv.
     *
     * @return comma-separated names in the order of OPTION_NAMES, "none" if every switch is off
     */
    std::string v3_options_string()
    {
        std::string out;
        for (const OptionName &o : OPTION_NAMES)
        {
            if (options().*o.flag)
            {
                if (!out.empty())
                    out += ',';
                out += o.name;
            }
        }
        return out.empty() ? "none" : out;
    }

    /**
     * @brief Unregisters every host range that V3 page-locked. Call it before the images that
     *        run_v3 used are freed or resized, so a later allocation at the same address does
     *        not inherit a stale registration. Safe to call when V3 never ran.
     */
    void v3_release_host()
    {
        std::vector<PinnedRange> &ranges = pinned_ranges();
        for (const PinnedRange &r : ranges)
            CUDA_CHECK(cudaHostUnregister(r.ptr));
        ranges.clear();
    }

    /**
     * @brief Runs the complete V3 pipeline on one image pair and times each stage.
     *
     * Order of work (docs/PLAN_V3.md §3). Each image has a stream (both use stream 0 when
     * streams is off). The host issues work breadth-first: upload A and B, preprocess A and
     * B, Harris + R_max + NMS of A and B. Only then does it wait for A's candidate count, sort
     * and describe A, wait for B's count, sort and describe B; so while the host waits for one
     * image, the GPU still has the other's work queued. Stream 0 then waits for B and runs
     * matching, RANSAC (with V2's host refit), the warp (V2's, on stream 0 too) and the
     * download. Nothing runs on the default stream.
     *
     * Every switch changes only how the work is issued, copied or synchronized, or is a kernel
     * with V2's arithmetic order, so the results are byte-identical to V2 best.
     *
     * t_h2d and t_d2h cover the input images and the panorama only; t_h2d is the span from A's
     * upload start to B's upload end. With two streams, the times of stages 1-3 are each image's
     * own time on its stream, summed over A and B (StageClock::own), so they compare with V2's
     * stage times and leave out waiting for the other image; with one stream they are spans. Because A's and B's work runs at the same time,
     * the stages and copies can add up to more than t_end_to_end.
     *
     * @param A      left input image
     * @param B      right input image
     * @param out    panorama (valid only when true is returned); reused if it has the right size
     * @param t      per-stage times in milliseconds
     * @param debug  optional; receives keypoints, descriptors, matches, H and inlier count
     * @return       false if an image has fewer than 3 channels, no reliable homography was
     *               found or the warp failed
     */
    bool run_v3(const Image &A, const Image &B, Image &out, StageTimes &t, DebugData *debug)
    {
        if (A.c < 3 || B.c < 3)
        {
            std::fprintf(stderr, "V3 needs images with at least 3 channels\n");
            return false;
        }
        const V3Options &opt = options();
        GpuContext &ctx = gpu_context();
        V3State &st = v3_state();
        StageClock &clock = stage_clock();
        clock.reset();

        // Untimed preparation: page-lock the inputs (once) and size the device buffers.
        if (opt.pinned)
        {
            pin_host(A.data.data(), A.data.size());
            pin_host(B.data.data(), B.data.size());
        }
        else
        {
            v3_release_host();
        }
        GpuImage *img[2] = {&ctx.a, &ctx.b};
        const Image *in[2] = {&A, &B};
        cudaStream_t s[2] = {st.stream[0], opt.streams ? st.stream[1] : st.stream[0]};
        for (int i = 0; i < 2; ++i)
            img[i]->prepare(in[i]->w, in[i]->h, in[i]->c);

        CUDA_CHECK(cudaEventRecord(clock.base, s[0]));
        if (s[1] != s[0])
            CUDA_CHECK(cudaStreamWaitEvent(s[1], clock.base, 0));

        for (int i = 0; i < 2; ++i)
        {
            clock.start(SLOT_H2D, i, s[i]);
            CUDA_CHECK(cudaMemcpyAsync(img[i]->rgb.data(), in[i]->data.data(), in[i]->data.size(), cudaMemcpyHostToDevice, s[i]));
            clock.stop(SLOT_H2D, i, s[i]);
        }
        for (int i = 0; i < 2; ++i)
        {
            clock.start(SLOT_PRE, i, s[i]);
            v3_preprocess(*img[i], s[i]);
            clock.stop(SLOT_PRE, i, s[i]);
        }
        bool has_candidates[2];
        for (int i = 0; i < 2; ++i)
        {
            clock.start(SLOT_KP, i, s[i]);
            clock.start(SLOT_KP_FRONT, i, s[i]);
            has_candidates[i] = v3_detect_front(*img[i], st.img[i], opt, s[i], &st.box->count[i], &st.box->rmax[i]);
            clock.stop(SLOT_KP_FRONT, i, s[i]);
        }
        for (int i = 0; i < 2; ++i)
        {
            unsigned int count = 0;
            if (has_candidates[i])
            {
                CUDA_CHECK(cudaStreamSynchronize(s[i]));
                count = st.box->count[i];
            }
            clock.start(SLOT_KP_BACK, i, s[i]);
            v3_detect_back(*img[i], st.img[i], opt, s[i], count);
            clock.stop(SLOT_KP_BACK, i, s[i]);
            clock.stop(SLOT_KP, i, s[i]);
            clock.start(SLOT_DESC, i, s[i]);
            v3_describe(*img[i], ctx, s[i]);
            clock.stop(SLOT_DESC, i, s[i]);
        }
        if (s[1] != s[0])
        {
            CUDA_CHECK(cudaEventRecord(st.join, s[1]));
            CUDA_CHECK(cudaStreamWaitEvent(s[0], st.join, 0));
        }

        clock.start(SLOT_MATCH, 0, s[0]);
        v3_match(ctx, st, opt, s[0]);
        clock.stop(SLOT_MATCH, 0, s[0]);

        clock.start(SLOT_RANSAC, 0, s[0]);
        int inliers = 0;
        const Homog H = v3_estimate_homography(ctx, st, opt, s[0], inliers);
        clock.stop(SLOT_RANSAC, 0, s[0]);

        // V2 best's warp (warp_f32), launched in s[0] after the inlier mask upload.
        clock.start(SLOT_WARP, 0, s[0]);
        const V2Options v2_best{};
        const bool ok = inliers >= params::MIN_INLIERS && v2_warp_blend(ctx, H, v2_best, s[0]);
        clock.stop(SLOT_WARP, 0, s[0]);

        if (ok)
        {
            if (out.w != ctx.canvas_w || out.h != ctx.canvas_h || out.c != 3)
            {
                unpin_host(out.data.data());
                out = make_image(ctx.canvas_w, ctx.canvas_h, 3);
            }
            if (opt.pinned)
                pin_host(out.data.data(), out.data.size());
            clock.start(SLOT_D2H, 0, s[0]);
            CUDA_CHECK(cudaMemcpyAsync(out.data.data(), ctx.canvas.data(), out.data.size(), cudaMemcpyDeviceToHost, s[0]));
            clock.stop(SLOT_D2H, 0, s[0]);
        }
        CUDA_CHECK(cudaEventRecord(clock.end, s[0]));
        CUDA_CHECK(cudaEventSynchronize(clock.end));

        t.h2d = clock.span(SLOT_H2D);
        // With one stream, A's keypoint interval also holds B's first kernels (the work is issued
        // breadth-first), so summing the two images would count them twice: use the span there.
        const bool two_streams = s[1] != s[0];
        t.pre = two_streams ? clock.own(SLOT_PRE) : clock.span(SLOT_PRE);
        // Keypoints: A's stream sits idle between its front and back halves while the host waits
        // for B's front, so the whole-stage interval would count B's front twice; sum the halves.
        t.kp = two_streams ? clock.own(SLOT_KP_FRONT) + clock.own(SLOT_KP_BACK) : clock.span(SLOT_KP);
        t.desc = two_streams ? clock.own(SLOT_DESC) : clock.span(SLOT_DESC);
        t.match = clock.span(SLOT_MATCH);
        t.ransac = clock.span(SLOT_RANSAC);
        t.warp = clock.span(SLOT_WARP);
        t.d2h = clock.span(SLOT_D2H);
        t.kernels_total = t.pre + t.kp + t.desc + t.match + t.ransac + t.warp;
        t.end_to_end = clock.at(clock.end);

        if (debug)
            read_debug(ctx, H, inliers, *debug);
        return ok;
    }

} // namespace pan
