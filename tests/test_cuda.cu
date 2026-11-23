/**
 * @file test_cuda.cu
 * @brief Tests of V1, V2 and V3: runs each V1 stage on a small synthetic pair and compares it
 *        with the V0 function, runs V2 with each --opts switch against V1, and V3 with each
 *        switch on and off against V2 best. Needs a GPU, so it runs on Colab (`make cuda && ./tests/test_cuda`).
 *
 * Authors: Đỗ Tiến Đạt
 * References:
 */

#include "gpu_context.h"
#include "homography_math.h"
#include "image_io.h"
#include "params.h"
#include "ransac_samples.h"
#include "v0_sequential.h"
#include "v1_cuda.h"
#include "v2_cuda.h"
#include "v3_cuda.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>

using namespace pan;

namespace
{
    int failures = 0;

    /**
     * @brief Records and prints the result of one check.
     *
     * @param ok    result of the check
     * @param what  name of the check
     */
    void check(bool ok, const std::string &what)
    {
        std::cout << (ok ? "ok    " : "FAIL  ") << what << '\n';
        if (!ok)
            ++failures;
    }

    /**
     * @brief Builds a textured RGB image from random rectangles, with corners at many scales.
     *
     * @param w     image width in pixels
     * @param h     image height in pixels
     * @param seed  seed of the project's PRNG
     * @return      the image
     */
    Image make_scene(int w, int h, uint64_t seed)
    {
        Image img = make_image(w, h, 3);
        Rng rng(seed);
        for (int r = 0; r < (w * h) / 150; ++r)
        {
            const int x0 = rng.uniform_int(0, w - 1), y0 = rng.uniform_int(0, h - 1);
            const int rw = rng.uniform_int(2, 24), rh = rng.uniform_int(2, 24);
            const int cr = rng.uniform_int(0, 255), cg = rng.uniform_int(0, 255), cb = rng.uniform_int(0, 255);
            for (int y = y0; y < std::min(h, y0 + rh); ++y)
                for (int x = x0; x < std::min(w, x0 + rw); ++x)
                {
                    const size_t p = static_cast<size_t>(idx(x, y, w)) * 3;
                    img.data[p] = static_cast<uint8_t>(cr);
                    img.data[p + 1] = static_cast<uint8_t>(cg);
                    img.data[p + 2] = static_cast<uint8_t>(cb);
                }
        }
        return img;
    }

    /**
     * @brief Warps A with bilinear sampling, to make the second image of the pair.
     *
     * @param A  source image
     * @param H  homography mapping output coordinates to A coordinates
     * @return   image of the same size as A, black outside A
     */
    Image warp_scene(const Image &A, const Homog &H)
    {
        Image B = make_image(A.w, A.h, 3);
        for (int y = 0; y < A.h; ++y)
            for (int x = 0; x < A.w; ++x)
            {
                double ax, ay;
                if (!apply_h(H, x, y, ax, ay) || ax < 0.0 || ay < 0.0 || ax >= A.w - 1.0 || ay >= A.h - 1.0)
                    continue;
                const int x0 = static_cast<int>(ax), y0 = static_cast<int>(ay);
                const double tx = ax - x0, ty = ay - y0;
                for (int c = 0; c < 3; ++c)
                {
                    const auto P = [&](int xx, int yy)
                    { return static_cast<double>(A.data[static_cast<size_t>(idx(xx, yy, A.w)) * 3 + c]); };
                    const double v = (1 - tx) * (1 - ty) * P(x0, y0) + tx * (1 - ty) * P(x0 + 1, y0) + (1 - tx) * ty * P(x0, y0 + 1) + tx * ty * P(x0 + 1, y0 + 1);
                    B.data[static_cast<size_t>(idx(x, y, A.w)) * 3 + c] = static_cast<uint8_t>(std::lround(v));
                }
            }
        return B;
    }

    /**
     * @brief Copies device memory into a new host vector.
     *
     * @param src  device memory
     * @param n    number of elements
     * @return     the elements
     */
    template <typename T>
    std::vector<T> read(const T *src, int n)
    {
        std::vector<T> out(n);
        if (n > 0)
            CUDA_CHECK(cudaMemcpy(out.data(), src, static_cast<size_t>(n) * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }

    /**
     * @brief Compares two keypoint lists field by field, with the score compared bit for bit.
     *
     * @param a  first list
     * @param b  second list
     * @return   true if they are identical
     */
    bool same_keypoints(const std::vector<Keypoint> &a, const std::vector<Keypoint> &b)
    {
        if (a.size() != b.size())
            return false;
        for (size_t i = 0; i < a.size(); ++i)
            if (a[i].x != b[i].x || a[i].y != b[i].y || a[i].angle_bin != b[i].angle_bin ||
                std::memcmp(&a[i].score, &b[i].score, sizeof(float)) != 0)
                return false;
        return true;
    }

    /**
     * @brief Compares two match lists.
     *
     * @param a  first list
     * @param b  second list
     * @return   true if they are identical
     */
    bool same_matches(const std::vector<Match> &a, const std::vector<Match> &b)
    {
        if (a.size() != b.size())
            return false;
        for (size_t i = 0; i < a.size(); ++i)
            if (a[i].ia != b[i].ia || a[i].ib != b[i].ib || a[i].dist != b[i].dist)
                return false;
        return true;
    }

    /**
     * @brief Runs stages 1-3 on one image and compares each with V0.
     *
     * @param gpu     device buffers of the image
     * @param ctx     the context
     * @param img     the image
     * @param name    name for the printed results
     * @param kps_v0  output, the V0 keypoints with their angle bins
     */
    void test_stages_1_to_3(GpuImage &gpu, const GpuContext &ctx, const Image &img, const std::string &name, std::vector<Keypoint> &kps_v0)
    {
        ImageF tmp;
        const ImageF blur_v0 = to_gray_blur(img, tmp);
        gpu.upload(img);
        v1_preprocess(gpu);
        const std::vector<float> blur = read(gpu.blur.data(), img.w * img.h);
        check(std::memcmp(blur.data(), blur_v0.data.data(), blur.size() * sizeof(float)) == 0, name + ": blur is bit-identical");

        kps_v0 = detect(blur_v0);
        v1_detect(gpu);
        check(same_keypoints(read(gpu.kps.data(), gpu.n_kps), kps_v0), name + ": keypoints are bit-identical");

        std::vector<Desc> desc_v0;
        describe(blur_v0, kps_v0, desc_v0);
        v1_describe(gpu, ctx);
        const std::vector<Desc> desc = read(gpu.desc.data(), gpu.n_kps);
        int differ = 0;
        for (size_t i = 0; i < desc.size() && i < desc_v0.size(); ++i)
            if (std::memcmp(&desc[i], &desc_v0[i], sizeof(Desc)) != 0)
                ++differ;
        // atan2f can move an angle over a bin edge, so V0 and V1 may rarely differ (PLAN_V1.md).
        check(desc.size() == desc_v0.size() && differ * 1000 <= static_cast<int>(desc.size()), name + ": descriptors differ in at most 0.1% (" + std::to_string(differ) + ")");
    }

    /** @brief Runs every stage on one synthetic pair and compares it with the V0 function. */
    void test_stages()
    {
        const Image A = make_scene(320, 240, 11);
        Homog truth;
        const double h[9] = {0.98, -0.02, 60.0, 0.015, 0.99, 8.0, 3.0e-5, -1.0e-5, 1.0};
        std::copy(h, h + 9, truth.h);
        const Image B = warp_scene(A, truth);

        GpuContext &ctx = gpu_context();
        std::vector<Keypoint> kps_a_v0, kps_b_v0;
        test_stages_1_to_3(ctx.a, ctx, A, "A", kps_a_v0);
        test_stages_1_to_3(ctx.b, ctx, B, "B", kps_b_v0);

        // The later stages get V1's own input, so a rare descriptor difference does not fail them.
        const std::vector<Keypoint> kps_a = read(ctx.a.kps.data(), ctx.a.n_kps);
        const std::vector<Keypoint> kps_b = read(ctx.b.kps.data(), ctx.b.n_kps);
        const std::vector<Desc> desc_a = read(ctx.a.desc.data(), ctx.a.n_kps);
        const std::vector<Desc> desc_b = read(ctx.b.desc.data(), ctx.b.n_kps);

        v1_match(ctx);
        const std::vector<Match> matches = read(ctx.matches.data(), ctx.n_matches);
        check(same_matches(matches, match_descriptors(desc_a, desc_b)), "matches are identical (" + std::to_string(matches.size()) + ")");

        int inliers = 0, inliers_v0 = 0;
        std::vector<uint8_t> mask_v0;
        const Homog H = v1_estimate_homography(ctx, inliers);
        const Homog H_v0 = estimate_homography(kps_a, kps_b, matches, inliers_v0, &mask_v0);
        check(inliers == inliers_v0 && inliers >= params::MIN_INLIERS, "inlier count is the same (" + std::to_string(inliers) + ")");
        check(read(ctx.best_mask.data(), ctx.n_matches) == mask_v0, "inlier mask is identical");
        check(corner_error(H, H_v0, B.w, B.h) <= 0.1, "H is within 0.1 px of V0");
        check(corner_error(H, truth, B.w, B.h) <= 1.0, "H is within 1 px of the true homography");

        Image out_v0;
        check(warp_blend(A, B, H, out_v0), "V0 warp works");
        check(v1_warp_blend(ctx, H), "V1 warp works");
        check(ctx.canvas_w == out_v0.w && ctx.canvas_h == out_v0.h, "canvas size is the same");
        Image out = make_image(ctx.canvas_w, ctx.canvas_h, 3);
        CUDA_CHECK(cudaMemcpy(out.data.data(), ctx.canvas.data(), out.data.size(), cudaMemcpyDeviceToHost));
        check(max_abs_diff(out, out_v0) <= 1, "panorama pixels are within 1 of V0");
    }

    /** @brief Runs the whole pipeline twice and checks that the runs are identical. */
    void test_determinism()
    {
        const Image A = make_scene(320, 240, 21);
        Homog shift;
        shift.h[2] = 40.0;
        shift.h[5] = 3.0;
        const Image B = warp_scene(A, shift);
        Image out1, out2;
        StageTimes t1, t2;
        DebugData d1, d2;
        const bool ok1 = run_v1(A, B, out1, t1, &d1);
        const bool ok2 = run_v1(A, B, out2, t2, &d2);
        check(ok1 && ok2, "run_v1 stitches a shifted pair");
        check(same_keypoints(d1.kps_a, d2.kps_a) && same_matches(d1.matches, d2.matches) && d1.inlier_mask == d2.inlier_mask, "two runs have the same results");
        check(std::memcmp(d1.H.h, d2.H.h, sizeof(d1.H.h)) == 0 && out1.data == out2.data, "two runs have byte-identical H and panorama");
        check(t1.kernels_total > 0.0 && t1.end_to_end >= t1.kernels_total, "the end-to-end time covers the stages");
    }

    /**
     * @brief Checks a pair that cannot be stitched: both versions must report it the same way.
     *
     * @param A     left image
     * @param B     right image
     * @param name  name for the printed results
     */
    void test_failure(const Image &A, const Image &B, const std::string &name)
    {
        Image out_v0, out;
        StageTimes t_v0, t;
        DebugData d_v0, d;
        const bool ok_v0 = run_v0(A, B, out_v0, t_v0, &d_v0);
        const bool ok = run_v1(A, B, out, t, &d);
        check(!ok_v0 && !ok, name + ": both versions report failure");
        check(d.kps_a.size() == d_v0.kps_a.size() && d.matches.size() == d_v0.matches.size() && d.inliers == d_v0.inliers, name + ": same counts as V0");
    }

    /** @brief Checks the pairs that stop early: too small, flat, and unrelated images. */
    void test_failures()
    {
        test_failure(make_scene(20, 20, 31), make_scene(20, 20, 32), "smaller than the margin");
        test_failure(make_image(100, 100, 3), make_image(100, 100, 3), "flat images");
        test_failure(make_scene(200, 160, 33), make_image(200, 160, 3), "one flat image");
        test_failure(make_scene(200, 160, 34), make_scene(240, 120, 35), "unrelated images of different sizes");
    }

    /** @brief Checks that the profile has a row per kernel of the run, then turns it off. */
    void test_profile()
    {
        const Image A = make_scene(200, 160, 41);
        Image out;
        StageTimes t;
        gpu_profile_begin();
        run_v1(A, A, out, t, nullptr);
        const std::vector<KernelRow> rows = kernel_profiler().rows;
        kernel_profiler().enabled = false;
        kernel_profiler().rows.clear();
        const auto has = [&](const char *name)
        {
            return std::any_of(rows.begin(), rows.end(), [&](const KernelRow &r)
                               { return r.kernel == name && r.calls > 0; });
        };
        check(has("gray_kernel") && has("nms_kernel") && has("describe_kernel") && has("match_ab_kernel") && has("ransac_kernel"), "the profile lists the kernels");
    }

} // namespace

namespace
{
    // ---- V2 ----

    /**
     * @brief PSNR of two images of the same size.
     *
     * @param a  first image
     * @param b  second image
     * @return   PSNR in dB, infinity if identical, 0 if the sizes differ
     */
    double psnr(const Image &a, const Image &b)
    {
        if (a.w != b.w || a.h != b.h || a.c != b.c)
            return 0.0;
        double se = 0.0;
        for (size_t i = 0; i < a.data.size(); ++i)
        {
            const double d = static_cast<double>(a.data[i]) - b.data[i];
            se += d * d;
        }
        if (se == 0.0)
            return std::numeric_limits<double>::infinity();
        return 10.0 * std::log10(255.0 * 255.0 / (se / a.data.size()));
    }

    /**
     * @brief Sets the V2 switches and records a check that the list was accepted.
     *
     * @param list  --opts value
     */
    void use_opts(const std::string &list)
    {
        std::string error;
        check(v2_set_options(list, error), "--opts " + list + " is accepted");
    }

    /** @brief Checks the --opts parser: all, none, a name, -name and an unknown name. */
    void test_v2_options()
    {
        std::string error;
        check(v2_set_options("none", error) && v2_options_string() == "none", "--opts none turns every switch off");
        check(v2_set_options("warp_f32,match_tiled", error) && v2_options_string() == "warp_f32,match_tiled", "--opts with names turns only those on");
        check(v2_set_options("-warp_f32", error) && !v2_options().warp_f32 && v2_options().warp_mem && v2_options().gray_blur_tiled, "--opts -name turns one switch off");
        check(!v2_set_options("warp_f32,bogus", error) && !error.empty() && !v2_options().warp_f32, "an unknown name is refused and leaves the switches unchanged");
        check(!v2_set_options(",", error), "an empty list is refused");
        check(v2_set_options("all", error) && v2_options().warp_f32 && v2_options().describe_warp, "--opts all turns every switch on");
        check(v2_set_options("best", error) && v2_options_string() == "warp_f32,ransac_warp,refit_fast,match_tiled,describe_warp",
              "--opts best turns on the kept switches only");
    }

    /**
     * @brief Runs V1 and V2 (with the given switches) on the same pair and compares them.
     *
     * Every switch except describe_warp, warp_f32 and refit_fast must give byte-identical
     * results. With describe_warp, descriptors may differ in at most 1% and later stages are not
     * compared exactly; with warp_f32 the panorama must have the same size and PSNR >= 48 dB.
     * With refit_fast, H must be bit-identical to V0's (it runs V0's host refit) and within
     * 0.1 px of V1's, whose device refit may differ in the last bit through CUDA's math
     * library; the panorama must then be within 1 level of V1's.
     *
     * @param list  --opts value
     * @param A     left image
     * @param B     right image
     */
    void test_v2_against_v1(const std::string &list, const Image &A, const Image &B)
    {
        Image out_v1, out_v2;
        StageTimes t1, t2;
        DebugData d1, d2;
        const bool ok1 = run_v1(A, B, out_v1, t1, &d1);
        use_opts(list);
        const bool ok2 = run_v2(A, B, out_v2, t2, &d2);
        const V2Options &o = v2_options();
        const std::string name = "v2 " + list + ": ";
        check(ok1 && ok2, name + "stitches");
        check(same_keypoints(d1.kps_a, d2.kps_a) && same_keypoints(d1.kps_b, d2.kps_b), name + "keypoints identical to V1");
        int differ = 0;
        for (size_t i = 0; i < d1.desc_a.size() && i < d2.desc_a.size(); ++i)
            if (std::memcmp(&d1.desc_a[i], &d2.desc_a[i], sizeof(Desc)) != 0)
                ++differ;
        if (o.describe_warp)
        {
            check(d1.desc_a.size() == d2.desc_a.size() && differ * 100 <= static_cast<int>(d1.desc_a.size()),
                  name + "descriptors differ in at most 1% (" + std::to_string(differ) + ")");
            return;
        }
        check(differ == 0 && d1.desc_a.size() == d2.desc_a.size(), name + "descriptors identical to V1");
        check(same_matches(d1.matches, d2.matches), name + "matches identical to V1");
        check(d1.inliers == d2.inliers && d1.inlier_mask == d2.inlier_mask, name + "inliers identical to V1");
        if (o.refit_fast)
        {
            // refit_fast runs V0's refit on the host. V1's device refit calls CUDA's hypot,
            // atan2, cos and sin, which may differ from glibc in the last bit, so H is compared
            // bit for bit with V0 instead, and with V1 within the V1-against-V0 limit.
            Image out_v0;
            StageTimes t0;
            DebugData d0;
            const bool ok0 = run_v0(A, B, out_v0, t0, &d0);
            check(ok0 && std::memcmp(d0.H.h, d2.H.h, sizeof(d0.H.h)) == 0, name + "H identical to V0");
            check(corner_error(d1.H, d2.H, B.w, B.h) <= 0.1, name + "H within 0.1 px of V1");
        }
        else
        {
            check(std::memcmp(d1.H.h, d2.H.h, sizeof(d1.H.h)) == 0, name + "H identical to V1");
        }
        const bool same_size = out_v1.w == out_v2.w && out_v1.h == out_v2.h;
        if (o.warp_f32)
            check(psnr(out_v1, out_v2) >= 48.0, name + "panorama PSNR >= 48 dB (" + std::to_string(psnr(out_v1, out_v2)) + ")");
        else if (o.refit_fast)
            check(same_size && max_abs_diff(out_v1, out_v2) <= 1, name + "panorama pixels within 1 of V1");
        else
            check(same_size && out_v1.data == out_v2.data, name + "panorama byte-identical to V1");
    }

    /** @brief Runs V2 with no switch, each switch alone, and the exact switches together, against V1. */
    void test_v2_stages()
    {
        const Image A = make_scene(320, 240, 51);
        Homog truth;
        const double h[9] = {0.98, -0.02, 60.0, 0.015, 0.99, 8.0, 3.0e-5, -1.0e-5, 1.0};
        std::copy(h, h + 9, truth.h);
        const Image B = warp_scene(A, truth);
        const char *each[] = {"none", "warp_f32", "warp_mem", "ransac_warp", "refit_fast", "harris_tiled", "nms_tiled",
                              "rmax_shfl", "match_tiled", "describe_warp", "gray_blur_tiled", "-warp_f32,-describe_warp", "all"};
        for (const char *list : each)
            test_v2_against_v1(list, A, B);
    }

    /** @brief Checks that two V2 runs with every switch on give byte-identical results. */
    void test_v2_determinism()
    {
        use_opts("all");
        const Image A = make_scene(320, 240, 61);
        Homog shift;
        shift.h[2] = 40.0;
        shift.h[5] = 3.0;
        const Image B = warp_scene(A, shift);
        Image out1, out2;
        StageTimes t1, t2;
        DebugData d1, d2;
        const bool ok = run_v2(A, B, out1, t1, &d1) && run_v2(A, B, out2, t2, &d2);
        check(ok, "run_v2 stitches a shifted pair");
        check(same_keypoints(d1.kps_a, d2.kps_a) && d1.desc_a.size() == d2.desc_a.size() &&
                  std::memcmp(d1.desc_a.data(), d2.desc_a.data(), d1.desc_a.size() * sizeof(Desc)) == 0 &&
                  same_matches(d1.matches, d2.matches) && d1.inlier_mask == d2.inlier_mask,
              "two V2 runs have the same results");
        check(std::memcmp(d1.H.h, d2.H.h, sizeof(d1.H.h)) == 0 && out1.data == out2.data, "two V2 runs have byte-identical H and panorama");
    }

    /**
     * @brief Checks one pair that cannot be stitched: V0 and V2 must report it the same way.
     *
     * @param A     left image
     * @param B     right image
     * @param name  name for the printed results
     */
    void test_v2_failure(const Image &A, const Image &B, const std::string &name)
    {
        Image out_v0, out;
        StageTimes t_v0, t;
        DebugData d_v0, d;
        const bool ok_v0 = run_v0(A, B, out_v0, t_v0, &d_v0);
        const bool ok = run_v2(A, B, out, t, &d);
        check(!ok_v0 && !ok, "v2 " + name + ": both versions report failure");
        check(d.kps_a.size() == d_v0.kps_a.size() && d.matches.size() == d_v0.matches.size() && d.inliers == d_v0.inliers, "v2 " + name + ": same counts as V0");
    }

    /** @brief Checks the pairs that stop early with every V2 switch on. */
    void test_v2_failures()
    {
        use_opts("all");
        test_v2_failure(make_scene(20, 20, 31), make_scene(20, 20, 32), "smaller than the margin");
        test_v2_failure(make_image(100, 100, 3), make_image(100, 100, 3), "flat images");
        test_v2_failure(make_scene(200, 160, 34), make_scene(240, 120, 35), "unrelated images of different sizes");
    }

    // ---- V3 ----

    /**
     * @brief Sets the V3 switches and records a check that the list was accepted.
     *
     * @param list  --opts value
     */
    void use_v3_opts(const std::string &list)
    {
        std::string error;
        check(v3_set_options(list, error), "v3 --opts " + list + " is accepted");
    }

    /** @brief Checks the V3 --opts parser and its default ("best" = the switches kept by the ablation). */
    void test_v3_options()
    {
        std::string error;
        const std::string every = "pinned,streams,dev_rmax,few_syncs,cub,kp_fused,ransac_split";
        const std::string best = "pinned,streams,ransac_split";
        check(v3_options_string() == best, "v3 starts with the best switches");
        check(v3_set_options("none", error) && v3_options_string() == "none", "v3 --opts none turns every switch off");
        check(v3_set_options("pinned,cub", error) && v3_options_string() == "pinned,cub", "v3 --opts with names turns only those on");
        check(v3_set_options("-streams", error) && !v3_options().streams && v3_options().pinned && v3_options().ransac_split,
              "v3 --opts -name turns one switch off");
        check(!v3_set_options("cub,warp_f32", error) && !error.empty() && !v3_options().streams, "v3 refuses a V2 name and keeps its switches");
        check(v3_set_options("all", error) && v3_options_string() == every, "v3 --opts all is every switch");
        check(v3_set_options("best", error) && v3_options_string() == best, "v3 --opts best is the kept switches");
    }

    /**
     * @brief Runs V2 best and V3 (with the given switches) on the same pair and checks that
     *        every output is byte-identical: keypoints, descriptors, matches, inlier mask, H and
     *        panorama. V3 only changes how work is issued, copied and synchronized, and its two
     *        new kernels keep V2's arithmetic order (docs/PLAN_V3.md D1).
     *
     * @param list  V3 --opts value
     * @param A     left image
     * @param B     right image
     */
    void test_v3_against_v2(const std::string &list, const Image &A, const Image &B)
    {
        Image out_v2, out_v3;
        StageTimes t2, t3;
        DebugData d2, d3;
        use_opts("best");
        const bool ok2 = run_v2(A, B, out_v2, t2, &d2);
        use_v3_opts(list);
        const bool ok3 = run_v3(A, B, out_v3, t3, &d3);
        v3_release_host();
        const std::string name = "v3 " + list + ": ";
        check(ok2 && ok3, name + "stitches");
        check(same_keypoints(d2.kps_a, d3.kps_a) && same_keypoints(d2.kps_b, d3.kps_b), name + "keypoints identical to V2");
        check(d2.desc_a.size() == d3.desc_a.size() && d2.desc_b.size() == d3.desc_b.size() &&
                  std::memcmp(d2.desc_a.data(), d3.desc_a.data(), d2.desc_a.size() * sizeof(Desc)) == 0 &&
                  std::memcmp(d2.desc_b.data(), d3.desc_b.data(), d2.desc_b.size() * sizeof(Desc)) == 0,
              name + "descriptors identical to V2");
        check(same_matches(d2.matches, d3.matches), name + "matches identical to V2");
        check(d2.inliers == d3.inliers && d2.inlier_mask == d3.inlier_mask, name + "inliers identical to V2");
        check(std::memcmp(d2.H.h, d3.H.h, sizeof(d2.H.h)) == 0, name + "H identical to V2");
        check(out_v2.w == out_v3.w && out_v2.h == out_v3.h && out_v2.data == out_v3.data, name + "panorama byte-identical to V2");
        check(t3.end_to_end > 0.0 && t3.end_to_end >= t3.d2h && t3.end_to_end >= t3.warp, name + "stage times are recorded");
    }

    /** @brief Runs V3 with no switch, each switch alone, each switch left out, all and best, against V2 best. */
    void test_v3_stages()
    {
        const Image A = make_scene(320, 240, 51);
        Homog truth;
        const double h[9] = {0.98, -0.02, 60.0, 0.015, 0.99, 8.0, 3.0e-5, -1.0e-5, 1.0};
        std::copy(h, h + 9, truth.h);
        const Image B = warp_scene(A, truth);
        const char *names[] = {"pinned", "streams", "dev_rmax", "few_syncs", "cub", "kp_fused", "ransac_split"};
        test_v3_against_v2("none", A, B);
        for (const char *n : names)
            test_v3_against_v2(n, A, B);
        for (const char *n : names)
            test_v3_against_v2(std::string("all,-") + n, A, B);
        test_v3_against_v2("all", A, B);
        test_v3_against_v2("best", A, B);
    }

    /** @brief Checks that three V3 runs with every switch on, reusing the output image, give byte-identical results. */
    void test_v3_determinism()
    {
        use_v3_opts("all");
        const Image A = make_scene(320, 240, 61);
        Homog shift;
        shift.h[2] = 40.0;
        shift.h[5] = 3.0;
        const Image B = warp_scene(A, shift);
        Image out1, out2;
        StageTimes t1, t2;
        DebugData d1, d2;
        bool ok = run_v3(A, B, out1, t1, &d1);
        for (int r = 0; r < 2; ++r)
            ok = run_v3(A, B, out2, t2, &d2) && ok;
        v3_release_host();
        check(ok, "run_v3 stitches a shifted pair");
        check(same_keypoints(d1.kps_a, d2.kps_a) && d1.desc_a.size() == d2.desc_a.size() &&
                  std::memcmp(d1.desc_a.data(), d2.desc_a.data(), d1.desc_a.size() * sizeof(Desc)) == 0 &&
                  same_matches(d1.matches, d2.matches) && d1.inlier_mask == d2.inlier_mask,
              "repeated V3 runs have the same results");
        check(std::memcmp(d1.H.h, d2.H.h, sizeof(d1.H.h)) == 0 && out1.data == out2.data, "repeated V3 runs have byte-identical H and panorama");
    }

    /**
     * @brief Checks one pair that cannot be stitched: V0 and V3 must report it the same way.
     *
     * @param A     left image
     * @param B     right image
     * @param name  name for the printed results
     */
    void test_v3_failure(const Image &A, const Image &B, const std::string &name)
    {
        Image out_v0, out;
        StageTimes t_v0, t;
        DebugData d_v0, d;
        const bool ok_v0 = run_v0(A, B, out_v0, t_v0, &d_v0);
        const bool ok = run_v3(A, B, out, t, &d);
        v3_release_host();
        check(!ok_v0 && !ok, "v3 " + name + ": both versions report failure");
        check(d.kps_a.size() == d_v0.kps_a.size() && d.matches.size() == d_v0.matches.size() && d.inliers == d_v0.inliers, "v3 " + name + ": same counts as V0");
    }

    /** @brief Checks the pairs that stop early, with every V3 switch on and with best (dev_rmax off). */
    void test_v3_failures()
    {
        for (const char *list : {"all", "best"})
        {
            use_v3_opts(list);
            const std::string tag = std::string(list) + " ";
            test_v3_failure(make_scene(20, 20, 31), make_scene(20, 20, 32), tag + "smaller than the margin");
            test_v3_failure(make_image(100, 100, 3), make_image(100, 100, 3), tag + "flat images");
            test_v3_failure(make_scene(200, 160, 34), make_scene(240, 120, 35), tag + "unrelated images of different sizes");
        }
    }

} // namespace

/**
 * @brief Runs all V1, V2 and V3 tests.
 *
 * @return 0 if every check passed, 1 otherwise
 */
int main()
{
    std::cout << "device " << gpu_device_name() << '\n';
    test_stages();
    test_determinism();
    test_failures();
    test_profile();
    test_v2_options();
    test_v2_stages();
    test_v2_determinism();
    test_v2_failures();
    test_v3_options();
    test_v3_stages();
    test_v3_determinism();
    test_v3_failures();
    if (failures > 0)
    {
        std::cout << failures << " checks failed\n";
        return 1;
    }
    std::cout << "test_cuda passed\n";
    return 0;
}
