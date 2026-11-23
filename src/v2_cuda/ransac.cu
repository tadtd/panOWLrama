/**
 * @file ransac.cu
 * @brief Stage 5 of V2: RANSAC with one warp per hypothesis and the match coordinates tiled in
 *        shared memory (ransac_warp), and the refit loop run on the host with V0's own refit
 *        (refit_fast).
 *
 * Authors: Đỗ Tiến Đạt
 * References:
 *   - M. A. Fischler and R. C. Bolles, "Random Sample Consensus: A Paradigm for Model Fitting with Applications to
 *     Image Analysis and Automated Cartography", Communications of the ACM 24(6), 1981.
 *   - R. Hartley and A. Zisserman, "Multiple View Geometry in Computer Vision", 2nd ed., Cambridge University Press, 2004.
 *   - NVIDIA, "CUDA C++ Programming Guide", warp shuffle functions (__shfl_sync, __shfl_down_sync).
 */

#include "gpu_context.h"
#include "hd_math.h"
#include "homography_math.h"
#include "params.h"
#include "ransac_samples.h"
#include "v2_cuda.h"

#include <vector>

namespace pan
{
    namespace
    {
        const char *const STAGE = "ransac";
        constexpr int WARP = 32;
        constexpr unsigned int FULL_MASK = 0xFFFFFFFFu;
        constexpr int RANSAC_WARPS = RANSAC_WARPS_PER_BLOCK; // hypotheses per block (8 warps = 256 threads)
        constexpr int PTS_TILE = 256;   // matches per shared-memory tile (4 x 256 doubles = 8 KB)
    }

    /**
     * @brief Writes the coordinates of every match as doubles, in four planes of m values
     *        (bx, by, ax, ay), so later reads coalesce. One thread per match.
     *
     * @param matches  the matches
     * @param m        number of matches
     * @param ka       keypoints of A
     * @param kb       keypoints of B
     * @param pts      output, 4 * m doubles
     */
    __global__ void gather_points_kernel(const Match *__restrict__ matches, int m, const Keypoint *__restrict__ ka,
                                         const Keypoint *__restrict__ kb, double *__restrict__ pts)
    {
        const int i = thread_1d();
        if (i >= m)
            return;
        const Match mm = matches[i];
        pts[i] = kb[mm.ib].x;
        pts[m + i] = kb[mm.ib].y;
        pts[2 * m + i] = ka[mm.ia].x;
        pts[3 * m + i] = ka[mm.ia].y;
    }

    /**
     * @brief Solves and scores one hypothesis per warp, and keeps the best in one atomic value.
     *
     * Lane 0 runs the degeneracy test and the 8x8 solve in double, exactly like V1's thread, and
     * broadcasts H with __shfl_sync. The block then walks the matches in tiles of PTS_TILE that
     * it loads once into shared memory (one plane per coordinate, so lanes read consecutive
     * doubles); each lane tests every 32nd match of the tile. The per-lane counts are summed with
     * a __shfl_down_sync tree, which is exact for integers, and lane 0 does V1's packed
     * atomicMax, so the winner is the same as V1's and V0's for any scheduling.
     *
     * @param pts        match coordinates from gather_points_kernel
     * @param m          number of matches
     * @param samples    4 match indices per hypothesis
     * @param n_samples  number of hypotheses
     * @param hyps       output, 9 doubles per solved hypothesis
     * @param best       the best packed value, set to 0 by the host
     * @param thresh2    squared reprojection threshold in px^2
     */
    __global__ void ransac_warp_kernel(const double *__restrict__ pts, int m, const int *__restrict__ samples, int n_samples,
                                       double *__restrict__ hyps, unsigned long long *best, double thresh2)
    {
        __shared__ double s_bx[PTS_TILE];
        __shared__ double s_by[PTS_TILE];
        __shared__ double s_ax[PTS_TILE];
        __shared__ double s_ay[PTS_TILE];
        const int lane = threadIdx.x % WARP;
        const int s = blockIdx.x * RANSAC_WARPS + threadIdx.x / WARP;
        const bool active = s < n_samples;

        double h[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        int ok = 0;
        if (active && lane == 0)
        {
            double src[4][2], dst[4][2];
            for (int j = 0; j < 4; ++j)
            {
                const int k = samples[s * 4 + j];
                src[j][0] = pts[k];
                src[j][1] = pts[m + k];
                dst[j][0] = pts[2 * m + k];
                dst[j][1] = pts[3 * m + k];
            }
            ok = !is_degenerate4_hd(src) && !is_degenerate4_hd(dst) && solve_dlt_4pt_hd(src, dst, h);
            if (ok)
                for (int i = 0; i < 9; ++i)
                    hyps[s * 9 + i] = h[i];
        }
        ok = __shfl_sync(FULL_MASK, ok, 0);
        for (int i = 0; i < 9; ++i)
            h[i] = __shfl_sync(FULL_MASK, h[i], 0);

        int count = 0;
        for (int base = 0; base < m; base += PTS_TILE)
        {
            const int n = m - base < PTS_TILE ? m - base : PTS_TILE;
            for (int k = threadIdx.x; k < n; k += blockDim.x)
            {
                s_bx[k] = pts[base + k];
                s_by[k] = pts[m + base + k];
                s_ax[k] = pts[2 * m + base + k];
                s_ay[k] = pts[3 * m + base + k];
            }
            __syncthreads();
            if (active && ok)
                for (int j = lane; j < n; j += WARP)
                    if (is_inlier_pt(h, s_bx[j], s_by[j], s_ax[j], s_ay[j], thresh2))
                        ++count;
            __syncthreads();
        }
        for (int offset = WARP / 2; offset > 0; offset /= 2)
            count += __shfl_down_sync(FULL_MASK, count, offset);
        if (active && ok && lane == 0 && count > 0)
            atomicMax(best, (static_cast<unsigned long long>(count) << 32) | (0xFFFFFFFFull - static_cast<unsigned int>(s)));
    }

    /**
     * @brief Writes the inlier mask of H on the host from the match coordinates, with V0's test.
     *
     * @param H        homography, B to A coordinates
     * @param pts      match coordinates in four planes of m values (bx, by, ax, ay)
     * @param m        number of matches
     * @param mask     output, 1 for an inlier and 0 otherwise, resized to m
     * @param thresh2  squared reprojection threshold in px^2
     * @return         number of inliers
     */
    static int mark_host(const Homog &H, const double *pts, int m, std::vector<uint8_t> &mask, double thresh2)
    {
        mask.assign(m, 0);
        int count = 0;
        for (int i = 0; i < m; ++i)
        {
            if (is_inlier_pt(H.h, pts[i], pts[m + i], pts[2 * m + i], pts[3 * m + i], thresh2))
            {
                mask[i] = 1;
                ++count;
            }
        }
        return count;
    }

    /**
     * @brief Refit loop on the host (refit_fast) from match coordinates already on the host:
     *        refits with V0's refit_dlt_normalized and re-scores on the CPU, so H is V0's exactly.
     *        Used by V2 and V3, which differ only in how they read the coordinates back.
     *
     * Same rules as V0 and v1_refit: at most params::REFIT_ROUNDS rounds while there are at least
     * 4 inliers; a failed fit or fewer inliers stops without keeping the result; equal keeps it
     * and stops; more keeps it and continues.
     *
     * @param pts        match coordinates in four planes of m values (bx, by, ax, ay)
     * @param m          number of matches
     * @param best_h     in: the winning hypothesis; out: the refined homography
     * @param n_inliers  in: inlier count of the winner (at least 1); out: inlier count of best_h
     * @param best_mask  output, the inlier mask of best_h (m bytes)
     */
    void refit_on_host(const double *pts, int m, Homog &best_h, int &n_inliers, std::vector<uint8_t> &best_mask)
    {
        const double thresh2 = params::RANSAC_THRESH_PX * params::RANSAC_THRESH_PX;
        std::vector<uint8_t> mask;
        mark_host(best_h, pts, m, best_mask, thresh2);
        std::vector<double> src, dst;
        for (int round = 0; round < params::REFIT_ROUNDS && n_inliers >= 4; ++round)
        {
            src.clear();
            dst.clear();
            for (int i = 0; i < m; ++i)
            {
                if (!best_mask[i])
                    continue;
                src.push_back(pts[i]);
                src.push_back(pts[m + i]);
                dst.push_back(pts[2 * m + i]);
                dst.push_back(pts[3 * m + i]);
            }
            Homog refined;
            if (!refit_dlt_normalized(src, dst, refined))
                break;
            const int count = mark_host(refined, pts, m, mask, thresh2);
            if (count < n_inliers)
                break;
            const bool grew = count > n_inliers;
            best_h = refined;
            n_inliers = count;
            best_mask.swap(mask);
            if (!grew)
                break;
        }
    }

    /**
     * @brief Refit loop of V2 (refit_fast): reads the match coordinates back once, runs
     *        refit_on_host and copies the final mask to ctx.best_mask.
     *
     * @param ctx        context holding ctx.pts from gather_points_kernel
     * @param best_h     in: the winning hypothesis; out: the refined homography
     * @param n_inliers  in: inlier count of the winner (at least 1); out: inlier count of best_h
     */
    static void refit_host(GpuContext &ctx, Homog &best_h, int &n_inliers)
    {
        const int m = ctx.n_matches;
        std::vector<double> pts;
        read_back(ctx.pts.data(), 4 * m, pts);
        std::vector<uint8_t> best_mask;
        refit_on_host(pts.data(), m, best_h, n_inliers, best_mask);
        CUDA_CHECK(cudaMemcpy(ctx.best_mask.data(), best_mask.data(), m, cudaMemcpyHostToDevice));
    }

    /**
     * @brief Runs stage 5 of V2. With both switches off this is v1_estimate_homography.
     *
     * ransac_warp replaces V1's one-thread-per-hypothesis kernel by ransac_warp_kernel;
     * refit_fast replaces V1's device refit loop by refit_host. Either one alone uses V1's code
     * for the other half. The samples are V0's, from generate_samples. The inlier mask is left in
     * ctx.best_mask.
     *
     * @param ctx        context holding the matches and keypoints
     * @param opt        V2 switches (ransac_warp, refit_fast)
     * @param n_inliers  number of inliers of the returned H (0 if none was found)
     * @return           H with h[8] = 1 (the identity if there are fewer than 4 matches or no
     *                   hypothesis has an inlier)
     */
    Homog v2_estimate_homography(GpuContext &ctx, const V2Options &opt, int &n_inliers)
    {
        if (!opt.ransac_warp && !opt.refit_fast)
            return v1_estimate_homography(ctx, n_inliers);
        Homog best_h;
        n_inliers = 0;
        const int m = ctx.n_matches;
        if (m < 4)
        {
            if (m > 0)
                CUDA_CHECK(cudaMemset(ctx.best_mask.data(), 0, m));
            return best_h;
        }

        const unsigned long long gather_reads = static_cast<unsigned long long>(m) * (sizeof(Match) + 2 * sizeof(Keypoint));
        run_kernel(STAGE, "gather_points_kernel", gather_reads, static_cast<unsigned long long>(m) * 4 * sizeof(double), [&]()
                   { gather_points_kernel<<<grid_1d(m), BLOCK_1D>>>(ctx.matches.data(), m, ctx.a.kps.data(), ctx.b.kps.data(), ctx.pts.data()); });

        if (opt.ransac_warp)
        {
            const SampleSet samples = generate_samples(m, params::RANSAC_ITERS, params::RANSAC_SEED);
            CUDA_CHECK(cudaMemcpy(ctx.samples.data(), samples.idx.data(), samples.idx.size() * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(ctx.best_packed.data(), 0, sizeof(unsigned long long)));
            const double thresh2 = params::RANSAC_THRESH_PX * params::RANSAC_THRESH_PX;
            const int n_samples = samples.n_samples;
            const int blocks = (n_samples + RANSAC_WARPS - 1) / RANSAC_WARPS;
            const unsigned long long reads = static_cast<unsigned long long>(n_samples) * 4 * (sizeof(int) + 4 * sizeof(double)) +
                                             static_cast<unsigned long long>(blocks) * m * 4 * sizeof(double);
            run_kernel(STAGE, "ransac_warp_kernel", reads, static_cast<unsigned long long>(n_samples) * 9 * sizeof(double), [&]()
                       { ransac_warp_kernel<<<blocks, RANSAC_WARPS * WARP>>>(ctx.pts.data(), m, ctx.samples.data(), n_samples, ctx.hypotheses.data(),
                                                                             ctx.best_packed.data(), thresh2); });
            n_inliers = read_best_hypothesis(ctx, best_h);
        }
        else
        {
            n_inliers = v1_ransac_hypotheses(ctx, best_h);
        }
        if (n_inliers == 0)
        {
            CUDA_CHECK(cudaMemset(ctx.best_mask.data(), 0, m));
            return best_h;
        }
        if (opt.refit_fast)
            refit_host(ctx, best_h, n_inliers);
        else
            v1_refit(ctx, best_h, n_inliers);
        return best_h;
    }

} // namespace pan
