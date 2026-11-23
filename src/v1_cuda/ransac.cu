/**
 * @file ransac.cu
 * @brief Stage 5 of V1: homography estimation with RANSAC, one thread per hypothesis, and a
 *        normalized DLT refit driven by the host.
 *
 * Authors: Đỗ Tiến Đạt
 * References:
 *   - M. A. Fischler and R. C. Bolles, "Random Sample Consensus: A Paradigm for Model Fitting with Applications to
 *     Image Analysis and Automated Cartography", Communications of the ACM 24(6), 1981.
 *   - R. Hartley and A. Zisserman, "Multiple View Geometry in Computer Vision", 2nd ed., Cambridge University Press, 2004.
 */

#include "gpu_context.h"
#include "hd_math.h"
#include "params.h"
#include "ransac_samples.h"

#include <thrust/functional.h>
#include <thrust/reduce.h>
#include <thrust/system/cuda/execution_policy.h>

namespace pan
{
    namespace
    {
        const char *const STAGE = "ransac";
    }

    /**
     * @brief Tells whether one match is an inlier of H, with V0's test.
     *
     * @param h        row-major homography, B to A coordinates
     * @param m        the match
     * @param ka       keypoints of A
     * @param kb       keypoints of B
     * @param thresh2  squared reprojection threshold in px^2
     * @return         true if the squared error is below thresh2; false if the point goes to infinity
     */
    __device__ inline bool is_inlier(const double *h, const Match &m, const Keypoint *ka, const Keypoint *kb, double thresh2)
    {
        double x, y;
        if (!apply_h_hd(h, kb[m.ib].x, kb[m.ib].y, x, y))
            return false;
        const double dx = x - ka[m.ia].x;
        const double dy = y - ka[m.ia].y;
        return dx * dx + dy * dy < thresh2;
    }

    /**
     * @brief Solves and scores one hypothesis per thread, and keeps the best in one atomic value.
     *
     * The value is (count << 32) | (0xFFFFFFFF - s), so its maximum has the highest count and,
     * among equal counts, the lowest hypothesis index, which is V0's result for any thread
     * order. A count of 0 is not written, because V0 compares with a strict > starting from 0.
     *
     * @param matches    the matches
     * @param m          number of matches
     * @param ka         keypoints of A
     * @param kb         keypoints of B
     * @param samples    4 match indices per hypothesis
     * @param n_samples  number of hypotheses
     * @param hyps       output, 9 doubles per solved hypothesis
     * @param best       the best packed value, set to 0 by the host
     * @param thresh2    squared reprojection threshold in px^2
     */
    __global__ void ransac_kernel(const Match *matches, int m, const Keypoint *ka, const Keypoint *kb, const int *samples,
                                  int n_samples, double *hyps, unsigned long long *best, double thresh2)
    {
        const int s = thread_1d();
        if (s >= n_samples)
            return;
        double src[4][2], dst[4][2];
        for (int j = 0; j < 4; ++j)
        {
            const Match &mm = matches[samples[s * 4 + j]];
            src[j][0] = kb[mm.ib].x;
            src[j][1] = kb[mm.ib].y;
            dst[j][0] = ka[mm.ia].x;
            dst[j][1] = ka[mm.ia].y;
        }
        double h[9];
        if (is_degenerate4_hd(src) || is_degenerate4_hd(dst) || !solve_dlt_4pt_hd(src, dst, h))
            return;
        for (int i = 0; i < 9; ++i)
            hyps[s * 9 + i] = h[i];
        int count = 0;
        for (int i = 0; i < m; ++i)
            if (is_inlier(h, matches[i], ka, kb, thresh2))
                ++count;
        if (count > 0)
            atomicMax(best, (static_cast<unsigned long long>(count) << 32) | (0xFFFFFFFFull - static_cast<unsigned int>(s)));
    }

    /**
     * @brief Writes the inlier mask of one homography, one thread per match. Used for the winning
     *        hypothesis and for the re-score of each refit.
     *
     * @param H        homography, B to A coordinates
     * @param matches  the matches
     * @param m        number of matches
     * @param ka       keypoints of A
     * @param kb       keypoints of B
     * @param mask     output, 1 for an inlier and 0 otherwise
     * @param thresh2  squared reprojection threshold in px^2
     */
    __global__ void inlier_mark_kernel(Homog H, const Match *matches, int m, const Keypoint *ka, const Keypoint *kb, uint8_t *mask, double thresh2)
    {
        const int i = thread_1d();
        if (i >= m)
            return;
        mask[i] = is_inlier(H.h, matches[i], ka, kb, thresh2) ? 1 : 0;
    }

    /**
     * @brief Refits the homography on all inliers. One thread walks the mask in match order, so
     *        it builds the same A^T A as V0.
     *
     * @param matches  the matches
     * @param m        number of matches
     * @param ka       keypoints of A
     * @param kb       keypoints of B
     * @param mask     the current inliers
     * @param src      scratch for the B points, 2 doubles per inlier
     * @param dst      scratch for the A points, 2 doubles per inlier
     * @param h_out    output, the 9 doubles of the fit (written only on success)
     * @param ok_out   output, 1 on success and 0 if the fit failed
     */
    __global__ void refit_kernel(const Match *matches, int m, const Keypoint *ka, const Keypoint *kb, const uint8_t *mask,
                                 double *src, double *dst, double *h_out, int *ok_out)
    {
        int n = 0;
        for (int i = 0; i < m; ++i)
        {
            if (!mask[i])
                continue;
            src[2 * n] = kb[matches[i].ib].x;
            src[2 * n + 1] = kb[matches[i].ib].y;
            dst[2 * n] = ka[matches[i].ia].x;
            dst[2 * n + 1] = ka[matches[i].ia].y;
            ++n;
        }
        double h[9];
        const bool ok = refit_dlt_hd(src, dst, n, h);
        if (ok)
            for (int i = 0; i < 9; ++i)
                h_out[i] = h[i];
        *ok_out = ok ? 1 : 0;
    }

    /**
     * @brief Writes the inlier mask of H to the given buffer and counts it.
     *
     * @param ctx      context holding the matches and keypoints
     * @param H        homography to score
     * @param mask     output mask
     * @param thresh2  squared reprojection threshold in px^2
     * @return         number of inliers
     */
    static int mark_and_count(GpuContext &ctx, const Homog &H, DeviceBuffer<uint8_t> &mask, double thresh2)
    {
        const int m = ctx.n_matches;
        const unsigned long long reads = static_cast<unsigned long long>(m) * (sizeof(Match) + 2 * sizeof(Keypoint));
        run_kernel(STAGE, "inlier_mark_kernel", reads, static_cast<unsigned long long>(m), [&]()
                   { inlier_mark_kernel<<<grid_1d(m), BLOCK_1D>>>(H, ctx.matches.data(), m, ctx.a.kps.data(), ctx.b.kps.data(), mask.data(), thresh2); });
        int count = 0;
        run_kernel(STAGE, "thrust_reduce", static_cast<unsigned long long>(m), 0, [&]()
                   { count = thrust::reduce(thrust::cuda::par, mask.data(), mask.data() + m, 0, thrust::plus<int>()); });
        return count;
    }

    /**
     * @brief Uploads the shared pre-generated samples, scores every hypothesis with ransac_kernel
     *        and reads back the winner.
     *
     * @param ctx     context holding the matches (at least 4) and keypoints
     * @param best_h  output, the winning hypothesis (left unchanged if no hypothesis has an inlier)
     * @return        inlier count of the winner, 0 if no hypothesis has an inlier
     */
    int v1_ransac_hypotheses(GpuContext &ctx, Homog &best_h)
    {
        const int m = ctx.n_matches;
        const SampleSet samples = generate_samples(m, params::RANSAC_ITERS, params::RANSAC_SEED);
        CUDA_CHECK(cudaMemcpy(ctx.samples.data(), samples.idx.data(), samples.idx.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(ctx.best_packed.data(), 0, sizeof(unsigned long long)));

        const double thresh2 = params::RANSAC_THRESH_PX * params::RANSAC_THRESH_PX;
        const int n_samples = samples.n_samples;
        const unsigned long long hyp_reads = static_cast<unsigned long long>(n_samples) * (4 * sizeof(int) + 4 * (sizeof(Match) + 2 * sizeof(Keypoint))) +
                                             static_cast<unsigned long long>(n_samples) * m * (sizeof(Match) + 2 * sizeof(Keypoint));
        run_kernel(STAGE, "ransac_kernel", hyp_reads, static_cast<unsigned long long>(n_samples) * 9 * sizeof(double), [&]()
                   { ransac_kernel<<<grid_1d(n_samples), BLOCK_1D>>>(ctx.matches.data(), m, ctx.a.kps.data(), ctx.b.kps.data(), ctx.samples.data(), n_samples,
                                                                     ctx.hypotheses.data(), ctx.best_packed.data(), thresh2); });
        return read_best_hypothesis(ctx, best_h);
    }

    /**
     * @brief Reads the packed best value left by a RANSAC kernel and copies the winning hypothesis.
     *
     * @param ctx     context holding best_packed and the hypotheses
     * @param best_h  output, the winning hypothesis (left unchanged if the count is 0)
     * @return        inlier count of the winner, 0 if no hypothesis has an inlier
     */
    int read_best_hypothesis(GpuContext &ctx, Homog &best_h)
    {
        unsigned long long packed = 0;
        CUDA_CHECK(cudaMemcpy(&packed, ctx.best_packed.data(), sizeof(packed), cudaMemcpyDeviceToHost));
        const int count = static_cast<int>(packed >> 32);
        if (count == 0)
            return 0;
        const int winner = static_cast<int>(0xFFFFFFFFull - (packed & 0xFFFFFFFFull));
        CUDA_CHECK(cudaMemcpy(best_h.h, ctx.hypotheses.data() + winner * 9, 9 * sizeof(double), cudaMemcpyDeviceToHost));
        return count;
    }

    /**
     * @brief Marks the inliers of the winning hypothesis, then runs V1's refit loop on the device.
     *
     * The refit repeats while the inlier set grows, at most params::REFIT_ROUNDS times. As in V0,
     * a failed fit or one with fewer inliers stops without keeping the result; equal keeps it and
     * stops; more keeps it and continues. The inlier mask is left in ctx.best_mask.
     *
     * @param ctx        context holding the matches and keypoints
     * @param best_h     in: the winning hypothesis; out: the refined homography
     * @param n_inliers  in: inlier count of the winner (at least 1); out: inlier count of best_h
     */
    void v1_refit(GpuContext &ctx, Homog &best_h, int &n_inliers)
    {
        const int m = ctx.n_matches;
        const double thresh2 = params::RANSAC_THRESH_PX * params::RANSAC_THRESH_PX;
        mark_and_count(ctx, best_h, ctx.best_mask, thresh2);

        const unsigned long long refit_reads = static_cast<unsigned long long>(m) * (1 + sizeof(Match) + 2 * sizeof(Keypoint));
        for (int round = 0; round < params::REFIT_ROUNDS && n_inliers >= 4; ++round)
        {
            run_kernel(STAGE, "refit_kernel", refit_reads, static_cast<unsigned long long>(n_inliers) * 4 * sizeof(double) + 9 * sizeof(double) + sizeof(int), [&]()
                       { refit_kernel<<<1, 1>>>(ctx.matches.data(), m, ctx.a.kps.data(), ctx.b.kps.data(), ctx.best_mask.data(), ctx.refit_src.data(), ctx.refit_dst.data(),
                                                ctx.refit_h.data(), ctx.refit_ok.data()); });
            int ok = 0;
            CUDA_CHECK(cudaMemcpy(&ok, ctx.refit_ok.data(), sizeof(int), cudaMemcpyDeviceToHost));
            if (!ok)
                break;
            Homog refined;
            CUDA_CHECK(cudaMemcpy(refined.h, ctx.refit_h.data(), 9 * sizeof(double), cudaMemcpyDeviceToHost));
            const int count = mark_and_count(ctx, refined, ctx.mask, thresh2);
            if (count < n_inliers)
                break;
            const bool grew = count > n_inliers;
            best_h = refined;
            n_inliers = count;
            ctx.best_mask.swap(ctx.mask);
            if (!grew)
                break;
        }
    }

    /**
     * @brief Runs stage 5: RANSAC over the shared pre-generated samples, then the refit loop
     *        (v1_ransac_hypotheses, then v1_refit). The inlier mask is left in ctx.best_mask.
     *
     * @param ctx        context holding the matches and keypoints
     * @param n_inliers  number of inliers of the returned H (0 if none was found)
     * @return           H with h[8] = 1 (the identity if there are fewer than 4 matches or no
     *                   hypothesis has an inlier)
     */
    Homog v1_estimate_homography(GpuContext &ctx, int &n_inliers)
    {
        Homog best_h;
        n_inliers = 0;
        const int m = ctx.n_matches;
        if (m < 4)
        {
            if (m > 0)
                CUDA_CHECK(cudaMemset(ctx.best_mask.data(), 0, m));
            return best_h;
        }
        n_inliers = v1_ransac_hypotheses(ctx, best_h);
        if (n_inliers == 0)
        {
            CUDA_CHECK(cudaMemset(ctx.best_mask.data(), 0, m));
            return best_h;
        }
        v1_refit(ctx, best_h, n_inliers);
        return best_h;
    }

} // namespace pan
