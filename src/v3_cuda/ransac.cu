/**
 * @file ransac.cu
 * @brief Stage 5 of V3: RANSAC with the 4-point solve and the scoring in two kernels
 *        (ransac_split), the winner and the match coordinates read back in one batch
 *        (few_syncs), and V2's host refit (refit_fast).
 *
 * Authors: Đỗ Tiến Đạt
 * References:
 *   - M. A. Fischler and R. C. Bolles, "Random Sample Consensus: A Paradigm for Model Fitting with Applications to
 *     Image Analysis and Automated Cartography", Communications of the ACM 24(6), 1981.
 *   - R. Hartley and A. Zisserman, "Multiple View Geometry in Computer Vision", 2nd ed., Cambridge University Press, 2004.
 *   - NVIDIA, "CUDA C++ Programming Guide", warp shuffle functions.
 */

#include "gpu_context.h"
#include "hd_math.h"
#include "params.h"
#include "ransac_samples.h"
#include "v3_context.h"

#include <cstring>
#include <vector>

namespace pan
{
    namespace
    {
        const char *const STAGE = "ransac";
        constexpr int WARP = 32;
        constexpr unsigned int FULL_MASK = 0xFFFFFFFFu;
        constexpr int SCORE_WARPS = RANSAC_WARPS_PER_BLOCK; // hypotheses per block of the scoring kernel
        constexpr int PTS_TILE = 256;                       // matches per shared-memory tile (8 KB)
    }

    /**
     * @brief Solves one hypothesis per thread (ransac_split): the degeneracy test and the 8x8
     *        double solve that V2's ransac_warp_kernel runs on lane 0 of a warp while the other
     *        31 lanes wait. Same functions and inputs, so the same H bit for bit.
     *
     * @param pts        match coordinates in four planes of m values (bx, by, ax, ay)
     * @param m          number of matches
     * @param samples    4 match indices per hypothesis
     * @param n_samples  number of hypotheses
     * @param hyps       output, 9 doubles per solved hypothesis (others are not written)
     * @param hyp_ok     output, 1 if the hypothesis was solved, 0 if it is degenerate or singular
     */
    __global__ void ransac_solve_kernel(const double *__restrict__ pts, int m, const int *__restrict__ samples, int n_samples,
                                        double *__restrict__ hyps, int *__restrict__ hyp_ok)
    {
        const int s = thread_1d();
        if (s >= n_samples)
            return;
        double src[4][2], dst[4][2];
        for (int j = 0; j < 4; ++j)
        {
            const int k = samples[s * 4 + j];
            src[j][0] = pts[k];
            src[j][1] = pts[m + k];
            dst[j][0] = pts[2 * m + k];
            dst[j][1] = pts[3 * m + k];
        }
        double h[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        const bool ok = !is_degenerate4_hd(src) && !is_degenerate4_hd(dst) && solve_dlt_4pt_hd(src, dst, h);
        if (ok)
            for (int i = 0; i < 9; ++i)
                hyps[s * 9 + i] = h[i];
        hyp_ok[s] = ok ? 1 : 0;
    }

    /**
     * @brief Scores one solved hypothesis per warp and keeps the best in one atomic value
     *        (ransac_split). The scoring part of V2's ransac_warp_kernel, with H read from
     *        global memory (all lanes read the same address) instead of broadcast from lane 0.
     *
     * The block walks the matches in shared-memory tiles; each lane tests every 32nd match with
     * V0's inlier test; the counts are summed with a __shfl_down_sync tree, exact for integers;
     * lane 0 does the packed atomicMax ((count << 32) | ~index, so equal counts keep the lowest
     * index). The winner is therefore the same as V2's for any scheduling.
     *
     * @param pts        match coordinates in four planes of m values (bx, by, ax, ay)
     * @param m          number of matches
     * @param hyps       9 doubles per hypothesis, valid where hyp_ok is 1
     * @param hyp_ok     1 if the hypothesis was solved
     * @param n_samples  number of hypotheses
     * @param best       the best packed value, set to 0 before the launch
     * @param thresh2    squared reprojection threshold in px^2
     */
    __global__ void ransac_score_kernel(const double *__restrict__ pts, int m, const double *__restrict__ hyps, const int *__restrict__ hyp_ok,
                                        int n_samples, unsigned long long *best, double thresh2)
    {
        __shared__ double s_bx[PTS_TILE];
        __shared__ double s_by[PTS_TILE];
        __shared__ double s_ax[PTS_TILE];
        __shared__ double s_ay[PTS_TILE];
        const int lane = threadIdx.x % WARP;
        const int s = blockIdx.x * SCORE_WARPS + threadIdx.x / WARP;
        const bool active = s < n_samples;
        const int ok = active ? hyp_ok[s] : 0;
        double h[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        if (ok)
            for (int i = 0; i < 9; ++i)
                h[i] = hyps[s * 9 + i];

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
            if (ok)
                for (int j = lane; j < n; j += WARP)
                    if (is_inlier_pt(h, s_bx[j], s_by[j], s_ax[j], s_ay[j], thresh2))
                        ++count;
            __syncthreads();
        }
        for (int offset = WARP / 2; offset > 0; offset /= 2)
            count += __shfl_down_sync(FULL_MASK, count, offset);
        if (ok && lane == 0 && count > 0)
            atomicMax(best, (static_cast<unsigned long long>(count) << 32) | (0xFFFFFFFFull - static_cast<unsigned int>(s)));
    }

    /**
     * @brief Copies the winning hypothesis to a fixed place (few_syncs), so the host can read
     *        it in the same batch as the packed best value, without first learning its index.
     *        Launched with at least 9 threads in one block.
     *
     * @param best    packed best value from the scoring kernel
     * @param hyps    9 doubles per hypothesis
     * @param best_h  output, 9 doubles; not written if no hypothesis has an inlier
     */
    __global__ void select_best_kernel(const unsigned long long *best, const double *hyps, double *best_h)
    {
        const unsigned long long packed = *best;
        if ((packed >> 32) == 0)
            return;
        const int winner = static_cast<int>(0xFFFFFFFFull - (packed & 0xFFFFFFFFull));
        const int i = threadIdx.x;
        if (i < 9)
            best_h[i] = hyps[winner * 9 + i];
    }

    /**
     * @brief Runs stage 5 of V3 in one stream. V2 best's algorithm (ransac_warp + refit_fast)
     *        with fewer synchronizations; the inlier mask is left in ctx.best_mask.
     *
     * The samples are V0's (generate_samples) and go up through the pinned mailbox.
     * ransac_split replaces V2's ransac_warp_kernel by ransac_solve_kernel +
     * ransac_score_kernel. With few_syncs, one synchronization reads the packed best value,
     * the winning H (copied by select_best_kernel) and the match coordinates together; without
     * it, they are read one after another as in V2, and the uploads wait too. The refit is
     * refit_on_host, V2's host refit, so H is V0's exactly.
     *
     * @param ctx        context holding the matches and keypoints
     * @param st         V3 state (mailbox, hypothesis flags, best H)
     * @param opt        V3 switches (ransac_split, few_syncs)
     * @param s          stream 0
     * @param n_inliers  number of inliers of the returned H (0 if none was found)
     * @return           H with h[8] = 1 (the identity if there are fewer than 4 matches or no
     *                   hypothesis has an inlier)
     */
    Homog v3_estimate_homography(GpuContext &ctx, V3State &st, const V3Options &opt, cudaStream_t s, int &n_inliers)
    {
        Homog best_h;
        n_inliers = 0;
        const int m = ctx.n_matches;
        if (m < 4)
        {
            if (m > 0)
                CUDA_CHECK(cudaMemsetAsync(ctx.best_mask.data(), 0, m, s));
            return best_h;
        }
        V3Mailbox &box = *st.box;

        const unsigned long long gather_reads = static_cast<unsigned long long>(m) * (sizeof(Match) + 2 * sizeof(Keypoint));
        run_kernel(STAGE, "gather_points_kernel", gather_reads, static_cast<unsigned long long>(m) * 4 * sizeof(double), [&]()
                   { gather_points_kernel<<<grid_1d(m), BLOCK_1D, 0, s>>>(ctx.matches.data(), m, ctx.a.kps.data(), ctx.b.kps.data(), ctx.pts.data()); });

        // The host draws the samples while the GPU gathers the points.
        const SampleSet samples = generate_samples(m, params::RANSAC_ITERS, params::RANSAC_SEED);
        const int n_samples = samples.n_samples;
        std::memcpy(box.samples, samples.idx.data(), samples.idx.size() * sizeof(int));
        CUDA_CHECK(cudaMemcpyAsync(ctx.samples.data(), box.samples, samples.idx.size() * sizeof(int), cudaMemcpyHostToDevice, s));
        if (!opt.few_syncs)
            CUDA_CHECK(cudaStreamSynchronize(s));
        CUDA_CHECK(cudaMemsetAsync(ctx.best_packed.data(), 0, sizeof(unsigned long long), s));

        const double thresh2 = params::RANSAC_THRESH_PX * params::RANSAC_THRESH_PX;
        const int blocks = (n_samples + SCORE_WARPS - 1) / SCORE_WARPS;
        const unsigned long long solve_reads = static_cast<unsigned long long>(n_samples) * 4 * (sizeof(int) + 4 * sizeof(double));
        const unsigned long long score_reads = static_cast<unsigned long long>(blocks) * m * 4 * sizeof(double);
        if (opt.ransac_split)
        {
            run_kernel(STAGE, "ransac_solve_kernel", solve_reads, static_cast<unsigned long long>(n_samples) * (9 * sizeof(double) + sizeof(int)), [&]()
                       { ransac_solve_kernel<<<grid_1d(n_samples), BLOCK_1D, 0, s>>>(ctx.pts.data(), m, ctx.samples.data(), n_samples,
                                                                                    ctx.hypotheses.data(), st.hyp_ok.data()); });
            run_kernel(STAGE, "ransac_score_kernel", score_reads + static_cast<unsigned long long>(n_samples) * 9 * sizeof(double), sizeof(unsigned long long), [&]()
                       { ransac_score_kernel<<<blocks, SCORE_WARPS * WARP, 0, s>>>(ctx.pts.data(), m, ctx.hypotheses.data(), st.hyp_ok.data(), n_samples,
                                                                                  ctx.best_packed.data(), thresh2); });
        }
        else
        {
            run_kernel(STAGE, "ransac_warp_kernel", solve_reads + score_reads, static_cast<unsigned long long>(n_samples) * 9 * sizeof(double), [&]()
                       { ransac_warp_kernel<<<blocks, RANSAC_WARPS_PER_BLOCK * WARP, 0, s>>>(ctx.pts.data(), m, ctx.samples.data(), n_samples,
                                                                                            ctx.hypotheses.data(), ctx.best_packed.data(), thresh2); });
        }

        const size_t pts_bytes = static_cast<size_t>(4) * m * sizeof(double);
        if (opt.few_syncs)
        {
            run_kernel(STAGE, "select_best_kernel", sizeof(unsigned long long) + 9 * sizeof(double), 9 * sizeof(double), [&]()
                       { select_best_kernel<<<1, WARP, 0, s>>>(ctx.best_packed.data(), ctx.hypotheses.data(), st.best_h.data()); });
            CUDA_CHECK(cudaMemcpyAsync(&box.packed, ctx.best_packed.data(), sizeof(unsigned long long), cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaMemcpyAsync(box.best_h, st.best_h.data(), 9 * sizeof(double), cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaMemcpyAsync(box.pts, ctx.pts.data(), pts_bytes, cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
        }
        else
        {
            CUDA_CHECK(cudaMemcpyAsync(&box.packed, ctx.best_packed.data(), sizeof(unsigned long long), cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            if ((box.packed >> 32) != 0)
            {
                const int winner = static_cast<int>(0xFFFFFFFFull - (box.packed & 0xFFFFFFFFull));
                CUDA_CHECK(cudaMemcpyAsync(box.best_h, ctx.hypotheses.data() + static_cast<size_t>(winner) * 9, 9 * sizeof(double), cudaMemcpyDeviceToHost, s));
                CUDA_CHECK(cudaStreamSynchronize(s));
                CUDA_CHECK(cudaMemcpyAsync(box.pts, ctx.pts.data(), pts_bytes, cudaMemcpyDeviceToHost, s));
                CUDA_CHECK(cudaStreamSynchronize(s));
            }
        }

        const int count = static_cast<int>(box.packed >> 32);
        if (count == 0)
        {
            CUDA_CHECK(cudaMemsetAsync(ctx.best_mask.data(), 0, m, s));
            return best_h;
        }
        std::memcpy(best_h.h, box.best_h, sizeof(best_h.h));
        n_inliers = count;

        std::vector<uint8_t> mask;
        refit_on_host(box.pts, m, best_h, n_inliers, mask);
        std::memcpy(box.mask, mask.data(), m);
        CUDA_CHECK(cudaMemcpyAsync(ctx.best_mask.data(), box.mask, m, cudaMemcpyHostToDevice, s));
        if (!opt.few_syncs)
            CUDA_CHECK(cudaStreamSynchronize(s));
        return best_h;
    }

} // namespace pan
