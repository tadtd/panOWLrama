/**
 * @file match.cu
 * @brief Stage 4 of V2: brute-force Hamming matching as one tiled all-pairs kernel that finds
 *        both directions at once (match_tiled), then V1's ratio test, cross-check and compaction.
 *
 * Authors: Tống Thanh Phúc
 * References:
 *   - E. Rublee, V. Rabaud, K. Konolige and G. Bradski, "ORB: An efficient alternative to SIFT or SURF", ICCV 2011.
 *   - D. G. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints", IJCV 60(2), 2004 (ratio test).
 *   - D. B. Kirk and W. W. Hwu, "Programming Massively Parallel Processors", 4th ed., Morgan Kaufmann,
 *     2022, ch. 5 "Memory Architecture and Data Locality" (tiling in shared memory).
 */

#include "gpu_context.h"
#include "hd_math.h"
#include "params.h"
#include "v2_cuda.h"

#include <climits>
#include <thrust/copy.h>
#include <thrust/system/cuda/execution_policy.h>

namespace pan
{
    namespace
    {
        const char *const STAGE = "match";
        constexpr int MT = BLOCK_1D; // B descriptors per shared tile = threads per block
        constexpr unsigned int NO_MATCH = 0xFFFFFFFFu;
        static_assert(params::MAX_KEYPOINTS <= 0xFFFF, "ia must fit in the low 16 bits of the packed column best");
    }

    /**
     * @brief One thread per descriptor of A; the block walks B in tiles held in shared memory and
     *        computes every distance once for both directions.
     *
     * Rows (A -> B): best and second best in registers with V0's update rule. That rule keeps
     * the two smallest (distance, ib) pairs in lexicographic order whatever order ib comes in,
     * so each thread starts its walk of the tile at a different offset; with the tile stored one
     * word plane at a time, the 32 lanes of a warp then read 32 different banks.
     * Columns (B -> A): each distance is folded into a per-tile shared minimum of
     * (dist << 16) | ia, then one global atomicMin per B descriptor and block. The minimum has
     * the lowest distance and, among equal distances, the lowest ia, which is V0's rule.
     *
     * @param da        descriptors of A
     * @param db        descriptors of B
     * @param na        number of descriptors of A
     * @param nb        number of descriptors of B
     * @param out       output, best and second best in B for each A
     * @param col_best  output, packed best A for each B; set to NO_MATCH by the host
     */
    __global__ void match_tiled_kernel(const Desc *__restrict__ da, const Desc *__restrict__ db, int na, int nb,
                                       MatchAB *__restrict__ out, unsigned int *col_best)
    {
        __shared__ uint32_t s_b[params::DESC_WORDS][MT];
        __shared__ unsigned int s_col[MT];
        const int t = threadIdx.x;
        const int ia = thread_1d();
        const bool has = ia < na;
        uint32_t a[params::DESC_WORDS];
        for (int k = 0; k < params::DESC_WORDS; ++k)
            a[k] = has ? da[ia].w[k] : 0u;
        int b1 = -1, b2 = -1;
        int d1 = INT_MAX, d2 = INT_MAX;

        for (int base = 0; base < nb; base += MT)
        {
            const int cnt = nb - base < MT ? nb - base : MT;
            if (t < cnt)
            {
                for (int k = 0; k < params::DESC_WORDS; ++k)
                    s_b[k][t] = db[base + t].w[k];
                s_col[t] = NO_MATCH;
            }
            __syncthreads();
            if (has)
            {
                int j = t % cnt;
                for (int step = 0; step < cnt; ++step)
                {
                    int d = 0;
                    for (int k = 0; k < params::DESC_WORDS; ++k)
                        d += __popc(a[k] ^ s_b[k][j]);
                    const int ib = base + j;
                    if (d < d1 || (d == d1 && ib < b1))
                    {
                        d2 = d1;
                        b2 = b1;
                        d1 = d;
                        b1 = ib;
                    }
                    else if (d < d2 || (d == d2 && ib < b2))
                    {
                        d2 = d;
                        b2 = ib;
                    }
                    atomicMin(&s_col[j], (static_cast<unsigned int>(d) << 16) | static_cast<unsigned int>(ia));
                    if (++j == cnt)
                        j = 0;
                }
            }
            __syncthreads();
            if (t < cnt && s_col[t] != NO_MATCH)
                atomicMin(&col_best[base + t], s_col[t]);
        }
        if (has)
        {
            out[ia].b1 = b1;
            out[ia].b2 = b2;
            out[ia].d1 = d1;
            out[ia].d2 = d2;
        }
    }

    /**
     * @brief V1's filter (integer ratio test 4 d1 < 3 d2 and cross-check) reading the packed
     *        column best of match_tiled_kernel. One thread per descriptor of A.
     *
     * @param ab        best and second best in B for each A
     * @param col_best  packed best A for each B, (dist << 16) | ia
     * @param slots     output, one slot per A; ia = -1 if rejected
     * @param na        number of descriptors of A
     */
    __global__ void filter_packed_kernel(const MatchAB *__restrict__ ab, const unsigned int *__restrict__ col_best, Match *__restrict__ slots, int na)
    {
        const int ia = thread_1d();
        if (ia >= na)
            return;
        const MatchAB m = ab[ia];
        const bool ok = m.b1 >= 0 && m.b2 >= 0 && params::RATIO_DEN * m.d1 < params::RATIO_NUM * m.d2 &&
                        static_cast<int>(col_best[m.b1] & 0xFFFFu) == ia;
        slots[ia].ia = ok ? ia : -1;
        slots[ia].ib = m.b1;
        slots[ia].dist = m.d1;
    }

    /**
     * @brief Runs stage 4 of V2. Writes ctx.matches (ascending ia) and ctx.n_matches. With
     *        match_tiled off this is v1_match.
     *
     * @param ctx  context holding the descriptors of both images
     * @param opt  V2 switches (match_tiled)
     */
    void v2_match(GpuContext &ctx, const V2Options &opt)
    {
        if (!opt.match_tiled)
        {
            v1_match(ctx);
            return;
        }
        ctx.n_matches = 0;
        const int na = ctx.a.n_kps, nb = ctx.b.n_kps;
        if (na == 0 || nb == 0)
            return;
        CUDA_CHECK(cudaMemset(ctx.col_best.data(), 0xFF, static_cast<size_t>(nb) * sizeof(unsigned int)));
        const unsigned long long blocks = (na + MT - 1) / MT;
        const unsigned long long reads = static_cast<unsigned long long>(na) * sizeof(Desc) + blocks * nb * sizeof(Desc);
        run_kernel(STAGE, "match_tiled_kernel", reads, static_cast<unsigned long long>(na) * sizeof(MatchAB) + blocks * nb * sizeof(unsigned int), [&]()
                   { match_tiled_kernel<<<grid_1d(na), BLOCK_1D>>>(ctx.a.desc.data(), ctx.b.desc.data(), na, nb, ctx.match_ab.data(), ctx.col_best.data()); });
        run_kernel(STAGE, "filter_kernel", static_cast<unsigned long long>(na) * (sizeof(MatchAB) + sizeof(unsigned int)),
                   static_cast<unsigned long long>(na) * sizeof(Match), [&]()
                   { filter_packed_kernel<<<grid_1d(na), BLOCK_1D>>>(ctx.match_ab.data(), ctx.col_best.data(), ctx.match_slots.data(), na); });

        // copy_if is stable, so the matches stay in ascending ia.
        Match *end = ctx.matches.data();
        run_kernel(STAGE, "thrust_copy_if", static_cast<unsigned long long>(na) * sizeof(Match), static_cast<unsigned long long>(na) * sizeof(Match), [&]()
                   { end = thrust::copy_if(thrust::cuda::par, ctx.match_slots.data(), ctx.match_slots.data() + na, ctx.matches.data(), MatchAccepted()); });
        ctx.n_matches = static_cast<int>(end - ctx.matches.data());
    }

} // namespace pan
