/**
 * @file match.cu
 * @brief Stage 4 of V1: brute-force Hamming matching with ratio test and cross-check.
 *
 * Authors: Tống Thanh Phúc
 * References:
 *   - D. G. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints", IJCV 60(2), 2004 (ratio test).
 */

#include "gpu_context.h"
#include "hd_math.h"
#include "params.h"

#include <climits>
#include <thrust/copy.h>
#include <thrust/system/cuda/execution_policy.h>

namespace pan
{
    namespace
    {
        const char *const STAGE = "match";
    }

    /**
     * @brief Finds, per thread, the best descriptor of A for one descriptor of B (for the
     *        cross-check). The scan goes upward, so on equal distances the lower index stays.
     *
     * @param da    descriptors of A
     * @param db    descriptors of B
     * @param na    number of descriptors of A
     * @param nb    number of descriptors of B
     * @param best  output, the index in A for each descriptor of B
     */
    __global__ void match_ba_kernel(const Desc *da, const Desc *db, int na, int nb, int *best)
    {
        const int ib = thread_1d();
        if (ib >= nb)
            return;
        int best_a = -1;
        int best_d = INT_MAX;
        for (int ia = 0; ia < na; ++ia)
        {
            const int d = hamming_hd(db[ib], da[ia]);
            if (d < best_d || (d == best_d && ia < best_a))
            {
                best_d = d;
                best_a = ia;
            }
        }
        best[ib] = best_a;
    }

    /**
     * @brief Finds, per thread, the best and second-best descriptor of B for one descriptor of A,
     *        with V0's exact update rule. On a tie d2 = d1, so the ratio test rejects the match.
     *
     * @param da   descriptors of A
     * @param db   descriptors of B
     * @param na   number of descriptors of A
     * @param nb   number of descriptors of B
     * @param out  output, the two best of each descriptor of A; b2 stays -1 if nb is 1
     */
    __global__ void match_ab_kernel(const Desc *da, const Desc *db, int na, int nb, MatchAB *out)
    {
        const int ia = thread_1d();
        if (ia >= na)
            return;
        int b1 = -1, b2 = -1;
        int d1 = INT_MAX, d2 = INT_MAX;
        for (int ib = 0; ib < nb; ++ib)
        {
            const int d = hamming_hd(da[ia], db[ib]);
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
        }
        out[ia].b1 = b1;
        out[ia].b2 = b2;
        out[ia].d1 = d1;
        out[ia].d2 = d2;
    }

    /**
     * @brief Applies the integer ratio test and the cross-check to one descriptor of A per thread.
     *
     * @param ab     best and second best of each descriptor of A
     * @param best   best descriptor of A for each descriptor of B
     * @param slots  output, one per descriptor of A; ia is -1 if the match is rejected
     * @param na     number of descriptors of A
     */
    __global__ void filter_kernel(const MatchAB *ab, const int *best, Match *slots, int na)
    {
        const int ia = thread_1d();
        if (ia >= na)
            return;
        const MatchAB m = ab[ia];
        const bool ok = m.b1 >= 0 && m.b2 >= 0 && params::RATIO_DEN * m.d1 < params::RATIO_NUM * m.d2 && best[m.b1] == ia;
        slots[ia].ia = ok ? ia : -1;
        slots[ia].ib = m.b1;
        slots[ia].dist = m.d1;
    }

    // Keeps the slots that filter_kernel accepted.
    struct IsAccepted
    {
        /**
         * @brief Tells whether a slot holds an accepted match.
         *
         * @param m  the slot
         * @return   true if the match was accepted
         */
        __host__ __device__ bool operator()(const Match &m) const
        {
            return m.ia >= 0;
        }
    };

    /**
     * @brief Runs stage 4. Writes ctx.matches, ordered by ia, and ctx.n_matches.
     *
     * @param ctx  context whose images hold the stage 3 descriptors
     */
    void v1_match(GpuContext &ctx)
    {
        ctx.n_matches = 0;
        const int na = ctx.a.n_kps, nb = ctx.b.n_kps;
        if (na == 0 || nb == 0)
            return;
        const unsigned long long pair_bytes = static_cast<unsigned long long>(na) * nb * 2 * sizeof(Desc);
        const Desc *da = ctx.a.desc.data();
        const Desc *db = ctx.b.desc.data();

        run_kernel(STAGE, "match_ba_kernel", pair_bytes, static_cast<unsigned long long>(nb) * sizeof(int), [&]()
                   { match_ba_kernel<<<grid_1d(nb), BLOCK_1D>>>(da, db, na, nb, ctx.best_a_for_b.data()); });
        run_kernel(STAGE, "match_ab_kernel", pair_bytes, static_cast<unsigned long long>(na) * sizeof(MatchAB), [&]()
                   { match_ab_kernel<<<grid_1d(na), BLOCK_1D>>>(da, db, na, nb, ctx.match_ab.data()); });
        run_kernel(STAGE, "filter_kernel", static_cast<unsigned long long>(na) * (sizeof(MatchAB) + sizeof(int)),
                   static_cast<unsigned long long>(na) * sizeof(Match), [&]()
                   { filter_kernel<<<grid_1d(na), BLOCK_1D>>>(ctx.match_ab.data(), ctx.best_a_for_b.data(), ctx.match_slots.data(), na); });

        // copy_if is stable, so the matches stay in ascending ia.
        Match *end = ctx.matches.data();
        run_kernel(STAGE, "thrust_copy_if", static_cast<unsigned long long>(na) * sizeof(Match), static_cast<unsigned long long>(na) * sizeof(Match), [&]()
                   { end = thrust::copy_if(thrust::cuda::par, ctx.match_slots.data(), ctx.match_slots.data() + na, ctx.matches.data(), IsAccepted()); });
        ctx.n_matches = static_cast<int>(end - ctx.matches.data());
    }

} // namespace pan
