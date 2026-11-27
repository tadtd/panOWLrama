/**
 * @file match.cu
 * @brief Stage 4 of V3: V2's tiled matching kernel and filter on stream 0, then the accepted
 *        matches compacted with cub::DeviceSelect::If and preallocated temp storage (cub).
 *
 * Authors: Tống Thanh Phúc
 * References:
 *   - D. G. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints", IJCV 60(2), 2004 (ratio test).
 *   - NVIDIA, "CUB" documentation: DeviceSelect::If.
 */

#include "gpu_context.h"
#include "params.h"
#include "v3_context.h"

#include <cub/cub.cuh>
#include <thrust/copy.h>
#include <thrust/system/cuda/execution_policy.h>

namespace pan
{
    namespace
    {
        const char *const STAGE = "match";
    }

    /**
     * @brief Runs stage 4 of V3 in one stream. Writes ctx.matches (ascending ia) and
     *        ctx.n_matches.
     *
     * The kernels are V2's match_tiled_kernel and filter_packed_kernel. With cub, the accepted
     * slots are compacted by cub::DeviceSelect::If, which keeps the input order like
     * thrust::copy_if, so the matches are the same; its count is read back through the pinned
     * mailbox with one synchronization, which the host needs anyway to draw the RANSAC samples.
     * Without cub this is V2's thrust::copy_if on the stream.
     *
     * @param ctx  context holding the descriptors of both images
     * @param st   V3 state (mailbox, select count, CUB temp storage of stream 0)
     * @param opt  V3 switches (cub)
     * @param s    stream 0, after B's stages 1-3 have joined it
     */
    void v3_match(GpuContext &ctx, V3State &st, const V3Options &opt, cudaStream_t s)
    {
        ctx.n_matches = 0;
        const int na = ctx.a.n_kps, nb = ctx.b.n_kps;
        if (na == 0 || nb == 0)
            return;
        CUDA_CHECK(cudaMemsetAsync(ctx.col_best.data(), 0xFF, static_cast<size_t>(nb) * sizeof(unsigned int), s));
        const unsigned long long blocks = (na + BLOCK_1D - 1) / BLOCK_1D;
        const unsigned long long reads = static_cast<unsigned long long>(na) * sizeof(Desc) + blocks * nb * sizeof(Desc);
        run_kernel(STAGE, "match_tiled_kernel", reads, static_cast<unsigned long long>(na) * sizeof(MatchAB) + blocks * nb * sizeof(unsigned int), [&]()
                   { match_tiled_kernel<<<grid_1d(na), BLOCK_1D, 0, s>>>(ctx.a.desc.data(), ctx.b.desc.data(), na, nb, ctx.match_ab.data(), ctx.col_best.data()); });
        run_kernel(STAGE, "filter_kernel", static_cast<unsigned long long>(na) * (sizeof(MatchAB) + sizeof(unsigned int)),
                   static_cast<unsigned long long>(na) * sizeof(Match), [&]()
                   { filter_packed_kernel<<<grid_1d(na), BLOCK_1D, 0, s>>>(ctx.match_ab.data(), ctx.col_best.data(), ctx.match_slots.data(), na); });

        const unsigned long long slot_bytes = static_cast<unsigned long long>(na) * sizeof(Match);
        if (opt.cub)
        {
            V3ImageBuffers &buf = st.img[0];
            size_t bytes = 0;
            CUDA_CHECK(cub::DeviceSelect::If(nullptr, bytes, ctx.match_slots.data(), ctx.matches.data(), st.n_selected.data(), na, MatchAccepted(), s));
            buf.temp.reserve(bytes > 0 ? bytes : 1); // a null pointer would turn the call into a size query
            run_kernel(STAGE, "cub_select_if", slot_bytes, slot_bytes, [&]()
                       { CUDA_CHECK(cub::DeviceSelect::If(buf.temp.data(), bytes, ctx.match_slots.data(), ctx.matches.data(), st.n_selected.data(), na,
                                                          MatchAccepted(), s)); });
            CUDA_CHECK(cudaMemcpyAsync(&st.box->n_matches, st.n_selected.data(), sizeof(int), cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            ctx.n_matches = st.box->n_matches;
        }
        else
        {
            Match *end = ctx.matches.data();
            run_kernel(STAGE, "thrust_copy_if", slot_bytes, slot_bytes, [&]()
                       { end = thrust::copy_if(thrust::cuda::par.on(s), ctx.match_slots.data(), ctx.match_slots.data() + na, ctx.matches.data(), MatchAccepted()); });
            ctx.n_matches = static_cast<int>(end - ctx.matches.data());
        }
    }

} // namespace pan
