/**
 * @file preprocess.cu
 * @brief Stage 1 of V3: V1's gray and separable blur kernels (V2 best keeps them), launched on
 *        the image's own stream.
 *
 * Authors: Đàm Tiến Đạt
 * References:
 *   - ITU-R Recommendation BT.601 (luma weights 0.299, 0.587, 0.114).
 */

#include "gpu_context.h"
#include "hd_math.h"
#include "params.h"
#include "v3_context.h"

namespace pan
{
    namespace
    {
        const char *const STAGE = "preprocess";
    }

    /**
     * @brief Runs stage 1 on one image in a stream. The result is written to img.blur; the
     *        kernels and their order are V1's, so the blur is bit-identical to V2 best.
     *
     * @param img  image whose pixels were uploaded to img.rgb
     * @param s    stream of this image
     */
    void v3_preprocess(GpuImage &img, cudaStream_t s)
    {
        const int w = img.w, h = img.h, c = img.c;
        const unsigned long long n = static_cast<unsigned long long>(w) * h;
        const dim3 grid = grid_2d(w, h);
        const dim3 block(BLOCK_2D_X, BLOCK_2D_Y);

        BlurWeights weights;
        gaussian_weights(weights.w);

        run_kernel(STAGE, "gray_kernel", n * 3, n * sizeof(float), [&]()
                   { gray_kernel<<<grid, block, 0, s>>>(img.rgb.data(), img.gray.data(), w, h, c); });
        run_kernel(STAGE, "blur_h_kernel", n * params::BLUR_KERNEL * sizeof(float), n * sizeof(float), [&]()
                   { blur_h_kernel<<<grid, block, 0, s>>>(img.gray.data(), img.tmp.data(), w, h, weights); });
        run_kernel(STAGE, "blur_v_kernel", n * params::BLUR_KERNEL * sizeof(float), n * sizeof(float), [&]()
                   { blur_v_kernel<<<grid, block, 0, s>>>(img.tmp.data(), img.blur.data(), w, h, weights); });
    }

} // namespace pan
