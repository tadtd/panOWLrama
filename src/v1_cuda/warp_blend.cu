/**
 * @file warp_blend.cu
 * @brief Stage 6 of V1: inverse warping of B onto the canvas and feather blending with A,
 *        one thread per output pixel.
 *
 * Authors: Đỗ Tiến Đạt
 * References:
 *   - R. Szeliski, "Computer Vision: Algorithms and Applications", 2nd ed., Springer, 2022,
 *     ch. 8 "Image Alignment and Stitching" (inverse warping, feathering).
 */

#include "gpu_context.h"
#include "hd_math.h"
#include "homography_math.h"

namespace pan
{
    namespace
    {
        const char *const STAGE = "warp_blend";
    }

    /**
     * @brief Rounds a color to the nearest integer, halves away from zero, and clamps it to 8 bits.
     *
     * @param v  color value
     * @return   the value in [0, 255]
     */
    __device__ inline uint8_t to_byte(double v)
    {
        return static_cast<uint8_t>(hd_clamp(static_cast<int>(round(v)), 0, 255));
    }

    /**
     * @brief Computes one canvas pixel per thread, in double like V0, with V0's three cases:
     *        both images (feathered average), only A, only B. A pixel covered by neither is
     *        written black, because the buffer is reused between runs.
     *
     * @param a    pixels of A
     * @param ac   channels of A
     * @param aw   width of A in pixels
     * @param ah   height of A in pixels
     * @param b    pixels of B
     * @param bc   channels of B
     * @param bw   width of B in pixels
     * @param bh   height of B in pixels
     * @param inv  inverse homography, A to B coordinates
     * @param out  output canvas, RGB
     * @param W    canvas width in pixels
     * @param H    canvas height in pixels
     * @param ox   x position of A's origin in the canvas
     * @param oy   y position of A's origin in the canvas
     */
    __global__ void warp_kernel(const uint8_t *a, int ac, int aw, int ah, const uint8_t *b, int bc, int bw, int bh,
                                Homog inv, uint8_t *out, int W, int H, int ox, int oy)
    {
        const int x = thread_x();
        const int y = thread_y();
        if (x >= W || y >= H)
            return;
        const double wx = x - ox;
        const double wy = y - oy;
        const bool va = wx >= 0.0 && wy >= 0.0 && wx <= aw - 1.0 && wy <= ah - 1.0;
        double ca[3] = {0.0, 0.0, 0.0}, cb[3] = {0.0, 0.0, 0.0};
        if (va)
        {
            const int ax = static_cast<int>(round(wx));
            const int ay = static_cast<int>(round(wy));
            const size_t p = static_cast<size_t>(idx(hd_clamp(ax, 0, aw - 1), hd_clamp(ay, 0, ah - 1), aw)) * ac;
            ca[0] = a[p];
            ca[1] = a[p + 1];
            ca[2] = a[p + 2];
        }
        double bx = 0.0, by = 0.0;
        const bool vb = apply_h_hd(inv.h, wx, wy, bx, by) && bilinear_hd(b, bw, bh, bc, bx, by, cb);
        const size_t op = static_cast<size_t>(idx(x, y, W)) * 3;
        if (va && vb)
        {
            const int wa = border_weight_hd(wx, wy, aw, ah);
            const int wb = border_weight_hd(bx, by, bw, bh);
            for (int c = 0; c < 3; ++c)
                out[op + c] = to_byte((wa * ca[c] + wb * cb[c]) / (wa + wb));
        }
        else if (va)
        {
            for (int c = 0; c < 3; ++c)
                out[op + c] = static_cast<uint8_t>(ca[c]);
        }
        else if (vb)
        {
            for (int c = 0; c < 3; ++c)
                out[op + c] = to_byte(cb[c]);
        }
        else
        {
            for (int c = 0; c < 3; ++c)
                out[op + c] = 0;
        }
    }

    /**
     * @brief Runs stage 6. Writes ctx.canvas, ctx.canvas_w and ctx.canvas_h.
     *
     * @param ctx  context holding both input images
     * @param H    homography mapping B coordinates to A coordinates
     * @return     false, without launching, if the canvas is invalid or too large or H is not invertible
     */
    bool v1_warp_blend(GpuContext &ctx, const Homog &H)
    {
        const GpuImage &a = ctx.a;
        const GpuImage &b = ctx.b;
        int W = 0, Hout = 0, ox = 0, oy = 0;
        Homog inv;
        if (!compute_canvas(H, a.w, a.h, b.w, b.h, W, Hout, ox, oy) || !invert3x3(H, inv))
            return false;
        ctx.canvas_w = W;
        ctx.canvas_h = Hout;
        const unsigned long long n = static_cast<unsigned long long>(W) * Hout;
        ctx.canvas.reserve(n * 3);
        // Upper bound of the reads: one pixel of A and four of B per output pixel.
        run_kernel(STAGE, "warp_kernel", n * 15, n * 3, [&]()
                   { warp_kernel<<<grid_2d(W, Hout), dim3(BLOCK_2D_X, BLOCK_2D_Y)>>>(a.rgb.data(), a.c, a.w, a.h, b.rgb.data(), b.c, b.w, b.h, inv, ctx.canvas.data(), W, Hout, ox, oy); });
        return true;
    }

} // namespace pan
