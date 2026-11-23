/**
 * @file warp_blend.cu
 * @brief Stage 6 of V2: inverse warping and feather blending with per-pixel math in float
 *        (warp_f32) and RGBA images read through the read-only cache (warp_mem).
 *
 * Authors: Đỗ Tiến Đạt
 * References:
 *   - R. Szeliski, "Computer Vision: Algorithms and Applications", 2nd ed., Springer, 2022,
 *     ch. 8 "Image Alignment and Stitching" (inverse warping, feathering).
 *   - NVIDIA, "CUDA C++ Best Practices Guide" (constant memory, read-only data cache, FP64 throughput).
 */

#include "gpu_context.h"
#include "hd_math.h"
#include "homography_math.h"
#include "v2_cuda.h"

#include <type_traits>

namespace pan
{
    namespace
    {
        const char *const STAGE = "warp_blend";
    }

    // H^-1 (A to B coordinates) for the V2 warp. Every thread reads the same address, which is
    // the access pattern constant memory broadcasts in one transaction.
    __constant__ double c_inv_d[9];
    __constant__ float c_inv_f[9];

    /**
     * @brief Rounds a float color to the nearest integer, halves away from zero, and clamps it to 8 bits.
     *
     * @param v  color value
     * @return   the value in [0, 255]
     */
    __device__ inline uint8_t to_byte_v2(float v)
    {
        return static_cast<uint8_t>(hd_clamp(static_cast<int>(roundf(v)), 0, 255));
    }

    /**
     * @brief Rounds a double color like V1's to_byte: nearest integer, halves away from zero, clamped.
     *
     * @param v  color value
     * @return   the value in [0, 255]
     */
    __device__ inline uint8_t to_byte_v2(double v)
    {
        return static_cast<uint8_t>(hd_clamp(static_cast<int>(round(v)), 0, 255));
    }

    /**
     * @brief Bilinear sample of an RGBA image, one 4-byte read-only load per tap. Same inside
     *        test, clamped neighbours and weight order as bilinear_hd, in float or double.
     *
     * @param data  RGBA pixels (alpha unused)
     * @param w     image width in pixels
     * @param h     image height in pixels
     * @param x     column, may be fractional
     * @param y     row, may be fractional
     * @param rgb   interpolated color (written only on success)
     * @return      false if the point is outside [0, w-1] x [0, h-1]
     */
    template <typename Real>
    __device__ inline bool bilinear_rgba(const uchar4 *__restrict__ data, int w, int h, Real x, Real y, Real *rgb)
    {
        const Real one = static_cast<Real>(1);
        if (x < static_cast<Real>(0) || y < static_cast<Real>(0) || x > w - one || y > h - one)
            return false;
        int x0, y0;
        if constexpr (std::is_same<Real, float>::value)
        {
            x0 = static_cast<int>(floorf(x));
            y0 = static_cast<int>(floorf(y));
        }
        else
        {
            x0 = static_cast<int>(floor(x));
            y0 = static_cast<int>(floor(y));
        }
        const int x1 = x0 + 1 < w - 1 ? x0 + 1 : w - 1;
        const int y1 = y0 + 1 < h - 1 ? y0 + 1 : h - 1;
        const Real tx = x - x0;
        const Real ty = y - y0;
        const uchar4 p00 = __ldg(&data[idx(x0, y0, w)]);
        const uchar4 p10 = __ldg(&data[idx(x1, y0, w)]);
        const uchar4 p01 = __ldg(&data[idx(x0, y1, w)]);
        const uchar4 p11 = __ldg(&data[idx(x1, y1, w)]);
        const Real v00[3] = {static_cast<Real>(p00.x), static_cast<Real>(p00.y), static_cast<Real>(p00.z)};
        const Real v10[3] = {static_cast<Real>(p10.x), static_cast<Real>(p10.y), static_cast<Real>(p10.z)};
        const Real v01[3] = {static_cast<Real>(p01.x), static_cast<Real>(p01.y), static_cast<Real>(p01.z)};
        const Real v11[3] = {static_cast<Real>(p11.x), static_cast<Real>(p11.y), static_cast<Real>(p11.z)};
        for (int c = 0; c < 3; ++c)
            rgb[c] = (one - tx) * (one - ty) * v00[c] + tx * (one - ty) * v10[c] + (one - tx) * ty * v01[c] + tx * ty * v11[c];
        return true;
    }

    /**
     * @brief Copies an interleaved 8-bit image into RGBA, one thread per pixel, so the warp can
     *        fetch a whole pixel with one aligned 4-byte load.
     *
     * @param rgb  input pixels with c >= 3 channels
     * @param c    number of input channels
     * @param out  output RGBA pixels (alpha set to 255)
     * @param n    number of pixels
     */
    __global__ void rgba_kernel(const uint8_t *__restrict__ rgb, int c, uchar4 *__restrict__ out, int n)
    {
        const int i = thread_1d();
        if (i >= n)
            return;
        const size_t p = static_cast<size_t>(i) * c;
        out[i] = make_uchar4(rgb[p], rgb[p + 1], rgb[p + 2], 255);
    }

    /**
     * @brief Computes one canvas pixel per thread with V0's three cases (both images, only A,
     *        only B; black otherwise). H^-1 comes from constant memory.
     *
     * F32 = true does the B mapping, bilinear weights, feather weights and blend in float
     * (warp_f32). RGBA = true reads both images as uchar4 through __ldg (warp_mem). With both
     * false it computes exactly what V1's warp_kernel computes. A's pixel is fetched at the
     * integer position x - ox, y - oy, which equals V1's rounded and clamped position whenever
     * the pixel is inside A.
     *
     * @param a    pixels of A (used when RGBA is false)
     * @param a4   RGBA pixels of A (used when RGBA is true)
     * @param ac   channels of A
     * @param aw   width of A in pixels
     * @param ah   height of A in pixels
     * @param b    pixels of B (used when RGBA is false)
     * @param b4   RGBA pixels of B (used when RGBA is true)
     * @param bc   channels of B
     * @param bw   width of B in pixels
     * @param bh   height of B in pixels
     * @param out  output canvas, RGB
     * @param W    canvas width in pixels
     * @param H    canvas height in pixels
     * @param ox   x position of A's origin in the canvas
     * @param oy   y position of A's origin in the canvas
     */
    template <bool F32, bool RGBA>
    __global__ void warp_v2_kernel(const uint8_t *__restrict__ a, const uchar4 *__restrict__ a4, int ac, int aw, int ah,
                                   const uint8_t *__restrict__ b, const uchar4 *__restrict__ b4, int bc, int bw, int bh,
                                   uint8_t *__restrict__ out, int W, int H, int ox, int oy)
    {
        using Real = typename std::conditional<F32, float, double>::type;
        const int x = thread_x();
        const int y = thread_y();
        if (x >= W || y >= H)
            return;
        const int ax = x - ox;
        const int ay = y - oy;
        const Real wx = static_cast<Real>(ax);
        const Real wy = static_cast<Real>(ay);
        const bool va = ax >= 0 && ay >= 0 && ax <= aw - 1 && ay <= ah - 1;
        Real ca[3] = {0, 0, 0}, cb[3] = {0, 0, 0};
        if (va)
        {
            if constexpr (RGBA)
            {
                const uchar4 p = __ldg(&a4[idx(ax, ay, aw)]);
                ca[0] = p.x;
                ca[1] = p.y;
                ca[2] = p.z;
            }
            else
            {
                const size_t p = static_cast<size_t>(idx(ax, ay, aw)) * ac;
                ca[0] = a[p];
                ca[1] = a[p + 1];
                ca[2] = a[p + 2];
            }
        }
        Real bx = 0, by = 0;
        bool vb;
        if constexpr (F32)
            vb = apply_h_f(c_inv_f, wx, wy, bx, by);
        else
            vb = apply_h_hd(c_inv_d, wx, wy, bx, by);
        if (vb)
        {
            if constexpr (RGBA)
                vb = bilinear_rgba<Real>(b4, bw, bh, bx, by, cb);
            else if constexpr (F32)
                vb = bilinear_f(b, bw, bh, bc, bx, by, cb);
            else
                vb = bilinear_hd(b, bw, bh, bc, bx, by, cb);
        }
        const size_t op = static_cast<size_t>(idx(x, y, W)) * 3;
        if (va && vb)
        {
            int wa, wb;
            if constexpr (F32)
            {
                wa = border_weight_f(wx, wy, aw, ah);
                wb = border_weight_f(bx, by, bw, bh);
            }
            else
            {
                wa = border_weight_hd(wx, wy, aw, ah);
                wb = border_weight_hd(bx, by, bw, bh);
            }
            for (int c = 0; c < 3; ++c)
            {
                const Real v = (wa * ca[c] + wb * cb[c]) / (wa + wb);
                out[op + c] = to_byte_v2(v);
            }
        }
        else if (va)
        {
            for (int c = 0; c < 3; ++c)
                out[op + c] = static_cast<uint8_t>(ca[c]);
        }
        else if (vb)
        {
            for (int c = 0; c < 3; ++c)
                out[op + c] = to_byte_v2(cb[c]);
        }
        else
        {
            for (int c = 0; c < 3; ++c)
                out[op + c] = 0;
        }
    }

    /**
     * @brief Runs stage 6 of V2. Writes ctx.canvas, ctx.canvas_w and ctx.canvas_h.
     *
     * The canvas and H^-1 are computed on the host in double with V0's functions, as in V1.
     * H^-1 is then copied to constant memory (as float for warp_f32). With warp_mem the two
     * input images are first copied to RGBA on the device; that copy is part of this stage.
     * With both switches off this is V1's v1_warp_blend, on the default stream.
     *
     * Every copy and launch goes to stream s: V2 passes 0 (the default stream), V3 passes its
     * own stream so that nothing in V3 runs on the default stream. H^-1 is copied with
     * cudaMemcpyToSymbolAsync from a local array; a copy from pageable host memory is staged
     * before the call returns, so the array may go out of scope.
     *
     * @param ctx  context holding both input images
     * @param H    homography mapping B coordinates to A coordinates
     * @param opt  V2 switches (warp_f32, warp_mem)
     * @param s    stream for the copies and kernels (0 for the default stream)
     * @return     false, without launching, if the canvas is invalid or too large or H is not invertible
     */
    bool v2_warp_blend(GpuContext &ctx, const Homog &H, const V2Options &opt, cudaStream_t s)
    {
        if (!opt.warp_f32 && !opt.warp_mem)
            return v1_warp_blend(ctx, H);
        GpuImage &a = ctx.a;
        GpuImage &b = ctx.b;
        int W = 0, Hout = 0, ox = 0, oy = 0;
        Homog inv;
        if (!compute_canvas(H, a.w, a.h, b.w, b.h, W, Hout, ox, oy) || !invert3x3(H, inv))
            return false;
        ctx.canvas_w = W;
        ctx.canvas_h = Hout;
        const unsigned long long n = static_cast<unsigned long long>(W) * Hout;
        ctx.canvas.reserve(n * 3);

        if (opt.warp_f32)
        {
            float inv_f[9];
            for (int i = 0; i < 9; ++i)
                inv_f[i] = static_cast<float>(inv.h[i]);
            CUDA_CHECK(cudaMemcpyToSymbolAsync(c_inv_f, inv_f, sizeof(inv_f), 0, cudaMemcpyHostToDevice, s));
        }
        else
        {
            CUDA_CHECK(cudaMemcpyToSymbolAsync(c_inv_d, inv.h, sizeof(inv.h), 0, cudaMemcpyHostToDevice, s));
        }

        if (opt.warp_mem)
        {
            for (GpuImage *img : {&a, &b})
            {
                const int np = img->w * img->h;
                run_kernel(STAGE, "rgba_kernel", static_cast<unsigned long long>(np) * img->c, static_cast<unsigned long long>(np) * 4, [&]()
                           { rgba_kernel<<<grid_1d(np), BLOCK_1D, 0, s>>>(img->rgb.data(), img->c, img->rgba.data(), np); });
            }
        }

        const dim3 grid = grid_2d(W, Hout);
        const dim3 block(BLOCK_2D_X, BLOCK_2D_Y);
        // Upper bound of the reads: one pixel of A and four of B per output pixel.
        const unsigned long long reads = n * (opt.warp_mem ? 20 : 15);
        if (opt.warp_f32 && opt.warp_mem)
            run_kernel(STAGE, "warp_f32_rgba_kernel", reads, n * 3, [&]()
                       { warp_v2_kernel<true, true><<<grid, block, 0, s>>>(a.rgb.data(), a.rgba.data(), a.c, a.w, a.h, b.rgb.data(), b.rgba.data(), b.c, b.w, b.h,
                                                                    ctx.canvas.data(), W, Hout, ox, oy); });
        else if (opt.warp_f32)
            run_kernel(STAGE, "warp_f32_kernel", reads, n * 3, [&]()
                       { warp_v2_kernel<true, false><<<grid, block, 0, s>>>(a.rgb.data(), a.rgba.data(), a.c, a.w, a.h, b.rgb.data(), b.rgba.data(), b.c, b.w, b.h,
                                                                     ctx.canvas.data(), W, Hout, ox, oy); });
        else
            run_kernel(STAGE, "warp_rgba_kernel", reads, n * 3, [&]()
                       { warp_v2_kernel<false, true><<<grid, block, 0, s>>>(a.rgb.data(), a.rgba.data(), a.c, a.w, a.h, b.rgb.data(), b.rgba.data(), b.c, b.w, b.h,
                                                                     ctx.canvas.data(), W, Hout, ox, oy); });
        return true;
    }

} // namespace pan
