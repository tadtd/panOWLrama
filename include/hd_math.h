/**
 * @file hd_math.h
 * @brief Math shared by the CPU and GPU versions (PAN_HD): homography solve, refit, orientation
 *        bins, Hamming distance and warp sampling. One copy, so the versions cannot drift apart.
 *
 * Authors: Đỗ Tiến Đạt (homography math, warp sampling), Tống Thanh Phúc
 *          (orientation bins, Hamming distance), Đàm Tiến Đạt (blur weights)
 * References:
 *   - R. Hartley and A. Zisserman, "Multiple View Geometry in Computer Vision", 2nd ed., Cambridge University Press, 2004.
 *   - R. Hartley, "In Defense of the Eight-Point Algorithm", IEEE TPAMI 19(6), 1997 (point normalization).
 *   - G. H. Golub and C. F. Van Loan, "Matrix Computations", Johns Hopkins University Press (Jacobi eigenvalue method).
 *   - P. Wegner, "A Technique for Counting Ones in a Binary Computer", Communications of the ACM 3(5), 1960 (portable popcount).
 */

#pragma once

#include "common.h"
#include "params.h"

#include <math.h>

namespace pan
{
    /**
     * @brief Checks that a value is neither infinite nor NaN, on both CPU and GPU.
     *
     * @param v  value to check
     * @return   true if v is finite
     */
    PAN_HD inline bool hd_finite(double v)
    {
        return v - v == 0.0;
    }

    /**
     * @brief Clamps an integer to a range.
     *
     * @param v   value to clamp
     * @param lo  lowest allowed value
     * @param hi  highest allowed value
     * @return    v limited to [lo, hi]
     */
    PAN_HD inline int hd_clamp(int v, int lo, int hi)
    {
        return v < lo ? lo : (v > hi ? hi : v);
    }

    /**
     * @brief Computes the normalized 1D Gaussian blur weights. Runs on the host in every version.
     *
     * @param kernel  output array of params::BLUR_KERNEL weights, summing to 1
     */
    inline void gaussian_weights(float *kernel)
    {
        constexpr int R = params::BLUR_KERNEL / 2;
        float sum = 0.0f;
        for (int i = -R; i <= R; ++i)
        {
            const float v = expf(-(i * i) / (2.0f * params::BLUR_SIGMA * params::BLUR_SIGMA));
            kernel[i + R] = v;
            sum += v;
        }
        for (int i = 0; i < params::BLUR_KERNEL; ++i)
            kernel[i] /= sum;
    }

    /**
     * @brief Quantizes an angle to the nearest of params::ANGLE_BINS bins.
     *
     * @param theta_rad  angle in radians, in any range
     * @return           bin in [0, ANGLE_BINS)
     */
    PAN_HD inline int angle_to_bin_hd(float theta_rad)
    {
        constexpr float two_pi = 6.2831853071795864769f;
        float t = fmodf(theta_rad, two_pi);
        if (t < 0.0f)
            t += two_pi;
        int bin = static_cast<int>(floorf(t * params::ANGLE_BINS / two_pi + 0.5f));
        if (bin >= params::ANGLE_BINS)
            bin -= params::ANGLE_BINS;
        return bin;
    }

    /**
     * @brief Computes the Hamming distance between two 256-bit descriptors (XOR + popcount over 8 words).
     *
     * @param a  first descriptor
     * @param b  second descriptor
     * @return   number of differing bits, in [0, 256]
     */
    PAN_HD inline int hamming_hd(const Desc &a, const Desc &b)
    {
        int d = 0;
        for (int i = 0; i < params::DESC_WORDS; ++i)
        {
#if defined(__CUDA_ARCH__)
            d += __popc(a.w[i] ^ b.w[i]);
#elif defined(__GNUG__)
            d += __builtin_popcount(a.w[i] ^ b.w[i]);
#else
            // Portable popcount: clear the lowest set bit until none is left.
            uint32_t x = a.w[i] ^ b.w[i];
            while (x)
            {
                x &= x - 1;
                ++d;
            }
#endif
        }
        return d;
    }

    /**
     * @brief Solves the n x n system A x = b by Gauss-Jordan elimination with partial pivoting.
     *
     * @param A  row-major n x n matrix (overwritten)
     * @param b  right-hand side of length n (overwritten)
     * @param x  solution of length n (written only on success)
     * @param n  size of the system
     * @return   false if A is (nearly) singular: a pivot is below 1e-12 in magnitude
     */
    PAN_HD inline bool solve_linear_hd(double *A, double *b, double *x, int n)
    {
        for (int col = 0; col < n; ++col)
        {
            int pivot = col;
            double best = fabs(A[col * n + col]);
            for (int r = col + 1; r < n; ++r)
            {
                const double v = fabs(A[r * n + col]);
                if (v > best)
                {
                    best = v;
                    pivot = r;
                }
            }
            if (best < 1.0e-12)
                return false;
            if (pivot != col)
            {
                for (int c = col; c < n; ++c)
                {
                    const double swap_a = A[col * n + c];
                    A[col * n + c] = A[pivot * n + c];
                    A[pivot * n + c] = swap_a;
                }
                const double swap_b = b[col];
                b[col] = b[pivot];
                b[pivot] = swap_b;
            }
            const double diag = A[col * n + col];
            for (int c = col; c < n; ++c)
                A[col * n + c] /= diag;
            b[col] /= diag;
            for (int r = 0; r < n; ++r)
            {
                if (r == col)
                    continue;
                const double f = A[r * n + col];
                if (fabs(f) < 1.0e-20)
                    continue;
                for (int c = col; c < n; ++c)
                    A[r * n + c] -= f * A[col * n + c];
                b[r] -= f * b[col];
            }
        }
        for (int i = 0; i < n; ++i)
            x[i] = b[i];
        return true;
    }

    /**
     * @brief Inverts a 3x3 matrix with the adjugate formula.
     *
     * @param a    row-major matrix to invert
     * @param inv  inverse of a, not normalized to inv[8] = 1 (written only on success)
     * @return     false if |det(a)| < 1e-12
     */
    PAN_HD inline bool invert3x3_hd(const double *a, double *inv)
    {
        const double c00 = a[4] * a[8] - a[5] * a[7];
        const double c01 = a[2] * a[7] - a[1] * a[8];
        const double c02 = a[1] * a[5] - a[2] * a[4];
        const double c10 = a[5] * a[6] - a[3] * a[8];
        const double c11 = a[0] * a[8] - a[2] * a[6];
        const double c12 = a[2] * a[3] - a[0] * a[5];
        const double c20 = a[3] * a[7] - a[4] * a[6];
        const double c21 = a[1] * a[6] - a[0] * a[7];
        const double c22 = a[0] * a[4] - a[1] * a[3];
        const double det = a[0] * c00 + a[1] * c10 + a[2] * c20;
        if (fabs(det) < 1.0e-12)
            return false;
        const double s = 1.0 / det;
        inv[0] = c00 * s;
        inv[1] = c01 * s;
        inv[2] = c02 * s;
        inv[3] = c10 * s;
        inv[4] = c11 * s;
        inv[5] = c12 * s;
        inv[6] = c20 * s;
        inv[7] = c21 * s;
        inv[8] = c22 * s;
        return true;
    }

    /**
     * @brief Maps (x, y) through H in homogeneous coordinates: (xo, yo) = (H [x y 1]^T) / w.
     *
     * @param h   row-major homography
     * @param x   input x coordinate
     * @param y   input y coordinate
     * @param xo  mapped x coordinate
     * @param yo  mapped y coordinate
     * @return    false if the point is sent to infinity (w close to 0) or the result is not finite
     */
    PAN_HD inline bool apply_h_hd(const double *h, double x, double y, double &xo, double &yo)
    {
        const double z = h[6] * x + h[7] * y + h[8];
        if (fabs(z) < 1.0e-12)
            return false;
        xo = (h[0] * x + h[1] * y + h[2]) / z;
        yo = (h[3] * x + h[4] * y + h[5]) / z;
        return hd_finite(xo) && hd_finite(yo);
    }

    /**
     * @brief Computes the homography from exactly 4 correspondences src -> dst (minimal DLT).
     *
     * Each correspondence gives two linear equations in h1..h8 (h9 is fixed to 1).
     * The 8x8 system is solved directly, without normal equations, so the
     * conditioning stays reasonable at 4K pixel coordinates.
     *
     * @param src  the 4 source points as {x, y}
     * @param dst  the 4 destination points as {x, y}
     * @param h    homography mapping src to dst, with h[8] = 1 (written only on success)
     * @return     false if the system is singular (degenerate sample)
     */
    PAN_HD inline bool solve_dlt_4pt_hd(const double src[4][2], const double dst[4][2], double *h)
    {
        double A[64], b[8], x[8];
        for (int i = 0; i < 4; ++i)
        {
            const double sx = src[i][0], sy = src[i][1];
            const double u = dst[i][0], v = dst[i][1];
            const double r1[8] = {sx, sy, 1.0, 0.0, 0.0, 0.0, -u * sx, -u * sy};
            const double r2[8] = {0.0, 0.0, 0.0, sx, sy, 1.0, -v * sx, -v * sy};
            for (int c = 0; c < 8; ++c)
            {
                A[(2 * i) * 8 + c] = r1[c];
                A[(2 * i + 1) * 8 + c] = r2[c];
            }
            b[2 * i] = u;
            b[2 * i + 1] = v;
        }
        if (!solve_linear_hd(A, b, x, 8))
            return false;
        for (int i = 0; i < 8; ++i)
            h[i] = x[i];
        h[8] = 1.0;
        return true;
    }

    /**
     * @brief Checks whether any three of the 4 points are (nearly) collinear, i.e. twice the
     *        triangle area is below 10 px^2. Such a sample cannot define a homography.
     *
     * @param pts  the 4 points as {x, y}, in pixels
     * @return     true if the sample is degenerate
     */
    PAN_HD inline bool is_degenerate4_hd(const double pts[4][2])
    {
        constexpr double MIN_AREA2 = 10.0; // twice the triangle area, in px^2
        for (int a = 0; a < 4; ++a)
            for (int b = a + 1; b < 4; ++b)
                for (int c = b + 1; c < 4; ++c)
                {
                    const double area2 = (pts[b][0] - pts[a][0]) * (pts[c][1] - pts[a][1]) -
                                         (pts[b][1] - pts[a][1]) * (pts[c][0] - pts[a][0]);
                    if (fabs(area2) < MIN_AREA2)
                        return true;
                }
        return false;
    }

    /**
     * @brief Computes the Hartley normalization of a point set: centroid to the origin, mean
     *        distance sqrt(2).
     *
     * @param pts  n interleaved x, y points
     * @param n    number of points
     * @param T    the 3x3 row-major normalizing transform
     * @param sc   scale of the transform
     * @param cx   x of the centroid
     * @param cy   y of the centroid
     */
    PAN_HD inline void hartley_normalize_hd(const double *pts, int n, double *T, double &sc, double &cx, double &cy)
    {
        cx = 0.0;
        cy = 0.0;
        for (int i = 0; i < n; ++i)
        {
            cx += pts[2 * i];
            cy += pts[2 * i + 1];
        }
        cx /= n;
        cy /= n;
        double mean = 0.0;
        for (int i = 0; i < n; ++i)
            mean += hypot(pts[2 * i] - cx, pts[2 * i + 1] - cy);
        mean /= n;
        sc = mean > 1.0e-12 ? sqrt(2.0) / mean : 1.0;
        T[0] = sc;
        T[1] = 0.0;
        T[2] = -sc * cx;
        T[3] = 0.0;
        T[4] = sc;
        T[5] = -sc * cy;
        T[6] = 0.0;
        T[7] = 0.0;
        T[8] = 1.0;
    }

    /**
     * @brief Computes the least-squares homography from n >= 4 correspondences (normalized DLT).
     *
     * Both point sets are first normalized (Hartley). Each correspondence adds two rows
     * to the system A h = 0, accumulated in order into A^T A (9x9); h is the eigenvector
     * with the smallest eigenvalue, found with the Jacobi eigenvalue method. The result is
     * denormalized (H = Td^-1 Hn Ts) and scaled so that h9 = 1.
     *
     * @param src_xy  n interleaved x, y source points (B)
     * @param dst_xy  n interleaved x, y destination points (A)
     * @param n       number of correspondences
     * @param h       fitted homography, with h[8] = 1 (written only on success)
     * @return        false with fewer than 4 points, without convergence, or if h9 is close to 0
     */
    PAN_HD inline bool refit_dlt_hd(const double *src_xy, const double *dst_xy, int n, double *h)
    {
        if (n < 4)
            return false;

        double Ts[9], Td[9], ss, sx, sy, ds, dx, dy;
        hartley_normalize_hd(src_xy, n, Ts, ss, sx, sy);
        hartley_normalize_hd(dst_xy, n, Td, ds, dx, dy);

        // Accumulate A^T A from the two DLT rows of each correspondence.
        double ata[81] = {};
        for (int i = 0; i < n; ++i)
        {
            const double x = ss * (src_xy[2 * i] - sx);
            const double y = ss * (src_xy[2 * i + 1] - sy);
            const double u = ds * (dst_xy[2 * i] - dx);
            const double v = ds * (dst_xy[2 * i + 1] - dy);
            const double r1[9] = {-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u};
            const double r2[9] = {0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v};
            for (int a = 0; a < 9; ++a)
                for (int b = 0; b < 9; ++b)
                    ata[a * 9 + b] += r1[a] * r1[b] + r2[a] * r2[b];
        }

        // Jacobi iteration: rotate away the largest off-diagonal entry; eigvec accumulates the rotations.
        double eigvec[81] = {};
        for (int i = 0; i < 9; ++i)
            eigvec[i * 9 + i] = 1.0;
        // Convergence tolerance is relative to the matrix scale (A^T A grows with
        // n). A 9x9 matrix typically needs 3-6 sweeps of 36 rotations, so the
        // cap is generous; a hard cap of 80 used to stop before convergence.
        double frob = 0.0;
        for (int i = 0; i < 81; ++i)
            frob += ata[i] * ata[i];
        const double tol = 1.0e-15 * sqrt(frob);
        constexpr int MAX_ROTATIONS = 36 * 50;
        bool converged = false;
        for (int iter = 0; iter < MAX_ROTATIONS; ++iter)
        {
            int p = 0, q = 1;
            double best = fabs(ata[q]);
            for (int r = 0; r < 9; ++r)
                for (int c = r + 1; c < 9; ++c)
                {
                    const double v = fabs(ata[r * 9 + c]);
                    if (v > best)
                    {
                        best = v;
                        p = r;
                        q = c;
                    }
                }
            if (best <= tol)
            {
                converged = true;
                break;
            }
            const double app = ata[p * 9 + p];
            const double aqq = ata[q * 9 + q];
            const double apq = ata[p * 9 + q];
            const double phi = 0.5 * atan2(2.0 * apq, aqq - app);
            const double c = cos(phi);
            const double s = sin(phi);
            for (int k = 0; k < 9; ++k)
            {
                const double akp = ata[k * 9 + p];
                const double akq = ata[k * 9 + q];
                ata[k * 9 + p] = c * akp - s * akq;
                ata[k * 9 + q] = s * akp + c * akq;
            }
            for (int k = 0; k < 9; ++k)
            {
                const double apk = ata[p * 9 + k];
                const double aqk = ata[q * 9 + k];
                ata[p * 9 + k] = c * apk - s * aqk;
                ata[q * 9 + k] = s * apk + c * aqk;
            }
            ata[p * 9 + q] = ata[q * 9 + p] = 0.0;
            for (int k = 0; k < 9; ++k)
            {
                const double vkp = eigvec[k * 9 + p];
                const double vkq = eigvec[k * 9 + q];
                eigvec[k * 9 + p] = c * vkp - s * vkq;
                eigvec[k * 9 + q] = s * vkp + c * vkq;
            }
        }
        if (!converged)
            return false;
        // The eigenvector of the smallest eigenvalue is the normalized homography.
        int col = 0;
        for (int i = 1; i < 9; ++i)
            if (ata[i * 9 + i] < ata[col * 9 + col])
                col = i;
        double Hn[9];
        for (int i = 0; i < 9; ++i)
            Hn[i] = eigvec[i * 9 + col];

        // Undo the normalization: H = Td^-1 * Hn * Ts, then scale so h9 = 1.
        double invTd[9];
        if (!invert3x3_hd(Td, invTd))
            return false;
        double tmp[9] = {};
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                for (int k = 0; k < 3; ++k)
                    tmp[r * 3 + c] += invTd[r * 3 + k] * Hn[k * 3 + c];
        double denorm[9] = {};
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                for (int k = 0; k < 3; ++k)
                    denorm[r * 3 + c] += tmp[r * 3 + k] * Ts[k * 3 + c];
        if (fabs(denorm[8]) < 1.0e-12)
            return false;
        const double scale = 1.0 / denorm[8];
        for (int i = 0; i < 9; ++i)
            h[i] = denorm[i] * scale;
        return true;
    }

    /**
     * @brief Samples the RGB color at (x, y) with bilinear interpolation.
     *
     * @param data  interleaved 8-bit pixels with at least 3 channels
     * @param w     image width in pixels
     * @param h     image height in pixels
     * @param ch    number of channels
     * @param x     column, may be fractional
     * @param y     row, may be fractional
     * @param rgb   interpolated color (written only on success)
     * @return      false if the point is outside the image
     */
    PAN_HD inline bool bilinear_hd(const uint8_t *data, int w, int h, int ch, double x, double y, double *rgb)
    {
        if (x < 0.0 || y < 0.0 || x > w - 1.0 || y > h - 1.0)
            return false;
        const int x0 = static_cast<int>(floor(x));
        const int y0 = static_cast<int>(floor(y));
        const int x1 = x0 + 1 < w - 1 ? x0 + 1 : w - 1;
        const int y1 = y0 + 1 < h - 1 ? y0 + 1 : h - 1;
        const double tx = x - x0;
        const double ty = y - y0;
        for (int c = 0; c < 3; ++c)
        {
            const double v00 = data[static_cast<size_t>(idx(x0, y0, w)) * ch + c];
            const double v10 = data[static_cast<size_t>(idx(x1, y0, w)) * ch + c];
            const double v01 = data[static_cast<size_t>(idx(x0, y1, w)) * ch + c];
            const double v11 = data[static_cast<size_t>(idx(x1, y1, w)) * ch + c];
            rgb[c] = (1.0 - tx) * (1.0 - ty) * v00 + tx * (1.0 - ty) * v10 + (1.0 - tx) * ty * v01 + tx * ty * v11;
        }
        return true;
    }

    /**
     * @brief Computes the feathering weight of a point from its distance to the nearest image border.
     *
     * @param x  column inside the image
     * @param y  row inside the image
     * @param w  image width in pixels
     * @param h  image height in pixels
     * @return   floor of the distance in pixels, plus 1 (at least 1)
     */
    PAN_HD inline int border_weight_hd(double x, double y, int w, int h)
    {
        const double dx = x < w - 1.0 - x ? x : w - 1.0 - x;
        const double dy = y < h - 1.0 - y ? y : h - 1.0 - y;
        const int d = static_cast<int>(floor(dx < dy ? dx : dy));
        return d + 1 > 1 ? d + 1 : 1;
    }

    // ---- float versions of the warp sampling (V2 warp_f32 and later). V0 and V1 keep the
    // ---- double functions above; these give a slightly different panorama (docs/PLAN_V2.md D1).

    /**
     * @brief Checks that a float is neither infinite nor NaN, without converting it to double.
     *
     * @param v  value to check
     * @return   true if v is finite
     */
    PAN_HD inline bool hd_finite_f(float v)
    {
        return v - v == 0.0f;
    }

    /**
     * @brief Float version of apply_h_hd: (xo, yo) = (H [x y 1]^T) / w, every operation in float.
     *
     * @param h   row-major homography, as 9 floats
     * @param x   input x coordinate
     * @param y   input y coordinate
     * @param xo  mapped x coordinate
     * @param yo  mapped y coordinate
     * @return    false if the point is sent to infinity (|w| < 1e-12) or the result is not finite
     */
    PAN_HD inline bool apply_h_f(const float *h, float x, float y, float &xo, float &yo)
    {
        const float z = h[6] * x + h[7] * y + h[8];
        if (fabsf(z) < 1.0e-12f)
            return false;
        xo = (h[0] * x + h[1] * y + h[2]) / z;
        yo = (h[3] * x + h[4] * y + h[5]) / z;
        return hd_finite_f(xo) && hd_finite_f(yo);
    }

    /**
     * @brief Float version of bilinear_hd, with the same inside test, the same clamped right and
     *        bottom neighbours and the same weight order.
     *
     * @param data  interleaved 8-bit pixels with at least 3 channels
     * @param w     image width in pixels
     * @param h     image height in pixels
     * @param ch    number of channels
     * @param x     column, may be fractional
     * @param y     row, may be fractional
     * @param rgb   interpolated color (written only on success)
     * @return      false if the point is outside [0, w-1] x [0, h-1]
     */
    PAN_HD inline bool bilinear_f(const uint8_t *data, int w, int h, int ch, float x, float y, float *rgb)
    {
        if (x < 0.0f || y < 0.0f || x > w - 1.0f || y > h - 1.0f)
            return false;
        const int x0 = static_cast<int>(floorf(x));
        const int y0 = static_cast<int>(floorf(y));
        const int x1 = x0 + 1 < w - 1 ? x0 + 1 : w - 1;
        const int y1 = y0 + 1 < h - 1 ? y0 + 1 : h - 1;
        const float tx = x - x0;
        const float ty = y - y0;
        for (int c = 0; c < 3; ++c)
        {
            const float v00 = data[static_cast<size_t>(idx(x0, y0, w)) * ch + c];
            const float v10 = data[static_cast<size_t>(idx(x1, y0, w)) * ch + c];
            const float v01 = data[static_cast<size_t>(idx(x0, y1, w)) * ch + c];
            const float v11 = data[static_cast<size_t>(idx(x1, y1, w)) * ch + c];
            rgb[c] = (1.0f - tx) * (1.0f - ty) * v00 + tx * (1.0f - ty) * v10 + (1.0f - tx) * ty * v01 + tx * ty * v11;
        }
        return true;
    }

    /**
     * @brief Float version of border_weight_hd.
     *
     * @param x  column inside the image
     * @param y  row inside the image
     * @param w  image width in pixels
     * @param h  image height in pixels
     * @return   floor of the distance to the nearest border in pixels, plus 1 (at least 1)
     */
    PAN_HD inline int border_weight_f(float x, float y, int w, int h)
    {
        const float dx = x < w - 1.0f - x ? x : w - 1.0f - x;
        const float dy = y < h - 1.0f - y ? y : h - 1.0f - y;
        const int d = static_cast<int>(floorf(dx < dy ? dx : dy));
        return d + 1 > 1 ? d + 1 : 1;
    }

    /**
     * @brief V0's inlier test on one match given as doubles: squared reprojection error of
     *        H (bx, by) against (ax, ay) below thresh2. Used by the RANSAC kernels of V2 and V3
     *        and by the host refit of refit_fast.
     *
     * @param h        row-major homography, B to A coordinates
     * @param bx       x of the point in B
     * @param by       y of the point in B
     * @param ax       x of the point in A
     * @param ay       y of the point in A
     * @param thresh2  squared reprojection threshold in px^2
     * @return         true for an inlier; false if the point goes to infinity
     */
    PAN_HD inline bool is_inlier_pt(const double *h, double bx, double by, double ax, double ay, double thresh2)
    {
        double x, y;
        if (!apply_h_hd(h, bx, by, x, y))
            return false;
        const double dx = x - ax;
        const double dy = y - ay;
        return dx * dx + dy * dy < thresh2;
    }

} // namespace pan
