/**
 * @file homography_math.cpp
 * @brief Homography math shared by every version: 4-point DLT, normalized DLT refit,
 *        3x3 inverse, point mapping, output canvas and corner error.
 *
 * Authors: Đỗ Tiến Đạt (23120119)
 * References:
 *   - R. Hartley and A. Zisserman, "Multiple View Geometry in Computer Vision", 2nd ed., Cambridge University Press, 2004.
 *   - R. Hartley, "In Defense of the Eight-Point Algorithm", IEEE TPAMI 19(6), 1997 (point normalization).
 *   - G. H. Golub and C. F. Van Loan, "Matrix Computations", Johns Hopkins University Press (Jacobi eigenvalue method).
 */

#include "homography_math.h"
#include "params.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace pan
{
    namespace
    {
        /**
         * @brief Solves the n x n system A x = b by Gauss-Jordan elimination with partial pivoting.
         *
         * @param A  row-major n x n matrix (overwritten)
         * @param b  right-hand side of length n (overwritten)
         * @param x  solution of length n (written only on success)
         * @param n  size of the system
         * @return   false if A is (nearly) singular: a pivot is below 1e-12 in magnitude
         */
        bool solve_linear(double *A, double *b, double *x, int n)
        {
            for (int col = 0; col < n; ++col)
            {
                int pivot = col;
                double best = std::abs(A[col * n + col]);
                for (int r = col + 1; r < n; ++r)
                {
                    const double v = std::abs(A[r * n + col]);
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
                        std::swap(A[col * n + c], A[pivot * n + c]);
                    std::swap(b[col], b[pivot]);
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
                    if (std::abs(f) < 1.0e-20)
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

    } // namespace

    /**
     * @brief Inverts a 3x3 matrix with the adjugate formula.
     *
     * @param H    matrix to invert
     * @param inv  inverse of H, not normalized to h[8] = 1 (written only on success)
     * @return     false if |det(H)| < 1e-12
     */
    bool invert3x3(const Homog &H, Homog &inv)
    {
        const double *a = H.h;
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
        if (std::abs(det) < 1.0e-12)
            return false;
        const double s = 1.0 / det;
        inv.h[0] = c00 * s;
        inv.h[1] = c01 * s;
        inv.h[2] = c02 * s;
        inv.h[3] = c10 * s;
        inv.h[4] = c11 * s;
        inv.h[5] = c12 * s;
        inv.h[6] = c20 * s;
        inv.h[7] = c21 * s;
        inv.h[8] = c22 * s;
        return true;
    }

    /**
     * @brief Maps (x, y) through H in homogeneous coordinates: (xo, yo) = (H [x y 1]^T) / w.
     *
     * @param H   homography to apply
     * @param x   input x coordinate
     * @param y   input y coordinate
     * @param xo  mapped x coordinate
     * @param yo  mapped y coordinate
     * @return    false if the point is sent to infinity (w close to 0) or the result is not finite
     */
    bool apply_h(const Homog &H, double x, double y, double &xo, double &yo)
    {
        const double z = H.h[6] * x + H.h[7] * y + H.h[8];
        if (std::abs(z) < 1.0e-12)
            return false;
        xo = (H.h[0] * x + H.h[1] * y + H.h[2]) / z;
        yo = (H.h[3] * x + H.h[4] * y + H.h[5]) / z;
        return std::isfinite(xo) && std::isfinite(yo);
    }

    /**
     * @brief Homography from exactly 4 correspondences src -> dst (minimal DLT).
     *
     * Each correspondence gives two linear equations in h1..h8 (h9 is fixed to 1).
     * The 8x8 system is solved directly, without normal equations, so the
     * conditioning stays reasonable at 4K pixel coordinates.
     *
     * @param src  the 4 source points as {x, y}
     * @param dst  the 4 destination points as {x, y}
     * @param H    homography mapping src to dst, with h[8] = 1 (written only on success)
     * @return     false if the system is singular (degenerate sample)
     */
    bool solve_dlt_4pt(const double src[4][2], const double dst[4][2], Homog &H)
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
        if (!solve_linear(A, b, x, 8))
            return false;
        for (int i = 0; i < 8; ++i)
            H.h[i] = x[i];
        H.h[8] = 1.0;
        return true;
    }

    /**
     * @brief Checks whether any three of the 4 points are (nearly) collinear, i.e. twice the
     *        triangle area is below 10 px^2. Such a sample cannot define a homography.
     *
     * @param pts  the 4 points as {x, y}, in pixels
     * @return     true if the sample is degenerate
     */
    bool is_degenerate4(const double pts[4][2])
    {
        constexpr double MIN_AREA2 = 10.0; // twice the triangle area, in px^2
        for (int a = 0; a < 4; ++a)
            for (int b = a + 1; b < 4; ++b)
                for (int c = b + 1; c < 4; ++c)
                {
                    const double area2 = (pts[b][0] - pts[a][0]) * (pts[c][1] - pts[a][1]) -
                                         (pts[b][1] - pts[a][1]) * (pts[c][0] - pts[a][0]);
                    if (std::abs(area2) < MIN_AREA2)
                        return true;
                }
        return false;
    }

    /**
     * @brief Least-squares homography from n >= 4 correspondences (normalized DLT).
     *
     * Both point sets are first normalized (Hartley): moved to their centroid and
     * scaled so the mean distance to it is sqrt(2). Each correspondence adds two rows
     * to the system A h = 0; h is the eigenvector of A^T A (9x9) with the smallest
     * eigenvalue, found with the Jacobi eigenvalue method. The result is denormalized
     * (H = Td^-1 Hn Ts) and scaled so that h9 = 1.
     *
     * @param src_xy  interleaved x, y of the source points (B)
     * @param dst_xy  interleaved x, y of the destination points (A)
     * @param H       fitted homography, with h[8] = 1 (written only on success)
     * @return        false with fewer than 4 points, mismatched input sizes, without
     *                convergence, or if h9 is close to 0
     */
    bool refit_dlt_normalized(const std::vector<double> &src_xy,
                              const std::vector<double> &dst_xy,
                              Homog &H)
    {
        const int n = static_cast<int>(src_xy.size() / 2);
        if (n < 4 || dst_xy.size() != src_xy.size())
            return false;

        // Hartley normalization: centroid to the origin, mean distance sqrt(2). T is the 3x3 transform.
        auto normalize = [n](const std::vector<double> &pts, std::vector<double> &norm, double T[9])
        {
            double cx = 0.0, cy = 0.0;
            for (int i = 0; i < n; ++i)
            {
                cx += pts[2 * i];
                cy += pts[2 * i + 1];
            }
            cx /= n;
            cy /= n;
            double mean = 0.0;
            for (int i = 0; i < n; ++i)
                mean += std::hypot(pts[2 * i] - cx, pts[2 * i + 1] - cy);
            mean /= n;
            const double sc = mean > 1.0e-12 ? std::sqrt(2.0) / mean : 1.0;
            T[0] = sc;
            T[1] = 0.0;
            T[2] = -sc * cx;
            T[3] = 0.0;
            T[4] = sc;
            T[5] = -sc * cy;
            T[6] = 0.0;
            T[7] = 0.0;
            T[8] = 1.0;
            norm.resize(static_cast<size_t>(n) * 2);
            for (int i = 0; i < n; ++i)
            {
                norm[2 * i] = sc * (pts[2 * i] - cx);
                norm[2 * i + 1] = sc * (pts[2 * i + 1] - cy);
            }
        };

        std::vector<double> src, dst;
        double Ts[9], Td[9];
        normalize(src_xy, src, Ts);
        normalize(dst_xy, dst, Td);

        // Accumulate A^T A from the two DLT rows of each correspondence.
        double ata[81] = {};
        for (int i = 0; i < n; ++i)
        {
            const double x = src[2 * i];
            const double y = src[2 * i + 1];
            const double u = dst[2 * i];
            const double v = dst[2 * i + 1];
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
        const double tol = 1.0e-15 * std::sqrt(frob);
        constexpr int MAX_ROTATIONS = 36 * 50;
        bool converged = false;
        for (int iter = 0; iter < MAX_ROTATIONS; ++iter)
        {
            int p = 0, q = 1;
            double best = std::abs(ata[q]);
            for (int r = 0; r < 9; ++r)
                for (int c = r + 1; c < 9; ++c)
                {
                    const double v = std::abs(ata[r * 9 + c]);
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
            const double phi = 0.5 * std::atan2(2.0 * apq, aqq - app);
            const double c = std::cos(phi);
            const double s = std::sin(phi);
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
        Homog invTd;
        Homog TdHomog;
        for (int i = 0; i < 9; ++i)
            TdHomog.h[i] = Td[i];
        if (!invert3x3(TdHomog, invTd))
            return false;
        double tmp[9] = {};
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                for (int k = 0; k < 3; ++k)
                    tmp[r * 3 + c] += invTd.h[r * 3 + k] * Hn[k * 3 + c];
        double denorm[9] = {};
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                for (int k = 0; k < 3; ++k)
                    denorm[r * 3 + c] += tmp[r * 3 + k] * Ts[k * 3 + c];
        if (std::abs(denorm[8]) < 1.0e-12)
            return false;
        const double scale = 1.0 / denorm[8];
        for (int i = 0; i < 9; ++i)
            H.h[i] = denorm[i] * scale;
        return true;
    }

    /**
     * @brief Maps the 4 corners of a w x h image through H and writes them to out.
     *
     * @param H    homography to apply
     * @param w    image width in pixels
     * @param h    image height in pixels
     * @param out  mapped corners as {x, y}, clockwise from (0, 0); NaN for a corner sent to infinity
     */
    void transform_corners(const Homog &H, int w, int h, double out[4][2])
    {
        const double in[4][2] = {{0.0, 0.0}, {static_cast<double>(w - 1), 0.0}, {static_cast<double>(w - 1), static_cast<double>(h - 1)}, {0.0, static_cast<double>(h - 1)}};
        for (int i = 0; i < 4; ++i)
        {
            if (!apply_h(H, in[i][0], in[i][1], out[i][0], out[i][1]))
            {
                out[i][0] = out[i][1] = std::numeric_limits<double>::quiet_NaN();
            }
        }
    }

    /**
     * @brief Size of the output canvas that holds A and the warped B.
     *
     * Bounding box of A's rectangle and of B's corners mapped by H; (ox, oy) is where
     * A's origin lands in the canvas.
     *
     * @param H     homography mapping B coordinates to A coordinates
     * @param wa    width of A in pixels
     * @param ha    height of A in pixels
     * @param wb    width of B in pixels
     * @param hb    height of B in pixels
     * @param W     canvas width in pixels
     * @param Hout  canvas height in pixels
     * @param ox    x position of A's origin in the canvas
     * @param oy    y position of A's origin in the canvas
     * @return      false if a corner goes to infinity, the box is empty, or it exceeds
     *              params::MAX_CANVAS_PIXELS (a wrong H that would explode the canvas)
     */
    bool compute_canvas(const Homog &H, int wa, int ha, int wb, int hb,
                        int &W, int &Hout, int &ox, int &oy)
    {
        double bc[4][2];
        transform_corners(H, wb, hb, bc);
        double minx = 0.0, miny = 0.0, maxx = static_cast<double>(wa - 1), maxy = static_cast<double>(ha - 1);
        for (auto &p : bc)
        {
            if (!std::isfinite(p[0]) || !std::isfinite(p[1]))
                return false;
            minx = std::min(minx, p[0]);
            miny = std::min(miny, p[1]);
            maxx = std::max(maxx, p[0]);
            maxy = std::max(maxy, p[1]);
        }
        const int ix0 = static_cast<int>(std::floor(minx));
        const int iy0 = static_cast<int>(std::floor(miny));
        const int ix1 = static_cast<int>(std::ceil(maxx));
        const int iy1 = static_cast<int>(std::ceil(maxy));
        W = ix1 - ix0 + 1;
        Hout = iy1 - iy0 + 1;
        ox = -ix0;
        oy = -iy0;
        if (W <= 0 || Hout <= 0)
            return false;
        return static_cast<long long>(W) * Hout <= params::MAX_CANVAS_PIXELS;
    }

    /**
     * @brief Largest distance, over the 4 corners of a w x h image, between the points mapped
     *        by A and by B. Used to compare an estimated H with the ground truth or another version.
     *
     * @param A  first homography
     * @param B  second homography
     * @param w  image width in pixels
     * @param h  image height in pixels
     * @return   largest corner distance in pixels; infinity if either H sends a corner to infinity
     */
    double corner_error(const Homog &A, const Homog &B, int w, int h)
    {
        const double p[4][2] = {{0.0, 0.0}, {static_cast<double>(w - 1), 0.0}, {static_cast<double>(w - 1), static_cast<double>(h - 1)}, {0.0, static_cast<double>(h - 1)}};
        double err = 0.0;
        for (auto &q : p)
        {
            double ax, ay, bx, by;
            if (!apply_h(A, q[0], q[1], ax, ay) || !apply_h(B, q[0], q[1], bx, by))
                return std::numeric_limits<double>::infinity();
            err = std::max(err, std::hypot(ax - bx, ay - by));
        }
        return err;
    }

} // namespace pan
