/**
 * @file homography_math.cpp
 * @brief Homography math shared by every version: 4-point DLT, normalized DLT refit,
 *        3x3 inverse, point mapping, output canvas and corner error.
 *
 * Authors: Đỗ Tiến Đạt
 * References:
 *   - R. Hartley and A. Zisserman, "Multiple View Geometry in Computer Vision", 2nd ed., Cambridge University Press, 2004.
 *   - R. Hartley, "In Defense of the Eight-Point Algorithm", IEEE TPAMI 19(6), 1997 (point normalization).
 *   - G. H. Golub and C. F. Van Loan, "Matrix Computations", Johns Hopkins University Press (Jacobi eigenvalue method).
 */

#include "homography_math.h"
#include "hd_math.h"
#include "params.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace pan
{
    /**
     * @brief Inverts a 3x3 matrix with the adjugate formula.
     *
     * @param H    matrix to invert
     * @param inv  inverse of H, not normalized to h[8] = 1 (written only on success)
     * @return     false if |det(H)| < 1e-12
     */
    bool invert3x3(const Homog &H, Homog &inv)
    {
        return invert3x3_hd(H.h, inv.h);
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
        return apply_h_hd(H.h, x, y, xo, yo);
    }

    /**
     * @brief Homography from exactly 4 correspondences src -> dst (minimal DLT).
     *
     * Wrapper over solve_dlt_4pt_hd(), which holds the algorithm.
     *
     * @param src  the 4 source points as {x, y}
     * @param dst  the 4 destination points as {x, y}
     * @param H    homography mapping src to dst, with h[8] = 1 (written only on success)
     * @return     false if the system is singular (degenerate sample)
     */
    bool solve_dlt_4pt(const double src[4][2], const double dst[4][2], Homog &H)
    {
        return solve_dlt_4pt_hd(src, dst, H.h);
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
        return is_degenerate4_hd(pts);
    }

    /**
     * @brief Least-squares homography from n >= 4 correspondences (normalized DLT).
     *
     * Wrapper over refit_dlt_hd(), which holds the algorithm.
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
        if (dst_xy.size() != src_xy.size())
            return false;
        return refit_dlt_hd(src_xy.data(), dst_xy.data(), static_cast<int>(src_xy.size() / 2), H.h);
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
