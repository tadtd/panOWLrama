#include "homography_math.h"
#include "params.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace pan
{
    namespace
    {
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

        bool fit_h8(const std::vector<double> &src_xy, const std::vector<double> &dst_xy, Homog &H)
        {
            const int n = static_cast<int>(src_xy.size() / 2);
            if (n < 4 || dst_xy.size() != src_xy.size())
                return false;
            double ata[64] = {};
            double atb[8] = {};
            for (int i = 0; i < n; ++i)
            {
                const double x = src_xy[2 * i];
                const double y = src_xy[2 * i + 1];
                const double u = dst_xy[2 * i];
                const double v = dst_xy[2 * i + 1];
                const double r1[8] = {x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y};
                const double r2[8] = {0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y};
                for (int a = 0; a < 8; ++a)
                {
                    atb[a] += r1[a] * u + r2[a] * v;
                    for (int b = 0; b < 8; ++b)
                        ata[a * 8 + b] += r1[a] * r1[b] + r2[a] * r2[b];
                }
            }
            double x[8] = {};
            if (!solve_linear(ata, atb, x, 8))
                return false;
            for (int i = 0; i < 8; ++i)
                H.h[i] = x[i];
            H.h[8] = 1.0;
            return true;
        }

    } // namespace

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

    bool apply_h(const Homog &H, double x, double y, double &xo, double &yo)
    {
        const double z = H.h[6] * x + H.h[7] * y + H.h[8];
        if (std::abs(z) < 1.0e-12)
            return false;
        xo = (H.h[0] * x + H.h[1] * y + H.h[2]) / z;
        yo = (H.h[3] * x + H.h[4] * y + H.h[5]) / z;
        return std::isfinite(xo) && std::isfinite(yo);
    }

    bool solve_dlt_4pt(const double src[4][2], const double dst[4][2], Homog &H)
    {
        std::vector<double> s, d;
        s.reserve(8);
        d.reserve(8);
        for (int i = 0; i < 4; ++i)
        {
            s.push_back(src[i][0]);
            s.push_back(src[i][1]);
            d.push_back(dst[i][0]);
            d.push_back(dst[i][1]);
        }
        return fit_h8(s, d, H);
    }

    bool is_degenerate4(const double pts[4][2])
    {
        for (int a = 0; a < 4; ++a)
        {
            for (int b = a + 1; b < 4; ++b)
            {
                for (int c = b + 1; c < 4; ++c)
                {
                    const double area2 = (pts[b][0] - pts[a][0]) * (pts[c][1] - pts[a][1]) -
                                         (pts[b][1] - pts[a][1]) * (pts[c][0] - pts[a][0]);
                    if (std::abs(area2) > 1.0)
                        return false;
                }
            }
        }
        return true;
    }

    bool refit_dlt_normalized(const std::vector<double> &src_xy,
                              const std::vector<double> &dst_xy,
                              Homog &H)
    {
        const int n = static_cast<int>(src_xy.size() / 2);
        if (n < 4 || dst_xy.size() != src_xy.size())
            return false;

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

        double eigvec[81] = {};
        for (int i = 0; i < 9; ++i)
            eigvec[i * 9 + i] = 1.0;
        for (int iter = 0; iter < 80; ++iter)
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
            if (best < 1.0e-12)
                break;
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
        int col = 0;
        for (int i = 1; i < 9; ++i)
            if (ata[i * 9 + i] < ata[col * 9 + col])
                col = i;
        double Hn[9];
        for (int i = 0; i < 9; ++i)
            Hn[i] = eigvec[i * 9 + col];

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
