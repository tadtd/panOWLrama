/**
 * @file match.cpp
 * @brief Stage 4 of V0: brute-force Hamming matching with ratio test and cross-check.
 *
 * Authors: Tống Thanh Phúc (23120158)
 * References:
 *   - D. G. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints", IJCV 60(2), 2004 (ratio test).
 *   - P. Wegner, "A Technique for Counting Ones in a Binary Computer", Communications of the ACM 3(5), 1960 (portable popcount).
 */

#include "v0_sequential.h"
#include "params.h"

#include <algorithm>
#include <limits>
#include <vector>

namespace pan
{
    /**
     * @brief Hamming distance between two 256-bit descriptors (XOR + popcount over 8 words).
     *
     * @param a  first descriptor
     * @param b  second descriptor
     * @return   number of differing bits, in [0, 256]
     */
    int hamming(const Desc &a, const Desc &b)
    {
        int d = 0;
        for (int i = 0; i < params::DESC_WORDS; ++i)
        {
#if defined(__GNUG__)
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
     * @brief Matches the descriptors of A to those of B.
     *
     * For each descriptor of A, the best (d1) and second-best (d2) distances in B are
     * found by brute force. The match is kept only if
     *  - it passes the ratio test, done in integers as RATIO_DEN * d1 < RATIO_NUM * d2
     *    (d1 < 0.75 * d2), which removes ambiguous matches, and
     *  - A's descriptor is also the best match of its partner in B (cross-check).
     * Ties always go to the lower index, so the result is deterministic.
     *
     * @param A  descriptors of image A
     * @param B  descriptors of image B
     * @return   accepted matches, ordered by ia (empty if A or B is empty, or B has one descriptor)
     */
    std::vector<Match> match_descriptors(const std::vector<Desc> &A, const std::vector<Desc> &B)
    {
        std::vector<Match> accepted;
        if (A.empty() || B.empty())
            return accepted;

        // Pass 1 (B -> A): best descriptor of A for every descriptor of B, for the cross-check.
        std::vector<int> best_a_for_b(B.size(), -1);
        std::vector<int> best_dist_for_b(B.size(), std::numeric_limits<int>::max());
        for (size_t ib = 0; ib < B.size(); ++ib)
        {
            for (size_t ia = 0; ia < A.size(); ++ia)
            {
                const int d = hamming(B[ib], A[ia]);
                if (d < best_dist_for_b[ib] || (d == best_dist_for_b[ib] && static_cast<int>(ia) < best_a_for_b[ib]))
                {
                    best_dist_for_b[ib] = d;
                    best_a_for_b[ib] = static_cast<int>(ia);
                }
            }
        }

        // Pass 2 (A -> B): best and second best in B, then ratio test and cross-check.
        for (size_t ia = 0; ia < A.size(); ++ia)
        {
            int b1 = -1, b2 = -1;
            int d1 = std::numeric_limits<int>::max();
            int d2 = std::numeric_limits<int>::max();
            for (size_t ib = 0; ib < B.size(); ++ib)
            {
                const int d = hamming(A[ia], B[ib]);
                if (d < d1 || (d == d1 && static_cast<int>(ib) < b1))
                {
                    d2 = d1;
                    b2 = b1;
                    d1 = d;
                    b1 = static_cast<int>(ib);
                }
                else if (d < d2 || (d == d2 && static_cast<int>(ib) < b2))
                {
                    d2 = d;
                    b2 = static_cast<int>(ib);
                }
            }
            if (b1 < 0 || b2 < 0)
                continue;
            if (params::RATIO_DEN * d1 >= params::RATIO_NUM * d2)
                continue;
            if (best_a_for_b[b1] != static_cast<int>(ia))
                continue;
            accepted.push_back({static_cast<int>(ia), b1, d1});
        }
        return accepted;
    }

} // namespace pan
