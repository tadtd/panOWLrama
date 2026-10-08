#include "v0_sequential.h"
#include "params.h"

#include <algorithm>
#include <limits>
#include <vector>

namespace pan
{
    int hamming(const Desc &a, const Desc &b)
    {
        int d = 0;
        for (int i = 0; i < params::DESC_WORDS; ++i)
        {
#if defined(__GNUG__)
            d += __builtin_popcount(a.w[i] ^ b.w[i]);
#else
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

    std::vector<Match> match_descriptors(const std::vector<Desc> &A, const std::vector<Desc> &B)
    {
        std::vector<Match> accepted;
        if (A.empty() || B.empty())
            return accepted;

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
