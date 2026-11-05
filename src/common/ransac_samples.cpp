/**
 * @file ransac_samples.cpp
 * @brief Deterministic PRNG (splitmix64) and pre-generated RANSAC samples.
 *
 * Authors: Đỗ Tiến Đạt (23120119)
 * References:
 *   - Code adapted from S. Vigna, splitmix64.c (2015, public domain), https://prng.di.unimi.it/splitmix64.c
 *     (same constants and shifts; we return the upper 32 bits).
 *   - G. L. Steele, D. Lea and C. H. Flood, "Fast Splittable Pseudorandom Number Generators", OOPSLA 2014.
 */

#include "ransac_samples.h"

#include <algorithm>

namespace pan
{
    /**
     * @brief Creates the generator.
     *
     * @param seed  initial state; 0 is replaced by a fixed non-zero constant
     */
    Rng::Rng(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}

    /**
     * @brief Advances the generator by one splitmix64 step.
     *
     * @return the upper 32 bits of the output
     */
    uint32_t Rng::next_u32()
    {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return static_cast<uint32_t>((z ^ (z >> 31)) >> 32);
    }

    /**
     * @brief Draws a uniform integer without modulo bias (rejection sampling).
     *
     * @param lo  lowest value, inclusive
     * @param hi  highest value, inclusive
     * @return    value in [lo, hi]; lo if hi <= lo
     */
    int Rng::uniform_int(int lo, int hi)
    {
        if (hi <= lo)
            return lo;
        const uint32_t span = static_cast<uint32_t>(hi - lo + 1);
        const uint32_t limit = UINT32_MAX - (UINT32_MAX % span);
        uint32_t x;
        do
        {
            x = next_u32();
        } while (x >= limit);
        return lo + static_cast<int>(x % span);
    }

    /**
     * @brief Pre-generates the RANSAC hypotheses: T samples of 4 distinct match indices.
     *
     * Uses our own PRNG instead of the <random> distributions, whose algorithms differ
     * between standard libraries, so every version and compiler tests exactly the same
     * samples for a given seed and number of matches.
     *
     * @param n_matches  number of matches to sample from
     * @param T          number of hypotheses
     * @param seed       PRNG seed, combined with n_matches
     * @return           idx holds n_samples * 4 indices in [0, n_matches); no samples if
     *                   n_matches < 4 or T <= 0
     */
    SampleSet generate_samples(int n_matches, int T, uint64_t seed)
    {
        SampleSet out;
        out.n_matches = n_matches;
        out.n_samples = (n_matches >= 4 && T > 0) ? T : 0;
        out.idx.reserve(static_cast<size_t>(out.n_samples) * 4);
        Rng rng(seed ^ static_cast<uint64_t>(n_matches));
        for (int s = 0; s < out.n_samples; ++s)
        {
            int q[4];
            int n = 0;
            while (n < 4)
            {
                const int v = rng.uniform_int(0, n_matches - 1);
                bool seen = false;
                for (int i = 0; i < n; ++i)
                    seen = seen || (q[i] == v);
                if (!seen)
                    q[n++] = v;
            }
            for (int v : q)
                out.idx.push_back(v);
        }
        return out;
    }

} // namespace pan
