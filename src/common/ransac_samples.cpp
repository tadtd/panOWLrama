#include "ransac_samples.h"

#include <algorithm>

namespace pan
{
    Rng::Rng(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}

    uint32_t Rng::next_u32()
    {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return static_cast<uint32_t>((z ^ (z >> 31)) >> 32);
    }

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
