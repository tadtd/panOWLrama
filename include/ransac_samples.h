#pragma once

#include <cstdint>
#include <vector>

namespace pan
{
    struct SampleSet
    {
        int n_matches = 0;
        int n_samples = 0;
        std::vector<int> idx;
    };

    struct Rng
    {
        uint64_t state;
        explicit Rng(uint64_t seed);
        uint32_t next_u32();
        int uniform_int(int lo, int hi);
    };

    SampleSet generate_samples(int n_matches, int T, uint64_t seed);

} // namespace pan
