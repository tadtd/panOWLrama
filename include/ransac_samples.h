/**
 * @file ransac_samples.h
 * @brief Deterministic PRNG and pre-generated RANSAC samples, shared by every version.
 *
 * Authors: Đỗ Tiến Đạt (23120119)
 * References:
 */

#pragma once

#include <cstdint>
#include <vector>

namespace pan
{
    // RANSAC hypotheses: sample s uses the matches idx[4 * s] .. idx[4 * s + 3].
    struct SampleSet
    {
        int n_matches = 0;
        int n_samples = 0;
        std::vector<int> idx;
    };

    // Documented in src/common/ransac_samples.cpp.
    // splitmix64 PRNG with a fixed algorithm, so the sequence is the same with every compiler.
    struct Rng
    {
        uint64_t state;
        explicit Rng(uint64_t seed);
        uint32_t next_u32();
        int uniform_int(int lo, int hi);
    };

    SampleSet generate_samples(int n_matches, int T, uint64_t seed);

} // namespace pan
