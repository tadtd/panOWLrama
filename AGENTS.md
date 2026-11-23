# AGENTS.md

Rules for coding agents working in this repository.

panOWLrama is a panorama stitcher for a parallel programming course. It turns two input images into one panorama through these stages: preprocess, keypoints, describe, match, RANSAC, warp and blend. V0 (`src/v0_sequential/`) is the sequential C++ version. It is both the **correctness reference** and the **speedup baseline** for every later GPU version, so reproducibility matters as much as the output.

## Commands

```sh
make                # build stitch and synth_check (g++ -O3 -std=c++17)
make test           # build and run tests/test_common
make cuda           # build stitch and synth_check with every version, plus tests/test_cuda (nvcc)
make clean          # also needed before going back from make cuda to make
./stitch <left> <right> <out> --version 0|1|2|3 [--runs N] [--debug] [--dump-dir DIR] [--no-csv] [--kernel-times FILE] [--opts all|none|NAME,...]
./synth_check dataset/processed/medium/<pair>_A.png results/synthetic [--version 0|1|2|3]
```

The development machine has no usable GPU: anything that runs GPU code (`--version 1|2|3`, `tests/test_cuda`, the notebooks) runs on Colab only.

Python tools use `uv` (`uv run tools/compare.py`). The platform is Windows with Git Bash or PowerShell, so keep the Makefile and scripts working there.

## Layout

| Path | Contents |
|---|---|
| `include/` | Public headers. `params.h` holds all tunable constants; `common.h` holds shared structs |
| `src/common/` | Code shared by every version (I/O, timing, CLI, homography math, ORB pattern, RANSAC samples) |
| `src/v0_sequential/` | V0 pipeline stages |
| `src/v1_cuda/` | V1 pipeline stages (basic CUDA). Read `PLAN_V1.md` before changing one |
| `src/v2_cuda/` | V2 pipeline stages (kernel-level optimization), each behind an `--opts` switch. Read `PLAN_V2.md` before changing one |
| `src/v3_cuda/` | V3 pipeline (pipeline-level optimization: pinned memory, streams, fewer syncs, CUB), each change behind an `--opts` switch. Must stay byte-identical to V2 best. Read `PLAN_V3.md` before changing it |
| `src/tools/`, `tools/` | C++ and Python verification and packaging tools |
| `tests/` | Unit tests: plain C++ with asserts, no framework |
| `third_party/` | Vendored `stb` headers. Never edit |
| `results/`, `dataset/processed/` | Generated output. Never edit by hand |
| `docs/` | Design and plans. Read `PLAN_V0.md` and `PREPARATION.md` before changing a stage |

## C++ documentation (required)

**Always document every core C++ function with a `/** */` block containing `@brief`, `@param` and `@return`.**

- **Core functions** are all pipeline stages, all functions in `src/common/` and version folders (including GPU kernels added later), and any helper holding algorithm logic, static or not.
- **`@param`:** one line per parameter, stating its meaning and any units, ranges or in/out role. Omit it only if the function has no parameters.
- **`@return`:** state the value and what failure looks like (for example, `false` when the determinant is near 0). Omit it only for `void` functions and say in `@brief` what is written instead.
- **Placement:** put the block on the definition in the `.cpp` file. Headers keep their short `// Documented in src/...` pointer. If a function is defined only in a header, document it there.
- **Scope:** document any function you add or change in the same edit. Don't leave a touched function with a partial block.
- **Content:** explain the behaviour and any non-obvious rule (tie-breaking, border handling, precision), not a restatement of the signature.
- **Out of scope:** trivial getters and test-case bodies don't need the full block.

```cpp
/**
 * @brief Hamming distance between two 256-bit descriptors (XOR + popcount over 8 words).
 *
 * @param a  first descriptor
 * @param b  second descriptor
 * @return number of differing bits, in [0, 256]
 */
int hamming(const Desc &a, const Desc &b);
```

Every C++ file starts with this header. Add a citation under `References` whenever you use an algorithm from a paper or other source:

```cpp
/**
 * @file match.cpp
 * @brief One line on what this file does.
 *
 * Authors: <name>
 * References:
 *   - <citation>
 */
```

## C++ style

- C++17, compiling with no warnings under `-Wall -Wextra -pedantic`.
- All project code goes in `namespace pan`. Constants go in `pan::params`.
- Allman braces. Match the indentation of the file you are editing.
- Images are flat arrays indexed through `idx()` (`y*w + x`), the same layout the GPU versions use.
- No new dependencies in the C++ pipeline. OpenCV is for optional Python cross-checks only, and stays out of timed code.

## Determinism and correctness

Every version must reproduce V0, so these rules are not optional:

- **Constants:** every tunable value lives in `params.h`, with no magic numbers in stage code. Ask before changing a parameter, because it invalidates golden outputs and timings.
- **Shared logic:** if two versions need it, it belongs in `src/common/`. Never copy it into a version folder.
- **Randomness:** use only the project's own seeded PRNG. Never `rand()` or `std::uniform_*_distribution`, whose output varies by compiler.
- **Ordering:** no unordered containers or unstable sorts in anything affecting results, and no reads of uninitialized memory.
- **Ties:** always resolve to the lowest index (NMS, top-K, matching, best RANSAC hypothesis).
- **Fixed decisions:** don't change these without asking:
  - integer ratio test
  - 30 quantized orientation bins with pre-rotated tables
  - clamped borders
  - `double` throughout RANSAC (4-point solve, hypothesis scoring and refit)
- **Failure:** check every file load and parameter and report errors clearly. Too few matches or a bad homography is a reported result, not a crash, because the challenging pair needs it for failure analysis.

## Timing

- Image loading, saving and debug output stay outside timed regions.
- Keep V0 single-threaded with no OpenMP, built with `-O3`. Don't hand-tune V0 or make it artificially slow, since either would make the reported speedups misleading.
- Keep the CSV schema stable. Later fields stay present, with value 0 for V0 (`t_kernels_total`, `t_h2d`, `t_d2h`).
- Don't present numbers from debug builds or `--debug` runs as benchmarks.

## Verification

- Run `make` and `make test` after any C++ change, and report the real result.
- If a change touches geometry (RANSAC, homography, warp), also run `synth_check` and report the corner error.
- Add or update a test in `tests/` when you change `src/common/` behaviour.
- If a change alters any stage's output, say so. Golden outputs in `results/golden/` then need regenerating.

## Git

- Use the existing commit style: `type(scope): summary` with `feat`, `fix`, `docs`, `chore` and so on.
- Commit or push only when asked.
- Don't commit build outputs (`*.exe`), submission archives (`*.zip`), or large generated files.
- Don't change the notebook or submission scripts unless the task is about them.
