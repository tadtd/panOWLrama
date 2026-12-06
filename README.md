# panOWLrama

Two-image panorama stitching on the GPU, for CSC14120 Parallel Programming (Group 12).
One program, `stitch`, runs four versions of the same pipeline (grayscale + blur, Harris keypoints,
oriented BRIEF descriptors, Hamming matching, RANSAC homography, warp + feathering):

| Version | Name | What it is |
|---|---|---|
| V0 | Sequential | Single-threaded C++17, the correctness reference and speedup baseline |
| V1 | Basic CUDA | Every stage on the GPU, one thread per pixel, keypoint, descriptor or hypothesis |
| V2 | Kernel-level optimization | V1's pipeline with rewritten hot kernels (`warp_f32`, `ransac_warp`, `refit_fast`, `match_tiled`, `describe_warp`) |
| V3 | Pipeline-level optimization | V2's kernels with pinned memory, two CUDA streams and a split RANSAC (`pinned`, `streams`, `ransac_split`) |

**Presentation video:** https://youtu.be/BuAsuwAFyy8 (YouTube, unlisted)

**Report:** `notebooks/PanOWLrama_Final.ipynb` (runs on Google Colab, see below).

## Hardware requirements

- **V0:** any x86-64 CPU. Measured on the Colab CPU (Intel Xeon @ 2.00 GHz, 2 vCPUs).
- **V1–V3:** an NVIDIA GPU of compute capability 7.5 or newer with at least 2 GB of memory.
  Developed and measured on a **Tesla T4** (16 GB, sm_75) in Google Colab.
- **Memory:** a large (3840×2160) pair needs about 1 GB of host memory.

## Setup

- **Required:** a C++17 compiler (`g++`) and GNU `make`.
- **V1–V3:** the CUDA Toolkit (`nvcc`). The report was measured with CUDA 13.0 and g++ 13.3.
- **Libraries:** none to install. The image I/O (`stb_image`, `stb_image_write`) is vendored in `third_party/`, and Thrust/CUB come with the CUDA Toolkit.
- **Optional:** Python with [`uv`](https://docs.astral.sh/uv/) for the helper scripts in `tools/`.

## Compilation

```sh
make                      # V0 only, with g++: builds ./stitch and ./synth_check
make test                 # builds and runs the unit tests of the shared code (tests/test_common)

make clean
make -j$(nproc) cuda      # every version, with nvcc: ./stitch, ./synth_check and tests/test_cuda
./tests/test_cuda         # checks V1 against V0, every V2 switch against V1, every V3 switch against V2 best
```

Run `make clean` when switching between `make` and `make cuda`. For another GPU, set its architecture,
for example `make cuda CUDA_ARCH=sm_86`.

## Execution

```sh
./stitch <left_image> <right_image> <output_image> --version 0|1|2|3 [--runs N]
```

Image B (right) is warped into image A's (left) frame. Every call does one untimed warm-up run, then
`--runs N` timed runs (default 5). Image loading and saving are not timed.

Examples:

```sh
# V0 and V3 on the medium (1920x1080) indoor pair
./stitch dataset/processed/medium/site1_indoor_A.png dataset/processed/medium/site1_indoor_B.png results/v0.png --version 0
./stitch dataset/processed/medium/site1_indoor_A.png dataset/processed/medium/site1_indoor_B.png results/v3.png --version 3 --runs 10

# Every stage's output (keypoints, matches, H, panorama) for inspection
./stitch dataset/processed/medium/site1_indoor_A.png dataset/processed/medium/site1_indoor_B.png results/v3.png \
         --version 3 --runs 1 --debug --dump-dir results/debug/site1_indoor

# Accuracy against a known homography (synthetic B made from A)
./synth_check dataset/processed/medium/site1_indoor_A.png results/synthetic --version 3
```

Other options:

| Option | Meaning |
|---|---|
| `--opts best\|all\|none\|NAME,...` | V2/V3 optimization switches (default `best`); `-NAME` turns one off |
| `--debug`, `--dump-dir DIR` | write every stage's output to `DIR` (not for benchmarking) |
| `--kernel-times FILE` | write each kernel's time to a CSV (synchronizes after every kernel) |
| `--pair NAME`, `--size NAME` | labels written into the CSV rows |
| `--no-csv` | do not print the per-run CSV rows |

**Report notebook on Colab.** Choose a T4 GPU runtime, build `src.zip` with `uv run tools/make_src_zip.py`
and upload it to `/content`, then **Runtime → Run all**. The dataset is copied from the team's Google
Drive folder, or from an uploaded `dataset.zip`.

## Expected outputs

- **The panorama** at `<output_image>` (PNG by default; `.jpg` and `.bmp` also work).
- **One CSV row per timed run on stdout**, in milliseconds:
  `device,version,pair,size,run,t_preprocess,t_keypoints,t_describe,t_match,t_ransac,t_warp_blend,t_kernels_total,t_h2d,t_d2h,t_end_to_end`.
  For V0, `t_kernels_total`, `t_h2d` and `t_d2h` are 0.
- **On stderr:** the parameters, the enabled `--opts`, and the mean and minimum end-to-end time.
- **When stitching fails** (too few matches, or fewer than 12 RANSAC inliers), the program prints the
  reason, for example `stitching failed: ... inliers=4 (need >= 12)`, writes no panorama and exits
  with a non-zero code.
- **Typical times on a Colab T4** (end to end, mean over the three standard pairs, medium 1920×1080):
  V0 about 730 ms, V1 about 21 ms, V2 about 10 ms, V3 about 6 ms. Times vary with the GPU clock;
  the report notebook prints the exact numbers of its own session.
- **Correctness:** V1 gives the same keypoints, descriptors, matches and homography as V0. V2's
  `warp_f32` changes a handful of panorama pixels by more than one gray level (PSNR far above 48 dB).
  V3's output is byte-identical to V2's.

## Project layout

| Path | Contents |
|---|---|
| `include/` | Public headers; `params.h` holds every tunable constant |
| `src/common/` | Code shared by every version (I/O, timing, CLI, homography math, ORB pattern, RANSAC samples) |
| `src/v0_sequential/`, `src/v1_cuda/`, `src/v2_cuda/`, `src/v3_cuda/` | The pipeline stages of each version |
| `src/tools/` | `synth_check` |
| `tests/` | Unit tests (`test_common`, `test_cuda`) |
| `third_party/` | Vendored `stb` headers |
| `tools/` | Python helpers: dataset and submission packaging, OpenCV cross-check |
| `notebooks/` | The report notebook and the per-version evaluation notebooks |
| `docs/` | Design notes and per-version plans and reports |
