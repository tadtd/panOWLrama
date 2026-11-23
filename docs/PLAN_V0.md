# V0 Implementation Plan: Sequential C++ Reference

V0 has two jobs. It is the **correctness reference** that every GPU version is checked against, and the **speedup baseline**. So it should be simple, deterministic, and reasonably fast (compiled with `-O3`, single-threaded, no OpenMP), but not hand-tuned.

## 1. Decisions to fix before coding

| Decision | Choice | Why |
|---|---|---|
| Gaussian blur | Separable, kernel 7, σ ≈ 1.2, clamp at borders | Mathematically the same as 2D, and an honest baseline (a 2D loop would inflate speedups) |
| Pixel types | RGB `uint8` in, grayscale `float` for stages 1-3 | Float matches what the GPU will use |
| Keypoint position | Integer pixel, no sub-pixel refinement | Less code and easier to reproduce on GPU |
| Orientation | Quantized to 30 bins (12° each), with 30 pre-rotated sampling patterns | Removes `sin/cos` differences between CPU and GPU, so descriptors can match bit-for-bit |
| Ratio test | Integer form `4·d1 < 3·d2` (r = 0.75) | No float comparison differences |
| Tie-breaking | Always lowest index (NMS, top-K, matching, RANSAC best) | Makes results deterministic and reproducible on GPU |
| RANSAC samples | Pre-generated with a fixed seed in shared code | All versions test the same hypotheses |
| Precision | `float` in RANSAC hypothesis scoring, `double` in final refit | Mirrors the likely GPU setup but keeps the final H accurate |
| Image I/O | `stb_image` / `stb_image_write` | No OpenCV dependency |

Put every constant in `params.h` (σ, kernel size, Harris k and window, NMS radius, K, margin, patch radius, ratio, T, threshold, seed).

## 2. Files

```
src/v0_sequential/
├── preprocess.cpp     # grayscale + separable blur
├── keypoints.cpp      # gradients, Harris, NMS, top-K
├── describe.cpp       # orientation + 256-bit descriptor
├── match.cpp          # Hamming, ratio test, cross-check
├── ransac.cpp         # DLT + RANSAC + refit
├── warp_blend.cpp     # canvas, inverse warp, feather
└── pipeline_v0.cpp    # calls stages in order, fills StageTimes
src/common/
├── ransac_samples.cpp # fixed-seed hypothesis indices (shared with GPU versions)
├── orb_pattern.cpp    # fixed 256-pair pattern + 30 pre-rotated tables (shared)
├── homography_math.cpp# 3x3 invert, apply, DLT helpers
└── image_io.cpp
```

## 3. Data structures (`common.h`)

```cpp
struct Image   { int w, h, c; std::vector<uint8_t> data; };     // RGB8
struct ImageF  { int w, h;    std::vector<float>   data; };     // gray float
struct Keypoint{ int x, y; float score; int angle_bin; };       // angle_bin in [0,30)
struct Desc    { uint32_t w[8]; };                              // 256 bits
struct Match   { int ia, ib; int dist; };
struct Homog   { double h[9]; };                                // row-major, h[8]=1
struct StageTimes { double pre, kp, desc, match, ransac, warp, total; };
```

Use flat arrays with `y*w + x` indexing. This is the layout the GPU versions will use.

## 4. Stage-by-stage plan

### Stage 1: `preprocess`
```cpp
ImageF to_gray_blur(const Image& rgb, ImageF& tmp);
```
1. Convert RGB to gray: `0.299R + 0.587G + 0.114B`.
2. Horizontal pass into `tmp`, then vertical pass into the output, with weights normalized to sum to 1 and clamped borders.
3. Allocate buffers once, outside the timed region where possible.

*Check:* blurring a single bright pixel should return the kernel itself.

### Stage 2: `keypoints`
```cpp
std::vector<Keypoint> detect(const ImageF& blurred);
```
1. Sobel gradients `Ix`, `Iy`.
2. Compute `Ix²`, `Iy²`, `IxIy`, then sum each over the Harris window to get `M`.
3. `R = det(M) − k·trace(M)²` for each pixel, with `k = 0.04`.
4. Skip pixels within the border margin (16 px), and skip responses below a small fraction of `Rmax` (e.g. 1e-4 of the maximum).
5. NMS: keep a pixel only if it is the strict maximum in its neighborhood. On ties, compare `(score, then lower y*w+x)` so the result is deterministic.
6. Top-K: sort candidates by score descending (ties by index) and keep K = 2000. Use `std::partial_sort` or `nth_element` plus a sort.

*Check:* on a synthetic checkerboard, detections should land on the square corners. Draw crosses on the image to inspect real photos.

### Stage 3: `describe`
```cpp
void describe(const ImageF& blurred, std::vector<Keypoint>& kps, std::vector<Desc>& out);
```
1. For each keypoint, compute moments `m10`, `m01` over a circular patch (radius 15, inside the margin).
2. `θ = atan2(m01, m10)`, then quantize to one of 30 bins and store `angle_bin`.
3. Read the 256 pairs from the pre-rotated table for that bin, round the sample offsets to integers, compare the intensities, and set the bits.
4. Generate the pattern once (fixed-seed Gaussian pairs clipped to a radius ≈ 13 so rotation stays inside the margin). It lives in shared code so GPU versions use the same table.

*Check:* the descriptor of a keypoint compared with itself has distance 0. Describing a 90°-rotated copy of an image should give small distances to the originals.

### Stage 4: `match`
```cpp
std::vector<Match> match(const std::vector<Desc>& A, const std::vector<Desc>& B);
```
1. For each `a` in A, scan all B and track best and second-best distance (`__builtin_popcount` over 8 words). Ties go to the lower index.
2. Ratio test in integers: accept if `4·d1 < 3·d2`.
3. Cross-check: for the accepted B index, its own best match in A must be `a`. Compute the B→A best in a second pass (or from the same distance computations) and compare.
4. Output the surviving matches.

*Check:* matching an image's descriptors against themselves should give N matches, all with distance 0 (the ratio test would fail on exact duplicates, so test the Hamming part separately).

### Stage 5: `ransac`
```cpp
Homog estimate_homography(const std::vector<Keypoint>& ka, const std::vector<Keypoint>& kb,
                          const std::vector<Match>& m, const SampleSet& samples, int& n_inliers);
```
1. If fewer than 4 matches survive, report failure and stop (do not crash).
2. For each pre-generated sample of 4 matches:
   - reject near-collinear triples (small triangle area test);
   - build the 8×8 system with `h9 = 1` and solve by Gaussian elimination with partial pivoting;
   - count matches with squared reprojection error `< 9` (3 px);
   - keep the hypothesis with the most inliers (ties: lowest hypothesis index).
3. **Refit:** collect inliers of the best H, apply Hartley normalization, build the DLT matrix, find the eigenvector of `AᵀA` with the smallest eigenvalue using a small Jacobi eigen-solver for a 9×9 symmetric matrix (about 40 lines), denormalize, and scale so `h9 = 1`.
4. Return H and the inlier count.

*Check (important):* generate synthetic matches with a known H, add 30% random outliers, and confirm the recovered H is within a fraction of a pixel on the image corners.

### Stage 6: `warp_blend`
```cpp
Image warp_blend(const Image& A, const Image& B, const Homog& H);
```
1. Map B's four corners through H, take the bounding box with A's rectangle, and derive the output size and offset `(ox, oy)`. Sanity-check the size (reject absurd canvases from a bad H).
2. Compute `H⁻¹` with the closed-form 3×3 inverse.
3. For each output pixel `(x, y)`:
   - A sample: `(x − ox, y − oy)` if it falls inside A.
   - B sample: apply `H⁻¹` to `(x − ox, y − oy)`, divide by the third coordinate, and read B with bilinear interpolation if it falls inside B.
   - Weight each by the distance to its own image border, `min(x, w−1−x, y, h−1−y) + 1`.
   - Both valid: `(wA·A + wB·B) / (wA + wB)`. One valid: copy it. None: black.
4. Write RGB output as `uint8`.

*Check:* stitch an image with a copy of itself shifted by a known amount, and the result should look seamless.

## 5. Pipeline and timing (`pipeline_v0.cpp`, `main.cpp`)

- One function `run_v0(const Image& A, const Image& B, Image& out, StageTimes& t)` that calls the stages in order, with `std::chrono::high_resolution_clock` around each stage.
- Images A and B go through stages 1-3 independently, and their times are summed per stage.
- `main.cpp`: load images (not timed), do one warm-up run, then loop `--runs N` times (default 5), and report the mean per stage plus the end-to-end time. Print one CSV row per run using the shared schema.
- Image loading and saving are excluded from timing, as the spec requires.

## 6. Debug and verification tooling

- A `--debug` flag that writes (outside the timed region): keypoint overlays, a side-by-side image with match lines (colored by inlier/outlier), and the printed counts: keypoints per image, matches after ratio test, after cross-check, inliers, and H.
- **Golden outputs:** have V0 dump keypoints, descriptors, matches, H, and the panorama to `results/golden/<pair>_<size>/`. The GPU versions and `compare.py` read these. Stage-by-stage dumps make it possible to find which GPU stage diverges first.
- **Synthetic end-to-end test:** take one photo, warp a copy with a known homography, run V0 on the pair, and check the recovered H against ground truth (corner error under about 1 px).
- Optional cross-check against OpenCV (`cv2.ORB_create`, `findHomography`) in Python, for sanity only. Cite it if you mention it, and keep it out of the timed code.

## 7. Implementation order

| Step | Task | Done when |
|---|---|---|
| 1 | I/O, structs, `params.h`, timing harness, CLI | `./stitch` loads and saves an image with timing printed |
| 2 | Stage 1 | Blur impulse test passes |
| 3 | Stage 2 | Keypoints land on checkerboard corners; overlays look sensible |
| 4 | Stage 3 | Self-distance 0; rotation test gives small distances |
| 5 | Stage 4 | Match overlay shows mostly parallel, consistent lines |
| 6 | Stage 5 | Synthetic H test passes; real pair gives high inlier ratio |
| 7 | Stage 6 | Real panorama looks aligned |
| 8 | Run all three resolutions, all pairs | Per-stage timing table produced; failure pair documented |
| 9 | Freeze `params.h`, write golden outputs | Tag the commit, since GPU versions are verified against this |

## 8. Pitfalls to watch

- **Parameters drift.** Tune on the small set, then freeze before V1 starts. Changing a parameter later means re-timing everything.
- **Non-determinism sneaking in.** Unordered containers, uninitialized memory, `rand()` instead of the seeded generator, and unstable sorts all break reproducibility.
- **Border handling mismatch.** Decide clamp vs reflect once and use it in every stage.
- **Keypoints near the border** crash descriptor reads. Enforce the margin in stage 2, not stage 3.
- **Matches few or none** on the failure pair. Handle it gracefully and report it, because it is data for the failure analysis.
- **Misleading baseline.** Compile with `-O3`, avoid debug builds, and state the compiler flags in the notebook.
- **Float vs double.** Decide where each is used now, and write it in the report so the consistency tolerances make sense.