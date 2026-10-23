# panOWLrama — Technical Report: Two-Image Panorama Stitching Method

**Scope.** This report describes the panorama stitching method implemented in the sequential reference version (V0) of panOWLrama: the algorithms, their mathematical formulation, the parameters, the design decisions behind them, how correctness is checked, and the method's known limitations. It describes the method only and does not walk through source code.

---

## 1. Overview

Given two overlapping photographs $A$ (left / reference) and $B$ (right / moving), the system produces a single panorama by estimating a planar projective transformation (a **homography**) that maps $B$'s pixel coordinates into $A$'s frame, then resampling $B$ onto a shared canvas and blending the overlap.

The pipeline is a classical feature-based stitcher built from scratch, with no OpenCV dependency:

```
            ┌───────────────┐   ┌──────────────┐   ┌──────────────┐
  A, B ───► │ 1. Preprocess │──►│ 2. Keypoints │──►│ 3. Describe  │──┐
  (RGB8)    │ gray + blur   │   │ Harris + NMS │   │ oriented BRIEF│  │
            └───────────────┘   └──────────────┘   └──────────────┘  │
                                                                     ▼
            ┌───────────────┐   ┌──────────────┐   ┌──────────────┐
 Panorama ◄─│ 6. Warp+Blend │◄──│ 5. RANSAC +  │◄──│ 4. Match     │
  (RGB8)    │ inverse map + │   │ DLT refit    │   │ Hamming,ratio│
            │ feathering    │   │ → H (B→A)    │   │ cross-check  │
            └───────────────┘   └──────────────┘   └──────────────┘
```

Stages 1–3 run independently on $A$ and $B$; stages 4–6 operate on the pair.

### 1.1 Design goals

V0 has two roles, and both shaped the design:

1. **Correctness reference.** Later GPU versions must be checked against V0. The method is therefore **fully deterministic**: there is no wall-clock randomness, every tie is broken by a fixed rule, random numbers come from a seeded generator shared by all versions, and floating-point–sensitive steps (orientation, the ratio test) are discretized so that a GPU port can reproduce them **bit for bit**.
2. **Speedup baseline.** V0 is single-threaded and compiled with `-O3`. It uses algorithmically honest choices (for example a separable rather than a naive 2D blur) so that later speedups are not inflated by a weak baseline. It is not hand-tuned with SIMD or threads.

### 1.2 Coordinate convention

- Images are stored as flat row-major arrays, with pixel $(x, y)$ at index $y \cdot w + x$.
- The estimated homography **$H$ maps a point in $B$ to the corresponding point in $A$**: $\tilde{\mathbf{p}}_A \sim H\,\tilde{\mathbf{p}}_B$. Image $A$ is the reference frame of the panorama and is never resampled.
- $H$ is a $3 \times 3$ matrix stored row-major and normalized so that $h_{33} = 1$.

---

## 2. Stage 1 — Preprocessing (Grayscale + Gaussian Blur)

### 2.1 Grayscale conversion

Each RGB8 pixel is converted to a single-channel `float` luminance with the ITU-R BT.601 weights:

$$ I = 0.299\,R + 0.587\,G + 0.114\,B $$

The rest of detection and description runs on `float` intensities in the range $[0, 255]$. Color is used again only in the final warp and blend.

### 2.2 Gaussian smoothing

The luminance image is smoothed with a **separable Gaussian**:

$$ g[i] = \frac{e^{-i^2 / 2\sigma^2}}{\sum_{j=-3}^{3} e^{-j^2 / 2\sigma^2}}, \qquad i \in \{-3, \dots, 3\} $$

| Parameter | Value |
|---|---|
| Kernel size | 7 taps (radius 3) |
| $\sigma$ | 1.2 px |
| Normalization | $\sum_i g[i] = 1$ |
| Border handling | Clamp-to-edge (replicate) |

The blur is applied as a horizontal 1D pass into a temporary buffer, followed by a vertical 1D pass. This gives exactly the same result as a $7 \times 7$ 2D convolution with the outer-product kernel $g\,g^\top$, at 14 instead of 49 multiply-adds per pixel.

**Why blur?** Harris responses and BRIEF intensity comparisons are both sensitive to pixel-level noise. A mild $\sigma = 1.2$ suppresses sensor noise and JPEG artifacts without washing out the corners we want to detect. All later stages (gradients, orientation moments, descriptor sampling) read this blurred image.

---

## 3. Stage 2 — Keypoint Detection (Harris Corners)

### 3.1 Image gradients

Horizontal and vertical derivatives are computed with $3 \times 3$ **Sobel** operators:

$$
G_x = \begin{bmatrix}-1&0&1\\-2&0&2\\-1&0&1\end{bmatrix} * I,\qquad
G_y = \begin{bmatrix}-1&-2&-1\\0&0&0\\1&2&1\end{bmatrix} * I
$$

Gradients are evaluated for every pixel except the outermost 1-pixel frame, which is left at zero. That frame is never read anyway, because of the border margin (Section 3.3).

### 3.2 Harris response

For each pixel, the second-moment (structure) matrix is accumulated over a **$5 \times 5$ uniform window** $W$:

$$
M = \sum_{(u,v)\in W} \begin{bmatrix} G_x^2 & G_x G_y \\ G_x G_y & G_y^2 \end{bmatrix}
$$

and the Harris corner response is

$$ R = \det(M) - k\,\operatorname{tr}(M)^2, \qquad k = 0.04 $$

A large positive $R$ means intensity varies strongly in two directions (a corner). A negative $R$ indicates an edge, and $\lvert R \rvert \approx 0$ a flat region.

### 3.3 Candidate selection

1. **Border margin.** $R$ is computed only for pixels at least **16 px** from every image edge. This margin guarantees that the descriptor stage (patch radius 15, pattern radius 13) never reads outside the image, so no bounds checks or padding are needed later.
2. **Relative threshold.** Let $R_{\max}$ be the largest response in the image. A pixel is a candidate only if $R \ge 10^{-4} \cdot R_{\max}$. A relative threshold adapts to image contrast and exposure without per-image tuning. If $R_{\max} \le 0$, the image has no corners and detection returns an empty set.
3. **Non-maximum suppression (NMS).** A candidate survives only if it is the **strict maximum** of $R$ in its $9 \times 9$ neighborhood (radius 4). Exact ties are broken deterministically: the pixel with the **lower linear index** $y \cdot w + x$ wins. This removes clusters of adjacent detections on the same corner.
4. **Top-$K$ selection.** The survivors are ranked by response (descending, ties by ascending linear index) and at most **$K = 2000$** are kept. A partial sort selects the top $K$, and the final list is fully sorted so that its order is reproducible.

Keypoint locations are **integer pixels**. There is no sub-pixel refinement. This keeps the GPU port simple and exactly reproducible. The resulting quantization error of at most $0.5$ px is absorbed by the 3 px RANSAC threshold and averaged out by the final least-squares refit.

---

## 4. Stage 3 — Feature Description (Oriented BRIEF with Quantized Orientation)

Each keypoint gets a **256-bit binary descriptor** in the style of ORB: a BRIEF descriptor steered by the patch's dominant orientation.

### 4.1 Orientation by intensity centroid

Over a **disc of radius 15 px** centered on the keypoint, the first-order image moments are

$$ m_{10} = \sum_{x^2+y^2\le 15^2} x\, I(x,y), \qquad m_{01} = \sum_{x^2+y^2\le 15^2} y\, I(x,y) $$

where $(x, y)$ are offsets from the keypoint. The orientation is the direction from the keypoint toward the patch's intensity centroid:

$$ \theta = \operatorname{atan2}(m_{01}, m_{10}) $$

### 4.2 Orientation quantization

$\theta$ is wrapped to $[0, 2\pi)$ and **rounded to the nearest of 30 bins** ($12^\circ$ each):

$$ b = \left\lfloor \frac{30\,\theta}{2\pi} + 0.5 \right\rfloor \bmod 30 $$

Quantization is the key reproducibility decision in this stage. Rotating sampling points at an arbitrary angle needs $\sin$ and $\cos$, and those can differ by an ULP between CPU libm and CUDA intrinsics, which flips descriptor bits. With a small set of **pre-rotated sampling patterns**, CPU and GPU only need to agree on the bin index $b$. The cost is up to $\pm 6^\circ$ of residual misalignment, which BRIEF tolerates well.

### 4.3 Sampling pattern

The binary test pattern is generated once and shared by all versions:

- **256 point pairs** $(\mathbf{p}_1, \mathbf{p}_2)$, with offsets relative to the keypoint.
- Each coordinate is drawn from an isotropic Gaussian $\mathcal{N}(0, 5^2)$ (Box–Muller transform), rounded to an integer and clamped to $[-13, 13]$.
- Points with $x^2 + y^2 > 13^2$ are rejected and redrawn, and a pair with $\mathbf{p}_1 = \mathbf{p}_2$ is redrawn as well.
- The random source is **SplitMix64** with a fixed seed, so the pattern is identical across runs, machines, and implementations.

Concentrating samples near the center (Gaussian rather than uniform) matches the original BRIEF finding that this sampling gives the most discriminative tests.

The base pattern is then **rotated by each of the 30 bin angles** $\theta_b = 2\pi b / 30$:

$$ \mathbf{p}^{(b)} = \operatorname{clamp}_{[-13,13]}\!\left( \operatorname{round}\!\left( \begin{bmatrix} \cos\theta_b & -\sin\theta_b \\ \sin\theta_b & \cos\theta_b \end{bmatrix} \mathbf{p} \right) \right) $$

This produces a $30 \times 256$ lookup table. Because every offset is at most 13 px per coordinate and the border margin is 16 px, every sample read stays in bounds.

### 4.4 Binary tests

For a keypoint $\mathbf{k}$ with orientation bin $b$, bit $i$ of the descriptor is

$$ \text{bit}_i = \begin{cases} 1 & \text{if } I(\mathbf{k} + \mathbf{p}_1^{(b,i)}) < I(\mathbf{k} + \mathbf{p}_2^{(b,i)}) \\ 0 & \text{otherwise} \end{cases} \qquad i = 0, \dots, 255 $$

The 256 bits are packed into eight 32-bit words. Because the descriptor compares intensities rather than using their values, it is invariant to monotonic brightness changes. Steering it by orientation makes it approximately rotation invariant, and the pre-blur makes it robust to noise.

---

## 5. Stage 4 — Descriptor Matching

### 5.1 Distance

Descriptors are compared with **Hamming distance**:

$$ d(\mathbf{a}, \mathbf{b}) = \sum_{j=0}^{7} \operatorname{popcount}(a_j \oplus b_j) \in [0, 256] $$

where $a_j, b_j$ are the 32-bit words and $\operatorname{popcount}$ is the hardware population-count instruction.

### 5.2 Brute-force nearest neighbours

Matching is **exhaustive** (every descriptor in $A$ against every descriptor in $B$), with no approximate index. This is exact and deterministic, and it is also the most expensive and most parallel-friendly stage.

Two passes are made:

1. **$B \to A$ pass.** For every descriptor in $B$, find its single nearest neighbour in $A$ (ties go to the lower $A$ index).
2. **$A \to B$ pass.** For every descriptor $a$ in $A$, find its nearest neighbour $b_1$ in $B$ at distance $d_1$, and the second-nearest at distance $d_2$ (ties go to the lower index).

### 5.3 Filtering

A tentative match $(a, b_1)$ is accepted only if it passes **both** of these tests:

- **Lowe's ratio test, in integer form.** The test $d_1 / d_2 < 0.75$ is evaluated as

  $$ 4\,d_1 < 3\,d_2 $$

  This rejects ambiguous matches whose best candidate is not clearly better than the runner-up, such as repetitive textures. Integer arithmetic avoids any float-rounding disagreement between CPU and GPU. Exact ties ($d_1 = d_2$) are always rejected.
- **Mutual (cross) check.** The best $A$-match of $b_1$ from the $B \to A$ pass must be $a$ itself. This removes many-to-one matches.

The result is a list of correspondences $(a, b, d)$ that are far cleaner than raw nearest neighbours but still contain outliers. Removing those outliers is RANSAC's job.

---

## 6. Stage 5 — Robust Homography Estimation

### 6.1 Model

A homography relates corresponding points in homogeneous coordinates:

$$
\begin{bmatrix} u \\ v \\ 1 \end{bmatrix} \sim
\begin{bmatrix} h_{11} & h_{12} & h_{13} \\ h_{21} & h_{22} & h_{23} \\ h_{31} & h_{32} & h_{33} \end{bmatrix}
\begin{bmatrix} x \\ y \\ 1 \end{bmatrix},
\qquad (x,y)\in B,\ (u,v)\in A
$$

It is the exact mapping between two views when the camera **rotates about its optical center**, or when the scene is **planar**. It has 8 degrees of freedom, so 4 point correspondences determine it.

### 6.2 RANSAC loop

| Parameter | Value |
|---|---|
| Hypotheses $T$ | 1024 (fixed, no adaptive early exit) |
| Minimal sample | 4 distinct matches |
| Inlier threshold $\tau$ | 3 px ($e_i < \tau^2 = 9$ px²) |
| Sample generation | Pre-generated, SplitMix64, seed $\oplus$ number of matches |

**Pre-generated samples.** All 1024 four-index samples are generated before the loop starts. Indices are drawn with unbiased rejection sampling (no modulo bias), and the four indices of a sample are distinct. Generating them up front decouples sampling from evaluation. Every implementation (CPU or GPU) therefore evaluates **exactly the same hypotheses in the same order**, and on a GPU the 1024 hypotheses can be evaluated fully in parallel. The seed is mixed with the match count so that different inputs do not reuse an identical index stream.

For each sample:

1. **Degeneracy test.** If any 3 of the 4 points are nearly collinear, the sample is skipped. Collinear points cannot constrain a homography. A triple $(\mathbf{p}_a, \mathbf{p}_b, \mathbf{p}_c)$ counts as nearly collinear when twice its triangle area is below 10 px²:

   $$ \big\lvert (\mathbf{p}_b - \mathbf{p}_a) \times (\mathbf{p}_c - \mathbf{p}_a) \big\rvert < 10 $$

   The test is applied to both the $B$-side and the $A$-side points.
2. **Minimal solve (4-point DLT).** Fixing $h_{33} = 1$, each correspondence gives two linear equations:

   $$
   \begin{aligned}
   x h_{11} + y h_{12} + h_{13} - u x h_{31} - u y h_{32} &= u \\
   x h_{21} + y h_{22} + h_{23} - v x h_{31} - v y h_{32} &= v
   \end{aligned}
   $$

   Four correspondences give an **$8 \times 8$ linear system**, which is solved directly by Gauss–Jordan elimination with partial pivoting, in double precision. The system is solved directly, not through the normal equations, so its conditioning stays acceptable even with raw 4K pixel coordinates. A pivot with magnitude below $10^{-12}$ marks the sample as singular, and it is skipped.
3. **Scoring.** Every match is scored by its one-sided **transfer error** from $B$ into $A$:

   $$ e_i = \left\lVert \pi(H\,\tilde{\mathbf{p}}^B_i) - \mathbf{p}^A_i \right\rVert^2, \qquad \pi\!\left([x, y, z]^\top\right) = \left(\tfrac{x}{z}, \tfrac{y}{z}\right) $$

   where $\pi$ is perspective division. A match is an inlier if $e_i < 9$ px². Points whose projective depth satisfies $\lvert z \rvert < 10^{-12}$ are counted as outliers.
4. **Selection.** The hypothesis with the **most inliers** is kept. Comparison is strict ($>$), so among equally good hypotheses the one with the lowest index wins. This rule is deterministic and can be reproduced by a parallel reduction.

**Why $T = 1024$?** For an inlier ratio $\varepsilon$ and a 4-point sample, the number of iterations needed to draw at least one all-inlier sample with confidence $p$ is

$$ N = \frac{\log(1 - p)}{\log(1 - \varepsilon^4)} $$

With $p = 0.99$, that gives $N \approx 72$ at $\varepsilon = 0.5$ and $N \approx 1177$ at $\varepsilon = 0.3$. A fixed budget of 1024 is therefore ample for typical match sets ($\varepsilon \ge 0.4$) and keeps the workload constant, which makes timing comparisons between versions fair.

### 6.3 Least-squares refit on all inliers

The best minimal-sample $H$ fits only 4 points exactly and is noisy. It is refined using **all of its inliers** with the **normalized DLT** (Hartley normalization):

1. **Normalize** each point set separately. Translate the centroid $(c_x, c_y)$ to the origin and scale isotropically by $s$ so that the mean distance $\bar{r}$ from the origin is $\sqrt{2}$:

   $$ T = \begin{bmatrix} s & 0 & -s\,c_x \\ 0 & s & -s\,c_y \\ 0 & 0 & 1 \end{bmatrix}, \qquad s = \frac{\sqrt{2}}{\bar{r}} $$

   This gives two similarity transforms, $T_B$ and $T_A$.
2. **Build the DLT system** in normalized coordinates. Each correspondence contributes two rows to the $2n \times 9$ design matrix $\mathbf{A}$:

   $$
   \begin{bmatrix}
   -x & -y & -1 & 0 & 0 & 0 & ux & uy & u \\
   0 & 0 & 0 & -x & -y & -1 & vx & vy & v
   \end{bmatrix} \mathbf{h} = \mathbf{0}
   $$

   These rows are accumulated directly into the $9 \times 9$ symmetric matrix $\mathbf{A}^\top \mathbf{A}$.
3. **Solve**

   $$ \hat{\mathbf{h}} = \arg\min_{\lVert \mathbf{h} \rVert = 1} \lVert \mathbf{A}\mathbf{h} \rVert^2 $$

   The solution is the eigenvector of $\mathbf{A}^\top \mathbf{A}$ with the smallest eigenvalue. A **classical Jacobi eigen-solver** finds it: it repeatedly zeros the largest off-diagonal element with a Givens rotation, for at most 80 rotations or until every off-diagonal element is below $10^{-12}$.
4. **Denormalize:** $H = T_A^{-1}\,\hat{H}\,T_B$, then rescale so that $h_{33} = 1$.
5. **Re-score** with the refined $H$. The inlier set and count are recomputed under the same 3 px threshold and reported.

Normalization is essential here. Without it, the entries of $\mathbf{A}^\top \mathbf{A}$ span many orders of magnitude (pixel coordinates up to about $4000$ multiplied together), and the smallest eigenvector becomes numerically unreliable.

If fewer than 4 inliers exist, or the refit fails, the method reports failure (or keeps the RANSAC estimate) instead of producing a garbage panorama.

---

## 7. Stage 6 — Warping and Blending

### 7.1 Output canvas

$B$'s four corners are mapped into $A$'s frame with $H$. The canvas is the integer bounding box of the union of $A$'s rectangle $[0, w_A-1] \times [0, h_A-1]$ and the four transformed corners. The box is expanded outward (floor of the minimum, ceil of the maximum) and gives:

- the canvas size $W \times H_{\text{out}}$, and
- the offset $(o_x, o_y)$ of $A$'s origin within the canvas. The offset is non-zero when $B$ extends left of or above $A$.

**Sanity check.** The canvas is rejected, and stitching fails, if any transformed corner is non-finite or if $W \cdot H_{\text{out}} > 80 \times 10^6$ pixels. A wrong $H$ with a near-singular projective term can otherwise blow the canvas up to absurd sizes.

### 7.2 Inverse mapping

The canvas is filled by **inverse (backward) warping**, so every output pixel is computed exactly once, with no holes or overlaps:

For each canvas pixel $(x, y)$, with $(x', y') = (x - o_x,\ y - o_y)$ in $A$'s frame:

- **Sample from $A$:** pixel $(x', y')$ if it lies inside $A$. Because the offset is an integer, this is an exact pixel fetch with no interpolation.
- **Sample from $B$:** compute $(x_B, y_B) = \pi(H^{-1} \cdot [x', y', 1]^\top)$, using $H^{-1} = \operatorname{adj}(H) / \det(H)$, the closed-form $3 \times 3$ inverse. If the point lies inside $[0, w_B-1] \times [0, h_B-1]$, sample $B$ with **bilinear interpolation** on each RGB channel:

  $$ C_B = (1-t_x)(1-t_y)\,C_{00} + t_x(1-t_y)\,C_{10} + (1-t_x)\,t_y\,C_{01} + t_x t_y\,C_{11} $$

  where $t_x = x_B - \lfloor x_B \rfloor$ and $t_y = y_B - \lfloor y_B \rfloor$.

### 7.3 Feather blending

Where both images contribute, the pixels are blended with **linear feathering**, weighted by distance to each image's own border:

$$ w(\mathbf{p}) = \max\!\big(1,\ \lfloor \min(x,\ w-1-x,\ y,\ h-1-y) \rfloor + 1\big) $$

$$ C_{\text{out}} = \frac{w_A\, C_A + w_B\, C_B}{w_A + w_B} $$

where $w_B$ is evaluated at the back-projected coordinates in $B$'s own frame. Each image's weight falls linearly toward its edges, so the transition across the overlap is a smooth ramp rather than a visible seam. This also hides small exposure differences and residual misalignment.

| Coverage | Output |
|---|---|
| $A$ and $B$ | Feather-weighted average, rounded and clamped to $[0, 255]$ |
| $A$ only | $A$'s pixel copied unchanged |
| $B$ only | $B$'s bilinear sample, rounded and clamped |
| Neither | Black $(0, 0, 0)$ |

---

## 8. Parameter Summary

All tunable constants live in one place and are printed with every run, so results can be traced to an exact configuration.

| Stage | Parameter | Value |
|---|---|---|
| Preprocess | Gaussian kernel / $\sigma$ | 7 / 1.2 |
| Keypoints | Harris window / $k$ | $5 \times 5$ / 0.04 |
| | Relative threshold | $10^{-4} \cdot R_{\max}$ |
| | NMS radius | 4 ($9 \times 9$ window) |
| | Border margin | 16 px |
| | Max keypoints $K$ | 2000 |
| Describe | Orientation patch radius | 15 px |
| | Descriptor length | 256 bits ($8 \times 32$-bit) |
| | Orientation bins | 30 ($12^\circ$) |
| | Pattern radius / $\sigma$ | 13 px / 5 px |
| Match | Ratio test | $4 d_1 < 3 d_2$ ($r = 0.75$) + mutual check |
| RANSAC | Hypotheses $T$ / threshold $\tau$ | 1024 / 3 px |
| Warp | Max canvas | 80 MP |

---

## 9. Determinism and Reproducibility

Every point where implementations could diverge has a fixed rule:

| Source of non-determinism | Resolution |
|---|---|
| Ties in NMS | Lower linear pixel index wins |
| Ties in top-$K$ ranking | Score descending, then index ascending |
| Ties in nearest-neighbour search | Lower descriptor index wins |
| Ties between RANSAC hypotheses | Strict $>$: lowest hypothesis index wins |
| Random sampling (pattern, RANSAC) | SplitMix64 with fixed seeds; unbiased rejection sampling |
| Transcendental functions in rotation | 30 pre-rotated integer pattern tables |
| Floating-point ratio test | Integer comparison $4 d_1 < 3 d_2$ |
| Sub-pixel keypoint positions | Not used: integer locations only |

As a result, a correct parallel implementation should reproduce V0's keypoints, descriptors, and match lists **exactly**. Differences are expected only in the low-order bits of $H$, from floating-point reduction order, and in the corresponding $\pm 1$ rounding of output pixels.

---

## 10. Computational Profile

Let $N = w \cdot h$ be the number of pixels per image ($N \approx 2.07 \times 10^6$ at $1920 \times 1080$ and $\approx 8.3 \times 10^6$ at $3840 \times 2160$). Let $K \le 2000$ be the number of keypoints, $M$ the number of matches, $C$ the number of NMS candidates, and $N_{\text{out}}$ the number of canvas pixels.

| Stage | Complexity | Dominant work | Data-parallel structure |
|---|---|---|---|
| Preprocess | $O(N)$ | 14 MACs/px (separable) | Per pixel; two stencil passes |
| Gradients + Harris | $O(25N)$ | $5 \times 5$ window sums of 3 products, recomputed per pixel | Per pixel stencil |
| NMS + top-$K$ | $O(81N) + O(C \log K)$ | Neighborhood comparison; partial sort | Per pixel; then a global sort/selection |
| Describe | $O(K \cdot (709 + 256))$ | ~709 disc pixels for moments, 256 tests | Per keypoint |
| Match | $O(2 K_A K_B)$ | Up to $8 \times 10^6$ Hamming distances (8 XOR+popcount each) at $K = 2000$ | Per $(a, b)$ pair; row/column min-reductions |
| RANSAC | $O(T \cdot (8^3 + M))$ | $1024 \times$ ($8 \times 8$ solve + $M$ reprojections) | Per hypothesis; argmax reduction |
| Refit | $O(M + 9^3)$ | Tiny | Sequential (negligible) |
| Warp + blend | $O(N_{\text{out}})$ | Inverse projection + bilinear (12 loads) per pixel | Per output pixel |

The image-sized stages (blur, Harris, warp) scale with resolution. Matching scales with $K^2$, and once $K$ reaches the cap of 2000 it becomes a fixed, large cost. These stages are the main targets for parallelization. The refit and the canvas computation are negligible.

**Timing methodology.** Each stage is timed individually with a high-resolution clock, and an end-to-end time is recorded as well. Image decoding and encoding are excluded, as the course specification requires. One warm-up run precedes the measured runs (5 by default), and per-run timings are emitted as CSV in a schema shared by all versions.

---

## 11. Validation

### 11.1 Synthetic ground truth

Image $B$ is synthesized from a real image $A$ using a **known homography**. Its geometry is scaled to the image width so that the test is equally hard at every resolution:

$$
H_{\text{true}} = \begin{bmatrix} 0.97 & -0.03 & 320s \\ 0.02 & 0.99 & 15s \\ 4\!\times\!10^{-5}/s & -1\!\times\!10^{-5}/s & 1 \end{bmatrix}, \qquad s = \frac{w}{1280}
$$

This combines a quarter-width shift, a small rotation and shear, and a mild perspective. The pipeline is run on $(A, B)$, and the error metric is the **maximum corner displacement**:

$$ E = \max_{\mathbf{c}\in\text{corners}(B)} \big\lVert \pi(H_{\text{true}}\mathbf{c}) - \pi(H_{\text{est}}\mathbf{c}) \big\rVert_2 $$

This measures geometric error in pixels where it is most visible, at the image extremities. A simpler pure-translation pair, shifted by $(d_x, d_y)$, is also used for a quick visual check that the blend is seamless.

### 11.2 Unit-level checks

- **Blur:** blurring a single bright pixel reproduces the normalized kernel $g\,g^\top$.
- **Descriptors:** a descriptor has Hamming distance 0 to itself, and descriptors of a $90^\circ$-rotated copy stay close.
- **Homography:** synthetic correspondences with a known $H$ plus 30% random outliers must be recovered within a fraction of a pixel at the corners.

### 11.3 Example real-image run

On one real image pair (medium resolution), the pipeline produced:

| Quantity | Value |
|---|---|
| Keypoints ($A$ / $B$) | 411 / 373 |
| Matches after ratio + mutual check | 193 |
| RANSAC inliers (after refit) | 189 (97.9%) |

The estimated homography was

$$
H \approx \begin{bmatrix} 0.9025 & 0.0206 & 135.65 \\ -0.0468 & 0.9821 & -16.20 \\ -2.72\!\times\!10^{-4} & 5.50\!\times\!10^{-5} & 1 \end{bmatrix}
$$

This is a plausible camera rotation: $B$ is translated about 136 px horizontally relative to $A$, with slight in-plane rotation and a noticeable perspective term from the yaw. The very high inlier ratio shows that the ratio test plus mutual check already removes most outliers before RANSAC runs.

### 11.4 Dataset

Input pairs are center-cropped from the original photos ($4032 \times 3024$) to 16:9 and resized to three resolutions, each recorded with SHA-256 checksums in a manifest:

| Tier | Resolution | Pixels / image |
|---|---|---|
| Small | $1280 \times 720$ | 0.92 MP |
| Medium | $1920 \times 1080$ | 2.07 MP |
| Large | $3840 \times 2160$ | 8.29 MP |

The scenes cover an indoor site, an outdoor site, a free-hand capture, and a deliberately "challenging" pair.

---

## 12. Limitations and Possible Improvements

| Limitation | Effect | Possible remedy |
|---|---|---|
| Single scale (no image pyramid) | Fails when $A$ and $B$ differ substantially in zoom | Multi-scale detection, as in full ORB (FAST + pyramid) |
| Planar homography model | Parallax in close-range, hand-held captures causes ghosting | Camera rotation model + cylindrical/spherical projection; local warps (APAP) |
| Two images only | No multi-image panoramas | Pairwise graph + bundle adjustment |
| Linear feathering | Moving objects ghost; visible exposure steps | Seam finding (graph cut) + multi-band blending; gain compensation |
| Integer keypoints, quantized orientation | Small loss of geometric and descriptor precision | Sub-pixel refinement (quadratic fit of $R$); finer bins |
| Fixed $T = 1024$, no early exit | Wastes work when the inlier ratio is high; may be too few when $\varepsilon < 0.3$ | Adaptive RANSAC termination (but this breaks the fixed workload used for benchmarking) |
| One-sided transfer error | Slightly biased toward $B \to A$ residuals | Symmetric transfer error or Sampson distance |
| Harris window recomputed per pixel | ~25× redundant multiply-adds | Box filter / integral images of $G_x^2$, $G_y^2$, $G_x G_y$ |
| Brute-force $O(K^2)$ matching | Dominant cost at high $K$ | Fine on GPU; on CPU use LSH or multi-index hashing |
| No check that a corner is "behind the camera" | A bad $H$ with $z < 0$ at a corner can still yield a finite but wrong canvas | Reject $H$ if any mapped corner has $z \le 0$, or the determinant changes sign |

Some of these choices are deliberate trade-offs for V0's role as a deterministic, easily ported reference: integer keypoints, quantized orientation, a fixed RANSAC budget, and brute-force matching. The rest are natural targets for improving quality in later versions.

---

## 13. References

1. C. Harris and M. Stephens, "A Combined Corner and Edge Detector," *Alvey Vision Conference*, 1988.
2. M. Calonder, V. Lepetit, C. Strecha, P. Fua, "BRIEF: Binary Robust Independent Elementary Features," *ECCV*, 2010.
3. E. Rublee, V. Rabaud, K. Konolige, G. Bradski, "ORB: An Efficient Alternative to SIFT or SURF," *ICCV*, 2011.
4. P. L. Rosin, "Measuring Corner Properties," *CVIU*, 1999 (intensity-centroid orientation).
5. D. G. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints," *IJCV*, 2004 (ratio test).
6. M. A. Fischler and R. C. Bolles, "Random Sample Consensus," *Communications of the ACM*, 1981.
7. R. Hartley, "In Defense of the Eight-Point Algorithm," *IEEE TPAMI*, 1997 (coordinate normalization).
8. R. Hartley and A. Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed., Cambridge University Press, 2004.
9. R. Szeliski, "Image Alignment and Stitching: A Tutorial," *Foundations and Trends in Computer Graphics and Vision*, 2006.
10. S. Vigna, "Further scramblings of Marsaglia's xorshift generators" / SplitMix64, 2014–2017.
