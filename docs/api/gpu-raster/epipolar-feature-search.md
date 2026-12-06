# Epipolar feature search

Search for feature correspondence along a calibrated or supplied epipolar line.

Import the public API from `@luma-contributors/analysis/raster-analysis`.

## `GPUEpipolarFeatureSearch`

Use a view's `GPUImageDenseFeatures` patch embeddings and optional patch validity directly as the
corresponding feature grid. Supply each feature image's width, height and encoder patch size, and
the shared embedding width. The patch layout is [patch row, patch column, channel], with channels
contiguous. Use undistorted [column, row] coordinates on the very same processed image grids. Patch
centres start at (patchSize − 1) / 2 on each axis. Bilinear sampling clamps to the outer patch
centres and excludes a descriptor if any contributing patch is invalid. Unusable dense-encoder
outputs carry NaNs, which this search treats as missing.

Use `getGPUEpipolarFeatureSearchParameterValues` and allocate the caller-owned
`GPUParameterBuffer` from the returned array length. The first ten float32 words are the nine
row-major fundamental-matrix coefficients and the ambiguity threshold. Both raw matrices and
calibration return ten words by default. With calibration, set `preserveExactEpipole: true`
to opt into twelve words. The packer tags the threshold word and appends the exact float32
column and row of the epipole in A, or `[-1, -1]` when the epipole cannot be represented in the
supported domain. A query at the stored epipole returns `noFeature`. A ten-word write into a
twelve-word view resets it to ordinary matrix evaluation even if the old trailer remains.
Pass a row-major fundamental matrix or calibration using the shared camera
geometry contract. Each pinhole record is [fx, fy, cx, cy] for the processed image with integer
pixel centres. `viewAToViewB` is the 12-word row-major [R | t] pose mapping from A camera
coordinates to B, with translation in metres. The resulting line in B is `F * [columnA, rowA, 1]`.
The packer scales the matrix by a power of two before rounding its coefficients to float32. Supply a
fundamental matrix for the same two feature image grids. The GPU requires finite matrix coefficients
in [-1, 1]. Update parameter and input contents between submissions to replay without changing graph
topology.

In tagged mode with a usable epipole, when all three matrix line components are within their
float32 evaluation bounds, the search reevaluates the line using the query offset from the
epipole. Each bound is eight float32 unit roundoffs times the sum of absolute products for that
matrix row. The ten-word route evaluates the packed matrix directly. A rounding residual at
an exact epipole can therefore produce a line in that route.

For a GPU-produced pose, bind its shared 12-word record to `GPUCrossViewPointQuery.viewAToViewB` and
connect `output.epipolarLines` directly to `epipolarLines` in the same graph. The producer makes
this output available when `secondDepth` is omitted, including when A has no usable depth. Pass the
same query view in the same order and feature grids that correspond to the producer's two images.
The line view contains packed float32x3 [a, b, c] rows in B pixels for `a * column + b * row + c =
0`. The producer's three-NaN sentinel yields `noFeature` and four NaN result components. Finite rows
with a vanishing line normal also yield `noFeature`. Line mode accepts the producer's half-open A
image footprint [-0.5, size − 0.5) and clamps A feature sampling to patch centres. Use
`getGPUEpipolarFeatureSearchLineParameterValues` to pack the one-word threshold. Geometry selection
is fixed at construction.

Add the contributor to a `GPUCommandGraph` with caller-owned packed destinations. Output words in
separate dispatches may occupy disjoint logical subviews of the same buffer. The search's two
co-bound outputs also require disjoint aligned binding ranges. An empty query still publishes
`status.approximation = 1`. Empty views must belong to the graph but require no backing row.

The search clips the line to B's rectangle of pixel centres. The F route also bounds A queries by
the outermost pixel centres. A computed miss within the rounding allowance uses its nearest corner
or, for a line parallel to the border, the edge. The allowance is eight float32 unit roundoffs times
the sum of absolute terms in the available line evaluation, capped at 1/16 of a dependent-axis
pixel. The search samples up to `maximumSteps` uniformly spaced positions including the endpoints.
Tangency yields one sample. Coincident float32 pixel positions are considered once. Sampling order
increases along the line's dominant axis, with column chosen at 45 degrees. Equal ranking distances
prefer the earlier sample.

Read `output.matches` as [column, row, signed cosine score, ratio]. The search ranks by squared
Euclidean distance between normalized descriptors. The ratio divides the best squared distance by
the smallest squared distance among samples at least `minimumRunnerUpSeparation` pixels from the
winner along the line. The default is one destination patch width. Set it to zero to consider every
distinct sample position. This option sets the runner-up scan bounds when the graph is declared. For
unit descriptors the ratio is the cosine-distance ratio, `(1 − bestCosine) / (1 − secondCosine)`,
evaluated without subtracting rounded cosines from one. Equal ranking distances yield a ratio of 1,
including two exact matches. A winner without an eligible runner-up has a NaN ratio and the `found`
code. A ratio at or above `maximumSecondBestRatio` (default 0.8) is ambiguous.

| `output.matchStatus` | Meaning |
| --- | --- |
| `found` (0) | A usable sample won and the ambiguity rule did not trigger. |
| `ambiguous` (1) | At least two usable samples met the ambiguity rule. The row still reports the best sample. |
| `lineOutsideImage` (2) | The finite line from an in-bounds query misses the rectangle of destination pixel centres by more than the rounding allowance. All result components are NaN. |
| `noFeature` (3) | Query outside A or nonfinite, query at the tagged epipole, unusable parameters or line normal, or no usable feature pair on the segment. All result components are NaN. |

`output.status.approximation` is 1 for the sampled search. Sample spacing can miss a match, and
distinct competing locations within the exclusion radius are grouped with the winner. Float32
rounding or underflow of squared distances can still tie descriptors. The kernel emits feature
correspondence evidence and its enum is local to feature matching. See the [cross-view
correspondence recipe](./cross-view-point-query.md#cross-view-correspondence-when-depth-is-missing)
for combining this evidence with depth-tested results.

{/* parameters: GPUEpipolarFeatureSearch generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUEpipolarFeatureSearch` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUEpipolarFeatureSearch`.

- Packer: `getGPUEpipolarFeatureSearchLineParameterValues(maximumSecondBestRatio?)`, writes the `float32` parameter view.
  - `maximumSecondBestRatio` (`unknown`)
- Packer: `getGPUEpipolarFeatureSearchParameterValues({
  fundamentalMatrix,
  calibration,
  preserveExactEpipole,
  maximumSecondBestRatio = DEFAULT_MAXIMUM_SECOND_BEST_RATIO
})`, writes the `float32` parameter view.
- Packer: `getGPUEpipolarFeatureSearchParameterValues({
  fundamentalMatrix,
  calibration,
  preserveExactEpipole,
  maximumSecondBestRatio = DEFAULT_MAXIMUM_SECOND_BEST_RATIO
})`, writes the `float32` parameter view.

Parameter-buffer settings packed by `getGPUEpipolarFeatureSearchParameterValues({
  fundamentalMatrix,
  calibration,
  preserveExactEpipole,
  maximumSecondBestRatio = DEFAULT_MAXIMUM_SECOND_BEST_RATIO
})` for `{ maximumSecondBestRatio?: number | undefined; } & { fundamentalMatrix: ArrayLike<number>; calibration?: undefined; preserveExactEpipole?: undefined; }`:

| Field | Type | Description |
|---|---|---|
| `maximumSecondBestRatio` (optional) | `number` | The best-to-runner-up squared normalized distance ratio is ambiguous at or above this value. |
| `fundamentalMatrix` | `ArrayLike<number>` | Row-major 3×3 F with x_B^T F x_A = 0, in undistorted integer-centred pixels. |
| `calibration` (optional) | `never` | Forbidden for this settings branch. |
| `preserveExactEpipole` (optional) | `never` | Forbidden for this settings branch. |

Parameter-buffer settings packed by `getGPUEpipolarFeatureSearchParameterValues({
  fundamentalMatrix,
  calibration,
  preserveExactEpipole,
  maximumSecondBestRatio = DEFAULT_MAXIMUM_SECOND_BEST_RATIO
})` for `{ maximumSecondBestRatio?: number | undefined; } & { fundamentalMatrix?: undefined; calibration: GPUEpipolarFeatureSearchCalibration; preserveExactEpipole?: boolean | undefined; }`:

| Field | Type | Description |
|---|---|---|
| `maximumSecondBestRatio` (optional) | `number` | The best-to-runner-up squared normalized distance ratio is ambiguous at or above this value. |
| `fundamentalMatrix` (optional) | `never` | Forbidden for this settings branch. |
| `calibration` | `GPUEpipolarFeatureSearchCalibration` | - |
| `preserveExactEpipole` (optional) | `boolean` | Opt into a twelve-word record that distinguishes an exact A epipole from nearby rays. |

{/* /parameters */}
