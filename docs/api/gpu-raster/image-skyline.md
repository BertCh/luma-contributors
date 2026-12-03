# Image skyline detection

## `GPUImageSkyline`

Extract a sky-to-foreground boundary from a photograph with `GPUImageSkyline` from
`@luma-contributors/analysis/raster-analysis`. This classical detector fits a color model from the
image itself. Add the contributor with `graph.add(new GPUImageSkyline({device, grid, image,
parameters, output}))`. Supply the target graph's device and caller-owned output views.

The image is a top-to-bottom row-major raster band with one packed `uint32` RGBA8 word per pixel.
Red occupies bits 0–7, green bits 8–15 and blue bits 16–23. The detector ignores alpha. Use identity
scale and offset and supply explicit band validity for missing pixels. Neighborhood features mix
samples, so a single zero validity word invalidates the image. The sky mask and probability retain
the input row order and can use the source affine. The skyline denotes one row in image coordinates
per column, measured down from the top.

### Fit and boundary

Central luminance gradients and vertical color steps measure image texture and edge strength. An
eight-term polynomial color model uses stride-four samples, ridge regularization and Cauchy
reweighting. The seed fit prioritizes likely sky near the top. A second fit uses samples above the
first boundary. An unsuccessful fit keeps the previous sky probability plane, starting with the
heuristic prior. `maximumIterations` allows four attempted solves per fit by default. Zero traces
the heuristic sky probability once and skips both fits. GPU dispatches for later fit rounds stay
inactive after a fit stops.

The detector combines asymmetric sky and non-sky band costs with capped edge rewards. It subtracts
each candidate edge reward from the column's largest capped reward before multiplying by
`edgeWeight`. The recurrence adds edge, band and transition costs separately and tracks a float32
rounding correction alongside each path cost. It compares the leading cost and then the correction
so large edge deficits do not erase the band evidence in tied paths. A segmented scan sums bounded
fixed-point probabilities. Viterbi considers integer boundary rows from zero through `height`.
A row change within `maximumRowStep` costs the lesser of
`jumpCap` and `jumpCost` times the vertical distance. The default hard step is the lesser of 40 and
the image height. Zero restricts the path to a constant integer row, and `height` admits every
transition. Steps above 64 use parallel directional range minima. Ties between predecessors favor
the same row, then the closer row, then the smaller row. A terminal tie favors the smallest row.

An edge parabola refines the published row by up to half a pixel. Concavity within eight float32
epsilons of the local edge scale retains the integer row. Confidence incorporates edge contrast,
darkening polarity and the separation of model probabilities on either side of the boundary.
Continuity weighting downweights short runs and rejects short upward runs above both neighbors.
Local upper-median trend weighting attenuates upward excursions, using the global upper median when
local support is sparse. Both trend medians use only observations with positive confidence at or
above the cutoff. The local trend radius is `min(64, round(0.10 * width))` columns. The maximum
rejected spike width is `min(32, max(2, round(0.02 * width)))` columns, and the spike median radius
is `min(64, max(2 * maximumSpikeWidth, round(0.04 * width)))`. Each local median therefore inspects a
neighborhood of at most 129 columns. The mask retains the integer segmentation where a column lacks
a usable subpixel observation.

### Output views

| Field | Layout and meaning |
| --- | --- |
| `skylineRow` | One float32 row per column. NaN indicates inadequate margin or confidence. |
| `confidence` | One float32 value in [0, 1] per column, zero for unusable observations. |
| `skyMask` | One uint32 per pixel, one strictly above the integer Viterbi boundary. |
| `skyProbability` | Optional float32 classifier score per pixel, before boundary extraction. |
| `validity` | Optional uint32 per column, one for a finite output row. |
| `status` | Optional one-row uint32 views, rewritten on each submission. |

| Status field | Meaning |
| --- | --- |
| `complete` | One when input validity permits publication, including fallbacks and budget exits. |
| `iterationCount` | Attempted solves across both fits, including attempts that stop for insufficient weight. |
| `converged` | One when both fits met the coefficient and scale tolerance on a valid image. |
| `iterationLimitReached` | One when a fit used its budget without meeting its stopping criterion, or the valid image used a zero budget. An early low-weight stop alone leaves it clear. |
| `approximation` | One on a processed image because the prefix scan quantizes probabilities. The optional probability view holds the float32 scores. |
| `invalidCount` | Exact count of rejected input pixels. A nonzero count publishes NaN rows and zero confidence, validity, mask and probability. |

### Replay and limits

Keep image dimensions, device, view topology, `maximumRowStep` and `maximumIterations` fixed for the
compiled graph. Image contents, band validity and parameter values can change between submissions.
Use `getGPUImageSkylineParameterValues(grid, options)` to fill a seven-word float32
`GPUParameterBuffer` and import it to the graph. The words are `belowBand`, `aboveBand`,
`edgeWeight`, `jumpCost`, `jumpCap`, `minimumConfidence` and `fitTolerance`, in that order.
The band defaults round 15% and 20% of the image height, respectively. Each defaults to at least
eight rows, subject to the image height.
The remaining defaults are 60, 2, 80, 0.1 and 1e-5, respectively. The packer bounds each band
between zero and the image height, each cost between zero and `2 ** 125 / (width * height)`,
and the confidence and tolerance between zero and one.

Use packed output views of exactly the documented lengths. Writable bindings must be aligned and
disjoint, with backing buffers separate from the inputs. The contributor declares the commands,
and the caller submits them and reads results. Construction checks storage bindings, buffer and
workgroup storage sizes, storage slots, dispatch dimensions and command count. Scratch bindings
include three float32 image planes and two float32 words per Viterbi state. Image dimensions also
respect 32-bit indexing and the float32 half-pixel limit of 8,388,607 rows. The graph uses batches
of up to 64 dependent
backtracking links per command. Increasing width raises graph compilation cost even for a
shallow photograph.

The detector follows Rigi's MIT-licensed classical skyline detector, GPU Viterbi implementation and
`rejectSpikes` cleanup. The Node oracle uses Gaussian elimination and an exhaustive float64
recurrence. The GPU uses Cholesky and fixed-order reductions, so float32 and prefix rounding can
change near-tied boundaries.

{/* lens:GPUImageSkyline */}

{/* parameters: GPUImageSkyline generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUImageSkyline` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUImageSkyline`.

- Packer: `getGPUImageSkylineParameterValues(grid, options?)`, writes `GPU_IMAGE_SKYLINE_PARAMETER_LENGTH` (7) `float32` values.
  - `grid` (`{width: number; height: number}`)

Parameter-buffer settings packed by `getGPUImageSkylineParameterValues`:

| Field | Type | Description |
|---|---|---|
| `belowBand` (optional) | `number` | Rows below a candidate in which sky probability is penalized. |
| `aboveBand` (optional) | `number` | Rows above a candidate in which non-sky probability is fully penalized. |
| `edgeWeight` (optional) | `number` | Multiplier of the vertical colour edge reward. |
| `jumpCost` (optional) | `number` | Cost per row of vertical change within the admissible Viterbi step. |
| `jumpCap` (optional) | `number` | Maximum transition penalty within the admissible Viterbi step. |
| `minimumConfidence` (optional) | `number` | Columns below this confidence publish NaN and zero. |
| `fitTolerance` (optional) | `number` | Relative coefficient and scale tolerance for the robust fit. |

{/* /parameters */}
