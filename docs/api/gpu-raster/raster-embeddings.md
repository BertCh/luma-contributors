# Embedding rasters

Contributors for rasters of learned embedding vectors, such as the AlphaEarth Satellite Embedding V1
annual layers (64 bands, 10 m, unit-length vectors): decoding the int8 files, similarity search, change
between years, clustering, classification, principal components and per-polygon descriptors, and
overviews that average vectors correctly. Import from `@luma-contributors/analysis/raster-analysis`.

K-means and nearest-pixel search follow the same producer API as the other embedding contributors:
use `graph.add(contributor)` or obtain unscheduled passes with `contributor.getCommandNodes(graph)`.
Their former `addToGraph` method has been removed.
Inspecting their nodes repeatedly on the same graph reuses the materialized passes; an inspection
can be followed by `graph.add(contributor)` without consuming the producer or duplicating scratch.
The cached node lists are frozen and returned as readonly arrays; inspecting them cannot change
the passes that a later `graph.add` schedules. The same rule applies to the four spectral indices.

Optional outputs can be omitted independently: projection supports RGB without the projected
score view, a linear probe supports labels/confidence without the full probability table, and
change detection supports similarity without angle. Pyramid vectors do not require validity or
support-count outputs, and zone means do not require weights. Omitting these views does not
change the remaining numerical results.

Layout. A raster is `pixelCount` pixels, row-major, each with `dimensions` float32 components.
Five packed classes accept 1–128 dimensions: `GPURasterEmbeddingNearestPixels`,
`GPURasterEmbeddingKMeans`, `GPURasterEmbeddingCovariance`, `GPURasterEmbeddingZoneMean`, and
`GPURasterEmbeddingPyramidLevel`. Seven chunk-capable classes accept 1–1,024 dimensions:
`GPURasterEmbeddingDequantize`, `GPURasterEmbeddingQuantize`, `GPURasterEmbeddingSimilarity`,
`GPURasterEmbeddingChange`, `GPURasterEmbeddingKNearestClassifier`, `GPURasterEmbeddingLinearProbe`,
and `GPURasterEmbeddingProjection`. Their pixel chunks preserve complete vectors:

`vectors[pixel * dimensions + band]`. An invalid pixel is marked by `mask` (zero) or by a non-finite
component; the decoder writes NaN for every component of a NoData pixel. int8 data is `uint32` words of four
little-endian signed bytes, pixel-major, as an `Int8Array` uploaded unchanged. Band-sequential files are
interleaved by the host adapter. The component-address limit is below 2^32 per pixel chunk on streaming routes and for the whole input
on packed routes. A
128-band float32 raster of 262,144 pixels fills one 128 MiB storage binding on a default device; tile larger
rasters.

Reference. NumPy in binary64, written from the documented definitions
(`test/oracles/rts03-embedding-rasters-numpy.py`). scikit-learn was not installed, so the kNN, logistic
regression and PCA semantics are written from its documentation and nothing was run or copied from it.
Additional verified TESSERA int8 and binary16 decoding, masks, and AlphaEarth int8 encoding are
described in [Embedding raster codecs](./raster-embedding-codecs.md). Model inference
(TerraMind, Prithvi, Clay) and training are outside these codecs.

## `GPURasterEmbeddingDequantize`

Aligned GraphVectorView pixel records support chunked input with 1–1,024 components; whole embedding
records stay together.

AlphaEarth stores each component as an int8 `q` and decodes it as `sign(q) * (q / 127.5)^2`, with `q = -128`
as NoData; a pixel with NoData in any band is invalid. The decoded vector has length close to one, not
exactly one, because of the 8-bit rounding; set `normalize` to divide by the length so dot products are
exact cosines. `output.validity` is optional.

```ts
import {GPURasterEmbeddingDequantize} from '@luma-contributors/analysis/raster-analysis';
import type {GraphDataView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
// Borrowed application inputs and allocated output views.
declare const graph: GPUCommandGraph;
declare const width: number, height: number;
declare const int8Words: GraphDataView<'uint32'>;
declare const vectors: GraphDataView<'float32'>;
declare const validity: GraphDataView<'uint32'>;
graph.add(new GPURasterEmbeddingDequantize({
  pixelCount: width * height,
  dimensions: 64,
  quantized: int8Words, // an uploaded Int8Array
  normalize: true,
  output: {vectors, validity}
}));
```

## `GPURasterEmbeddingSimilarity`

Aligned GraphVectorView pixel records support chunked input with 1–1,024 components; whole embedding
records stay together.

Cosine (or dot) similarity of every pixel to up to 64 query vectors: `similarity` for every pixel and
query, the `maximum` over the queries, the `bestQuery` (the lowest on ties) and a `matches` mask for a
per-frame threshold. Queries come from clicked pixels or from `GPURasterEmbeddingZoneMean` (the mean of a
polygon, renormalized). Cosine follows the published `GPUSimilaritySearch`: two zero vectors have
similarity one and exactly one gives zero. A non-finite query receives a NaN score and is excluded
from the winner reduction. With no eligible query, maximum is NaN, bestQuery is `0xffffffff`, and
matches is zero. Only finite computed scores are eligible: finite dot-product inputs can overflow
to an infinite score, which remains in the score table but cannot win. For pixel `[2^64]` and query
rows `[2^64]`, `[1]`, scores are `[+Infinity,2^64]` and the second query wins. Finite negative dot products remain eligible, including values below `-3e38`.

Similarity dot products and linear-probe logits accumulate in float32. Decisions near a threshold
or competing logit have an accumulation-error margin and can vary with band order and compiler
reassociation. For weights `[.5,.5,.5]`, the exact score of `[.5,2^-26,-.5]` and
`[.5,-.5,2^-26]` is `2^-27`. At threshold (or competing class-0 bias) `2^-28`, exact arithmetic
would give match 1 and class 1. Sequential float32 addition gives scores 0 and `2^-27`, hence
matches/classes 0 and 1 respectively. These boundary decisions are not a portable exact-arithmetic
guarantee; callers needing stable labels must keep their decision margin larger than rounding error.

{/* parameters: GPURasterEmbeddingSimilarity generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterEmbeddingSimilarity` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterEmbeddingSimilarity`.

- Packer: `getGPURasterEmbeddingSimilarityParameterValues(settings)`, writes `GPU_RASTER_EMBEDDING_SIMILARITY_PARAMETER_LENGTH` (1) `float32` values.

Parameter-buffer settings packed by `getGPURasterEmbeddingSimilarityParameterValues`:

| Field | Type | Description |
|---|---|---|
| `matchThreshold` | `number` | A pixel matches when its best similarity is at least this value. |

{/* /parameters */}

## `GPURasterEmbeddingNearestPixels`

"Find places like this one": the `resultCount` pixels most similar to each query, ranked by cosine, as pixel
indices and scores. It runs the published exact `GPUSimilaritySearch` of
`@luma.gl/graph/gpu-vector-search` on the raster's vectors, so equal scores order by pixel index and the
query-by-pixel matrix is never stored.
`output.pixelRows` contains physical zero-based raster rows, with `0xffffffff` for missing matches.
Kepler exposes these as the `pixel_row` column; these values are not caller identities.

## `GPURasterEmbeddingChange`

Aligned GraphVectorView pixel records support chunked input with 1–1,024 components; whole embedding
records stay together.

The use Google recommends for AlphaEarth: the dot product between two years. Outputs are the cosine
similarity, the angle between the vectors (computed as `2 atan2(|u - v|, |u + v|)` of the two unit
vectors, not `acos` of the float32 cosine, so angles far below 5e-4 rad are resolved), the length of the
change vector `|after - before|` and a mask where the
cosine is below a per-frame threshold. A pixel invalid in either year is NaN. Combine the similarity with
`GPURasterFalseDiscoveryRateMask` or a percentile threshold when a map must show only significant change.

{/* parameters: GPURasterEmbeddingChange generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterEmbeddingChange` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterEmbeddingChange`.

- Packer: `getGPURasterEmbeddingChangeParameterValues(settings)`, writes `GPU_RASTER_EMBEDDING_CHANGE_PARAMETER_LENGTH` (1) `float32` values.

Parameter-buffer settings packed by `getGPURasterEmbeddingChangeParameterValues`:

| Field | Type | Description |
|---|---|---|
| `similarityThreshold` | `number` | A pixel is changed when its cosine similarity between the two years is below this value. |

{/* /parameters */}

## `GPURasterEmbeddingKMeans`

Unsupervised clustering with the published `GPUKMeans` of `@luma.gl/graph/gpu-vector-search`: deterministic
evenly spaced valid rows as seeds (not k-means++), up to 64 Lloyd iterations encoded and skipped once the
labels stop changing, Euclidean centres and an optional `[iterations, changedLabels, converged]` status.
Normalize the vectors first to cluster by direction. This is a different contract from the planar
`GPUSpatialKMeans` of `gpu-spatial-analysis`. The check compares a converged run on separated blobs with NumPy's
blob means; it does not reproduce scikit-learn's seeding.
The optional status is `[executedIterations, changedLabels, converged]`, with `converged = 1` only
when labels stopped changing. Reaching the iteration budget with `converged = 0` leaves a provisional
clustering. Kepler requests this status for its fixed 32-round budget and refuses to publish the
label column if convergence was not reached; the error reports executed rounds and changed labels.
`output.counts[cluster]` is the membership count of that specific cluster, in the same order as
`output.centroids`; the sum alone does not validate the count vector. For vectors `[0,0,10,10,10]`
and two clusters, deterministic seed rows 0 and 2 produce counts `[2,3]`. The first round reports
`[1,5,0]`; a second round confirms unchanged labels and reports `[2,0,1]`. Omitting status keeps
the same labels, centers and counts. Call `contributor.getResult(graph)` to obtain all output views,
including a graph-owned `status` when none was allocated by the caller. This materializes passes
without scheduling them; schedule with `graph.add(contributor)`. Decode a uint32 or byte read with
`decodeGPURasterEmbeddingKMeansStatus` from `@luma-contributors/analysis/raster-analysis`.

```ts
import {
  decodeGPURasterEmbeddingKMeansStatus,
  type GPURasterEmbeddingKMeansStatus,
  type GPURasterEmbeddingKMeansResult
} from '@luma-contributors/analysis/raster-analysis';
declare const result: GPURasterEmbeddingKMeansResult;
declare const statusReadback: Uint8Array;
const stopping: GPURasterEmbeddingKMeansStatus = decodeGPURasterEmbeddingKMeansStatus(statusReadback);
console.log(result.status, stopping.converged);
```

Convergence tests unchanged assignments, not a center-displacement tolerance, and the last iterate
remains available even at the iteration limit.

## `GPURasterEmbeddingKNearestClassifier`

Default `searchStructure: 'tiled'` performs exact exhaustive training with at most 256 training rows
per tiled invocation. The `'brute-force'` route accepts at most 4,096 training rows total.
The tiled route uses two scratch bindings, each `pixelChunkLength × neighborCount` elements
(one float32 distance and one uint32 training-row index per neighbor). Training count times dimensions must fit uint32 addressing, device
bindings and the command budget; aligned whole-pixel chunks support 1–1,024 dimensions.

Exact tiled k-nearest-neighbour classification against a labelled training set, with
scikit-learn's `KNeighborsClassifier` semantics: uniform votes among the `neighborCount` (at most 16)
nearest, the smallest class on a vote tie, the lower sample on equal distances. `metric` is `'euclidean'`
or `'cosine'` (distance `1 - cosine`; two zero vectors have similarity 1 and exactly one zero vector gives
0, as in the published `GPUSimilaritySearch`). Outputs are the label, the vote share of the winner and the share of
every class. The cost is `pixelCount x trainingCount x dimensions`.
Both routes are compared against the published `GPUSimilaritySearch`, including zero vectors,
invalid rows, ties, and training-tile boundaries. Upstream search can retain a valid row whose
float32 Euclidean distance is infinite; the local classifier requires a finite distance to count
that row as a vote. Infinite upstream distances therefore do not imply local vote eligibility.

## `GPURasterEmbeddingLinearProbe`

Aligned GraphVectorView pixel records support chunked input with 1–1,024 components; whole embedding
records stay together.

Inference of a host-trained linear probe: `softmax(W x + b)`, the prediction of a multinomial
`LogisticRegression` (`coef_`, `intercept_`) with up to 64 classes, computed with the maximum subtracted so
large logits do not overflow. A binary scikit-learn model has one row; pass the two rows `[0, w]` with
intercepts `[0, b]`.

## PCA to RGB

`GPURasterEmbeddingProjection`: Aligned GraphVectorView pixel records support chunked input with
1–1,024 components; whole embedding records stay together.

Three steps, with only the eigenproblem on the CPU:

1. `GPURasterEmbeddingCovariance` writes the mean vector and the sample covariance (divisor `n - 1`) of the
   usable pixels. The sums are two-pass and in fixed-order partial ranges (`rangeCount` up to 256), so the
   result is reproducible.
2. `getRasterEmbeddingPrincipalComponents(covariance, dimensions, componentCount)` finds the components in
   binary64 (cyclic Jacobi, at most 128 x 128). The sign of each component makes its largest loading
   positive, scikit-learn's `svd_flip(u_based_decision=False)` convention, so maps agree with a NumPy or
   scikit-learn reference. `getRasterEmbeddingStretchRanges(eigenvalues, 2)` gives a two-sigma stretch.
3. `GPURasterEmbeddingProjection` writes the scores `(x - mean) . component` and, for three or more
   components, an RGB image stretched to `[0, 1]`.

Only positive finite spreads after float32 conversion are usable. An unusable spread falls back
to the widest usable spread; if none is usable, every range is `[-1,1]`. For eigenvalues
`[1e100,0,0]`, even the first binary64 spread overflows float32, so all three use `[-1,1]`.
Projection normalizes wide finite stretch endpoints in a common power-of-two frame before subtraction;
`[-2^127,2^127]` maps score zero to 0.5. Covariance centers in an anchor-relative frame,
independently of the rounded public mean, to retain low-contrast variance. Compensated range sums
and their compensated merge compute the public mean separately in caller units, so an unrepresentative
anchor does not introduce cancellation into a sparse band’s public mean.

```ts
import {
  getRasterEmbeddingPrincipalComponents,
  getRasterEmbeddingStretchRanges,
  getGPURasterEmbeddingProjectionParameterValues
} from '@luma-contributors/analysis/raster-analysis';
declare const covarianceReadback: Float32Array;
const {components, eigenvalues} = getRasterEmbeddingPrincipalComponents(covarianceReadback, 64, 3);
const stretchRanges = getRasterEmbeddingStretchRanges(eigenvalues, 2);
const parameters = getGPURasterEmbeddingProjectionParameterValues({stretchRanges});
```

{/* parameters: GPURasterEmbeddingProjection generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterEmbeddingProjection` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterEmbeddingProjection`.

- Packer: `getGPURasterEmbeddingProjectionParameterValues(settings)`, writes `GPU_RASTER_EMBEDDING_PROJECTION_PARAMETER_LENGTH` (6) `float32` values.

Parameter-buffer settings packed by `getGPURasterEmbeddingProjectionParameterValues`:

| Field | Type | Description |
|---|---|---|
| `stretchRanges` | `readonly (readonly [number, number])[]` | `[low, high]` of the first three components, mapped to `[0, 1]` and clamped. Use `getRasterEmbeddingStretchRanges(eigenvalues)` for a two-sigma stretch. |

{/* /parameters */}

## `GPURasterEmbeddingZoneMean`

The mean embedding of each polygon, weighted by coverage and renormalized to unit length: a descriptor to
search with, or to compare zones. Pixels come from a `zoneRaster` (one id per pixel, weight one) or from
the complete output of `GPURasterFractionalCoverage`, so a
border pixel shared by two polygons counts toward each in proportion to its overlap. Sums are 96-bit
fixed-point integers added atomically, so they do not depend on thread order; the only rounding is the
conversion to float32. `output.meanLengths` is the length of the mean before renormalization, 1 when the
zone points one way and near 0 when its pixels cancel. A zone without usable weight is NaN.

Pass the whole producer output as `tuples: coverage`. `status.count` bounds the readable compact
prefix; tails are unspecified. Without candidate exhaustion, `requiredCount` counts required tuples,
and `overflow` means tuple output did not fit. With candidate exhaustion, `candidateOverflow` is nonzero
and `requiredCount` is the sentinel `0xffffffff`: the true required tuple count is unknown, so this
sentinel is not a tuple-capacity request. Increase the candidate budget and rerun this route before
sizing tuple output from the resulting count. `overflow` can still be zero on candidate loss.
`zoneValidity` is in the zone row domain; zero suppresses the corresponding zone's mean and weight. The reducer suppresses incomplete means and weights as NaN
when these controls indicate loss. `zoneValidity` must occupy a different physical buffer from
writable means/weights, even when byte ranges would be disjoint. A count-only tuple input is appropriate
only for externally certified complete tuples.

```ts
import {
  GPURasterEmbeddingZoneMean,
  GPURasterFractionalCoverage
} from '@luma-contributors/analysis/raster-analysis';
import type {GraphDataView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
declare const graph: GPUCommandGraph;
declare const coverage: ConstructorParameters<typeof GPURasterFractionalCoverage>[0]['output'];
declare const pixelCount: number, zoneCount: number;
declare const vectors: GraphDataView<'float32'>;
declare const means: GraphDataView<'float32'>;
declare const weights: GraphDataView<'float32'>;
graph.add(new GPURasterEmbeddingZoneMean({
  pixelCount, dimensions: 64, zoneCount, vectors, tuples: coverage,
  output: {means, weights}
}));
```

## `GPURasterEmbeddingPyramidLevel`

The unit-vector-mean overview. The generic mean overview (`GPURasterOverview`, `gdaladdo -r average`) is wrong
for these data: on raw int8 values it averages a nonlinear code, and on decoded vectors the mean of unit
vectors is shorter than one, which biases later dot products. AlphaEarth's own rule is to average the
decoded vectors and renormalize to unit length; this contributor does that for each footprint (partial
footprints at odd edges, scale 1 to 16 per axis) from either `vectors` or the packed `quantized` input.
`output.meanLength` and `validCount` say how coherent and how complete each footprint was.

Compute each overview from the original vectors, or request `output.vectorSums` and
`output.validCount` and pass that pair to the next level as
`aggregation: {vectorSums, validCount}`.

Give exactly one input mode: `vectors`, `quantized`, or `aggregation`. Aggregation sums contain
`sourceWidth * sourceHeight * dimensions` float32 components; counts contain one uint32 per child
pixel. Original-pixel counts must total at most 2^32 - 1 in each output footprint. Every level
retains the 1–16 scale limit per axis and 1–128 dimensions; sums/counts allow arbitrarily many
levels within the count and storage limits. Chaining preserves original-pixel weights up to
float32 summation rounding. Feeding normalized overview vectors into `vectors` gives each child
equal weight and loses both support size and concentration: `[east, east, north]` becomes
`(east + north) / sqrt(2)` after two scale-two reductions, instead of `(2 east + north) / sqrt(5)`.

An empty footprint has sums zero, count zero, mean length NaN and vector validity 0. An exactly
cancelling footprint has sums zero, a positive count, mean length zero and vector validity 0.
Its normalized vector is NaN, but its sums/counts remain usable for the next level. Do not use
the child's vector validity as the aggregation mask: that would discard cancellation support.
An explicit aggregation mask excludes whole child footprints.
Normalization scales by the largest absolute sum component before computing the squared norm.
For sums `[1, 0]` and `[-1, 2^-80]` with one supporting pixel each, the result retains count 2,
sum `[0, 2^-80]`, valid north direction `[0, 1]` and mean length `2^-81`; squaring that mean
directly in float32 would incorrectly classify it as cancellation. Sizes and nested aggregation/output
port maps are captured at construction, while GPU views retain their per-frame contents.

Writing an overview back as int8 needs the inverse of the decoder,
`q = sign(v) round(127.5 sqrt|v|)`, provided by `GPURasterEmbeddingQuantize` (nearest-even rounding with saturation).
