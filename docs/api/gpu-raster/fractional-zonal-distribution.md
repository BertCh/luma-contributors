# GPURasterFractionalZonalDistribution

Computes coverage-weighted quantiles, population and reliability sample variance, and effective
sample support from the `(zoneId, cellId, fraction)` output of `GPURasterFractionalCoverage`.
The value band contains intensive cell observations. Statistical weights are coverage fractions times optional independent per-cell observation weights. Optional per-cell areas remain separate from those weights; there is no implicit conversion of cell totals into densities.

This is RS01's bounded planar distribution contract. All computation, sorting and grouping stays
inside the command graph. Construction does not submit GPU work or read data back to the CPU.
The input buffers or sampled textures and all outputs belong to the caller.

`GPURasterFractionalZonalDistributionOperation` and `CPURasterFractionalZonalDistributionOperation`
take logical graph value names and require buffer-backed bands. Gather a texture explicitly before
using either operation form.

## Inputs and shapes

| Property | Contract |
| --- | --- |
| `grid` | Raster dimensions and an invertible planar affine transform; area is the absolute affine determinant. The determinant and the maximum covered area must be representable in float32. |
| `input` | A buffer or sampled texture raster band, with an explicit channel for multichannel textures. Public conversion applies native nodata and masks before calibration and finite-value filtering; texture contents are read on every submission. |
| `zoneCount` | Dense source-zone rows, from 0 through 65,536. Empty zones retain their row. |
| `coverage` | The complete existing fractional-coverage output object: `zoneIds`, `cellIds`, `fractions`, `zoneValidity`, and `status.count`, `status.requiredCount`, `status.overflow`. Tuple capacity is 1 through 65,536; the active count may be zero. |
| `probabilities` | A float32 view of 1 through 32 probabilities. Values may change between encodings. Each must be finite and in `[0,1]`; invalid probabilities yield NaN and zero quantile validity. |
| `observationWeights` | Optional packed float32 cell column. Finite nonnegative reliability weights; zero excludes a cell from distribution statistics but retains its valid area. Negative/nonfinite weights invalidate the zone. Default one. |
| `cellAreas` | Optional packed float32 cell column. Positive finite areas in caller-declared units supplied by the caller, including geographic/geodesic areas. `coveredArea` and `validArea` use those same units; no automatic unit conversion occurs. Default absolute planar affine determinant, or ground area with `cellSizeMode`. Areas never silently become statistical weights. |
| `cellSizeMode` | `'uniform'` (default, planar coordinate units), `'geographic'` (degrees) or `'web-mercator'` (EPSG:3857 meters). The latter two multiply the default cell area by the grid-derived WGS84 midpoint ground-area scale (the product of local ground scales at the row midpoint, rather than an integrated geodesic cell area), so `coveredArea` and `validArea` are ground square meters. The row edges are read from `parameters` (slots 1 and 5, plus word 9 when word 8 is `2`) on every encoding when it is given, else baked from `grid.affine`. Needs an axis-aligned grid; rejected together with `cellAreas`. The mode is compile-time. |
| `parameters` | Optional. The per-frame georeference view given to `GPURasterFractionalCoverage` (`getGPURasterFractionalCoverageParameterValues`). Without `cellAreas`, the cell area is then read from it on every encoding as the absolute determinant, so the area outputs follow a georeference repacked for another cell size. With neither `cellAreas` nor `parameters` the cell area is the determinant of `grid.affine` fixed at compile time. |
| `quantileMethod` | `'exactextract'` (default) distinct-value interpolation, or `'inverse-cdf'` without interpolation. Both sort the exact observed float32 values; neither bins a continuous range. |
| `output` | Caller-owned, nonaliasing buffers described below. |

For rebased geometry, pack
`getGPURasterFractionalCoverageParameterValues(absoluteGrid, {localOrigin})` and subtract
`localOrigin` from the original binary64 vertices **before** converting them to float32. Give the
same ten-word view to coverage and distribution: words 0–6 are relative origins, axes and area
determinant; word 7 remains ignored legacy padding; word 8 is `2`; word 9 restores absolute Y
for geographic/Web Mercator row areas. The no-options eight-word legacy layout remains accepted.
See the [shared clipping/area frame](./expansion.md#geometry-and-coverage).

Public coverage and patch-metrics packets retain the signed physical determinant of the original
affine in word 6. Clipping inverts the packed axes independently. The analysis-core resolver's
coordinate packet instead carries its packed-axes determinant and exposes `affineDeterminant`
separately.

Tuple buffers have matching capacities and only their active prefix is read. Fractions must be
finite and in `[0,1]`; zero contributes no observation. A `(zoneId, cellId)` pair must occur once.
Duplicates are rejected, including a duplicate carrying zero weight. Negative/nonfinite observation weights, nonpositive/nonfinite cell areas, or overflowing combined weights also invalidate the zone. Different zones may refer to
the same cell. Invalid source-cell IDs invalidate their zone; an out-of-range zone ID invalidates
all zones because its intended destination cannot be recovered.

The direct contributor and both operation forms capture documented fields by name, including
inherited and non-enumerable getters, once at construction. Required destinations must be present;
unknown quantile and cell-size options reject at construction. Changing the caller's descriptors
later does not retarget the captured views or logical graph names.

The input band, fractions, IDs, probabilities, counts, validity and overflow words are read again on
every encoding. There is no prepared cache to invalidate. Sizes, calibration and the grid affine
are captured at construction. The grid snapshot includes a copy of the affine tuple. Supply
`parameters` when the coverage georeference is rewritten between encodings so the cell area follows
the updated packet.
Prepared coverage may also supply `status.candidateOverflow`; both operation forms preserve this
optional input and suppress dependent results when it is nonzero. `requiredCount` must equal
`count`, which must fit the tuple capacity. Coverage status inputs (`count`, `requiredCount`,
`overflow` and optional `candidateOverflow`) must each contain at least one word. Only the first
logical word is read, including for offset views; spare words do not affect completeness.
Ground modes check both packed cross-axis words on every run, suppressing all affected results
when nonzero; a later aligned frame restores validity.

## Outputs and definitions

For valid cells of one zone, let `w` be coverage fraction times observation weight, `W = sum(w)`, `W2 = sum(w*w)`,
`mean = sum(w*x)/W`, and `M2 = sum(w*(x-mean)^2)`.

| Output | Shape | Meaning |
| --- | --- | --- |
| `mean` | `zoneCount` float32 | Coverage-weighted mean. |
| `populationVariance` | `zoneCount` float32 | `M2/W`; zero for singleton or constant observed values. |
| `sampleVariance` | `zoneCount` float32 | Reliability-weighted correction `M2/(W-W2/W)`. NaN with fewer than two observed source cells or a nonpositive denominator. Fractions are not frequency counts. |
| `effectiveSampleSizes` | `zoneCount` float32 | Kish effective support `W*W/W2`; zero without observations. This measures weight concentration, not independent spatial information or inferential degrees of freedom. |
| `weightSum`, `squaredWeightSum` | `zoneCount` float32 each | `W` and `W2`, computed from individual source cells before equal values are grouped. |
| `coveredArea`, `validArea` | `zoneCount` float32 each | Sum of fraction times the corresponding cell area, over all accepted cells or only finite unmasked values. Zero observation weight does not remove valid area. Nodata remains visible as missing support. |
| `quantiles` | `zoneCount * probabilities.length` float32 | Zone-major quantiles: `zone * probabilities.length + probabilityIndex`. |
| `quantileValidity` | Same shape, uint32 | One for a valid finite quantile, otherwise zero. |
| `validity` | `zoneCount` uint32 | One for a complete zone with supported finite mean/population results. Sample variance additionally needs sufficient sample support. |
| `status` | `zoneCount` uint32 | Bit mask below; overwritten on every encoding. |
| `zoneStatus` | `zoneCount` uint32 per requested field | Optional named flag columns derived from `status`. |

A complete empty/all-nodata zone has zero support and area sums as appropriate, NaN distribution
statistics and zero validity. Incomplete or malformed coverage yields NaN numeric outputs and zero
validity, so a truncated set of tuples cannot appear to be a complete distribution.

### Mean and variance recovery

The GPU normally recovers the weighted mean from the centered float32 sum. For a complete zone
with finite positive support and a finite provisional mean, it switches to exact significand
accumulation if a centered weighted product falls below the normal float32 range or if the
reconstructed mean falls within the cancellation bound based on stripe length and reduction depth.
The recovery pass sums exact products of the uncentered stored binary32 values and weights.
It divides by the exact sum of those weights and publishes the rounded float32 word directly,
including subnormal results. An exactly balanced first moment in this path produces positive zero.

Near cancellation, if recovery changes the mean word or the centering round trip loses an
observation, the variance reducers subtract the recovered mean from each original value. The CPU
route keeps its float64 calibration and weights, uses exact binary64 significands near mean
cancellation, and applies the same centering round-trip check. The CPU operation has no GPU-specific
tuple, zone or probability caps.

For underflow recovery around a nonzero anchor, the GPU can use the recovered mean offset even
when the reported mean rounds to the anchor. If a value distinct from the reported mean has a
zero anchored residual, the GPU sets `nonFiniteResult` and clears moment and quantile validity.
For example, values `[-1, -1+2^-23, 1, 1+2^-23]` with weights `[2^-120, 2^-120, 1, 1]` hit this
guard. The guard detects zero residuals only. Nonzero residuals remain subject to float32 rounding.

When weighted squared deviations risk underflow, the GPU reduces them under a shared power-of-two
exponent and divides the reduced moment once per estimator. This preserves a representable
variance even when the unscaled second moment rounds to zero.

### Quantile convention

By default quantiles match the **exactextract 0.3.0 distinct-value histogram convention**. Equal finite values
are grouped and their combined coverage/observation weights added. For `m` sorted distinct values, group weight `g[j]`,
and cumulative weight strictly before group `j`, plotting positions are
`p[j] = j*g[j] + (m-1)*cumulativeWeightBefore[j]`. The requested position is `q*(m-1)*W`.
Linear interpolation occurs between adjacent plotting positions. A singleton distinct value is
returned for every valid probability; endpoints return the observed minimum and maximum.

This convention differs from an inverse empirical CDF and from applying unweighted type-7
quantiles to replicated cells. Grouping equal values affects quantiles, but does **not** collapse
source cells when calculating `W2`, sample variance or effective support. The reference generator
calls the external library directly rather than reimplementing its quantile algorithm.

`quantileMethod: 'inverse-cdf'` selects the first distinct value whose cumulative positive weight
reaches `q*W` for interior probabilities. For either method, the GPU and CPU select the observed
maximum at `q=1` in a valid zone, even when the tiny weight at that value leaves the rounded
cumulative total unchanged. Endpoints use finite positive-weight observations.

Direct exactextract `weighted_mean` and `weighted_variance`, NumPy 2.2.6
`quantile(method='inverted_cdf', weights=...)`, and `cov(aweights=...)` are executed by
`raster-round-two.py`.

### Status bits and named flags

The contributor and both graph operations require the packed per-zone `output.status` destination.
Supply any subset of `output.zoneStatus` fields to also receive those flags as separate columns.
For the command contributor, each field is a caller-owned packed `uint32` view with exactly
`zoneCount` rows. The named columns can occupy disjoint subviews of one allocation. For either
graph operation, each field names a distinct graph value with the same format and length. Each
requested column is overwritten with 0 or 1 on every submission. The standalone array function
returns the packed `status` array.

| Mask | Packed constant | `output.zoneStatus` field | Set when |
| --- | --- | --- | --- |
| 1 | `INCOMPLETE_COVERAGE` | `incompleteCoverage` | Upstream tuple or candidate overflow, inconsistent active and required counts, failed source-zone validity, or an unsupported ground-area frame. |
| 2 | `INVALID_TUPLE` | `invalidInput` | Invalid tuple or duplicate cell within the zone. An out-of-range zone ID sets this flag for every zone. |
| 4 | `NO_VALID_SUPPORT` | `noValidSupport` | No finite observation has positive combined weight. |
| 8 | `INSUFFICIENT_SAMPLE_SUPPORT` | `insufficientSampleSupport` | Fewer than two observed source cells or a nonpositive reliability sample divisor. A valid singleton can still have valid population results. |
| 16 | `NON_FINITE_RESULT` | `nonFiniteResult` | A moment, support value or area exceeds the route's finite range, or the GPU detects a zero anchored variance residual for a value distinct from the reported mean during underflow recovery. |

The masks are exported as `GPU_RASTER_FRACTIONAL_ZONAL_DISTRIBUTION_STATUS`. The public
`RasterFractionalZonalDistributionZoneStatus` type describes the named destinations.
Invalid probabilities are represented by `quantileValidity`, independently of valid moment outputs.

## Example

The output buffers are allocated by the application. `coverage` is the output of an earlier
`GPURasterFractionalCoverage` producer in the same graph.

```typescript
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPURasterFractionalZonalDistributionProps} from '@luma-contributors/analysis/raster-analysis';
import {GPURasterFractionalZonalDistribution} from '@luma-contributors/analysis/raster-analysis';

declare const grid: GPURasterMetadata;
declare const observationBand: GPURasterBand;
declare const zoneCount: number;
declare const coverage: GPURasterFractionalZonalDistributionProps['coverage'];
declare const probabilities: GraphDataView<'float32'>;
declare const mean: GraphDataView<'float32'>;
declare const populationVariance: GraphDataView<'float32'>;
declare const sampleVariance: GraphDataView<'float32'>;
declare const effectiveSampleSizes: GraphDataView<'float32'>;
declare const weightSum: GraphDataView<'float32'>;
declare const squaredWeightSum: GraphDataView<'float32'>;
declare const coveredArea: GraphDataView<'float32'>;
declare const validArea: GraphDataView<'float32'>;
declare const quantiles: GraphDataView<'float32'>;
declare const quantileValidity: GraphDataView<'uint32'>;
declare const validity: GraphDataView<'uint32'>;
declare const status: GraphDataView<'uint32'>;
// Moment, area, validity and status outputs each have zoneCount rows.
// probabilities contains [0.25, 0.5, 0.75]. Quantile outputs need zoneCount * 3 rows.
graph.add(new GPURasterFractionalZonalDistribution({
  grid,
  input: observationBand,
  zoneCount,
  coverage,
  probabilities,
  output: {
    mean,
    populationVariance,
    sampleVariance,
    effectiveSampleSizes,
    weightSum,
    squaredWeightSum,
    coveredArea,
    validArea,
    quantiles,
    quantileValidity,
    validity,
    status
  }
}));
```

## Partition and numerical limits

For tiled inputs, prepare an explicit tuple union with disjoint cell cores and cell IDs rebased to
the explicitly assembled value band. Exclude halos. This operation does not merge source chunks
or tile summaries. Never average tile quantiles: the combined weighted histogram is required.
Repeated source cells are rejected to protect support and area accounting.

GPU radix sorting produces deterministic `(zone,value,cell)` order; moments use a centered,
two-pass calculation to avoid subtracting two large raw second moments. A separate GPU pass
materializes centered observations before reduction, preventing backend arithmetic reassociation
from restoring a large baseline inside the residual calculation. The sample variance uses a scaled
sum of distinct weight products, `2 * sum(i<j, w[i]*w[j]) / W`, when the ordinary subtraction risks
cancellation or squared weights exceed the normal arithmetic range. The published `W` and `W2`
still come from the individual weights. When the squared total overflows or the sum of squares is
too small for normal float32 arithmetic, Kish support is computed from weights divided by `W`.
Float32 reductions can still lose small contributions. A nonpositive sample denominator reports
insufficient support, and non-finite published moments or weight sums set bit 16.

The tuple/zone/probability bounds are implementation limits, not a measured throughput promise.
Per-zone moment scans stripe sums across 256 local partials and reduce a fixed tree to limit float32 accumulation drift; the scan itself is serial. Each quantile scans its zone's exact distinct-value histogram. A large skewed
zone with 32 quantiles can dominate execution. Every pass respects the default eight-storage-buffer
limit; sort scratch is graph-owned and proportional to tuple capacity. There is no claim of a
browser speed advantage or production-scale envelope until dedicated GPU measurements are recorded.

First-moment recovery uses 288 bytes of integer arrays per active invocation and one additional
walk of the affected zone. `estimatedCommandNodeCount` is a construction-time upper bound that
includes the raster-band and sort allowances and one publication node per requested named flag.

## Reference and verification

The pinned generator is
`modules/analysis/test/oracles/fractional-zonal-distribution.py`, using Python 3.12,
exactextract 0.3.0, NumPy 2.3.4 and Shapely 2.1.2. Direct `exact_extract` calls provide quantiles,
mean, population variance and coverage count. `numpy.cov(aweights=coverage, ddof=1)` independently
provides sample variance; sum/dot composition provides effective support. Geometry fixtures use
exactly representable planar strips and a partial polygon with a hole.

Tests cover repeated values, unequal weights, singleton/empty/all-nodata zones, tiny positive
support, large offsets with small variance, malformed/duplicate tuples, capacity exhaustion,
source triangulation failure, per-frame updates, overlapping zones and explicit disjoint tile
composition. Node kernel audits and numerical GPU parity are separate checks.

References: [exactextract operations](https://isciences.github.io/exactextract/operations.html),
[version-pinned histogram integration](https://github.com/isciences/exactextract/blob/v0.3.0/src/raster_stats.h),
[version-pinned quantile implementation](https://github.com/isciences/exactextract/blob/v0.3.0/src/weighted_quantiles.cpp),
[exactextract 0.3.0](https://pypi.org/project/exactextract/0.3.0/).

## Executable examples

These examples use explicit synthetic inputs and expose real GPU graph captures.

### GPURasterFractionalZonalDistribution

{/* lens:GPURasterFractionalZonalDistribution */}

::lens{scenario=gpu-raster.raster-fractional-zonal-distribution rung=graph}
