# Flow models on origin-destination aggregation

Import from `@luma-contributors/analysis/gpu-network`.

Two contributors that work on zone-level flows: a parameter-free model that predicts flows from
populations and distances, and a kernel smoother for observed flows. Both are reference-tier: work
grows with the cube of the zone count, and construction rejects more than 1024 zones.

Both take zone centroids, planar or great-circle (`spatialContext`). Their inputs match what
`GPUFlowAggregation` writes: `zoneOutWeights` is the `outflows` of the radiation model when the
aggregation runs with `excludeSelfFlows: true` (`T_i` is the trips that leave zone `i`; without the
option the zone totals also count trips that stay inside it), and the
smoother reads `flowOriginZoneIds`, `flowDestinationZoneIds` and `flowWeights` directly, with
producer status `{count, overflow, pairOverflow}` (and `candidateOverflow` when available).
`status.count` bounds the readable compact pair prefix; forward both candidate-loss words when present.

## `GPURadiationFlowModel`

The radiation model (Simini, Gonzalez, Maritan and Barabasi, Nature 2012). A trip leaving zone `i`
is absorbed by zone `j` with probability `m_i n_j / ((m_i + s_ij)(m_i + n_j + s_ij))`, where `m_i`
and `n_j` are the populations of the origin and destination and `s_ij` is the population of the
zones strictly nearer to `i` than `j`, excluding both. The output is `T_i` times that probability,
the expected flow, laid out `flows[i * zoneCount + j]` with a zero diagonal. It draws no random
integers, unlike scikit-mobility's `Radiation.generate`.

For a tiled radiation model supporting up to 4,096 zones, use
[`GPUScalableRadiationFlowModel`](../gpu-spatial-analysis/movement-semantics.md#gpuscalableradiationflowmodel)
from `@luma-contributors/analysis/gpu-spatial-analysis`.

| Prop | Meaning |
| --- | --- |
| `positions`, `populations`, `outflows` | One row per zone. `outflows` is `T_i`, the trips leaving each zone, not counting trips that stay inside it |
| `normalization` | `'none'` (default), or `'finite-size'`, which divides by `1 - m_i / M` so each row sums to `T_i` when no two destinations are at the same distance from the origin (with a tie the row sum can differ: zones at x = 0, -1, +1 with unit populations and `T_0` = 10 give 7.5 to each of the other two); evaluated as `M / (M - m_i)` with `M - m_i` summed over the other zones, so an origin holding nearly all of the population keeps its outflow |
| `output.flows` | `zoneCount^2` rows |

Positions must be valid in the chosen spatial context. CPU radiation rejects invalid zone
coordinates with the zone index. Resident invalid coordinates invalidate all origin rows:
`output.status.invalidInput` has one uint32 word per origin, off-diagonal flows become NaN and the
diagonal remains zero. The GPU operation exposes this as the optional named destination
`output.invalidInput` (`zoneCount` uint32 rows), lowered to the resident `output.status.invalidInput`.
Valid CPU operation calls requesting `output.invalidInput` receive a zero word per origin; invalid
CPU centroids still throw with the zone index. Operation names, options and spatial context are
captured at construction. In JavaScript, an explicit `normalization: null` resolves to `'none'`,
as does omission, in both graph operations and the resident/pure CPU forms. Other values outside
`'none'` and `'finite-size'` are rejected. Finite-size normalization independently sums the population outside the
origin, avoiding subtraction cancellation when the origin holds nearly all population.
Positions are planar context units or longitude/latitude degrees; populations and outflows are
nonnegative population and trip weights, and flows have the outflow unit.

Ties in distance: zones at exactly the distance of the destination do not count in `s_ij`.
Implementations that sort by distance count one of two tied zones and not the other, so they differ
there.

Verified against a hand-computed three-zone case, against a binary64 reference that sorts the
zones per origin and takes a prefix sum of population (a different route from the kernel), and
against the closed-form row sum `T_i (1 - m_i / M)`. scikit-mobility was not run.

{/* lens:GPURadiationFlowModel */}

## `GPUKernelFlowSmoothing`

`GPUKernelFlowSmoothing` computes a Nadaraya–Watson mean using the product of two adaptive
Gaussian zone kernels, one for each endpoint.

1. The neighbourhood of zone `i` is every zone within the smallest distance `h_i` at which the
   `locationWeights` of the zones within `h_i` (zone `i` included) sum to at least
   `neighborhoodSize`. The radius includes the complete boundary shell. When float32 rounding
   could change whether the threshold is reached, the comparison uses the exact sum of the
   encoded finite weights.
2. The weight pass admits distances up to `1.000001 * h_i` to absorb float32 rounding between
   passes. Within that bound the Gaussian weight is `exp(-(d_ik / sigma_i)^2 / 2)` with
   `sigma_i = bandwidthRatio * h_i`. Distance-zero neighbours, including coincident zones, get
   weight one before any division. If the bandwidth underflows, the kernel retains the
   distance-zero weights.
3. Divide each row of Gaussian weights by its sum to get `W`. The result is `S = W M Wᵀ`,
   where `M` is the input flow matrix. Absent flows count as zero. The result includes the
   diagonal and pairs with overlapping neighbourhoods. Each pass scales the running sum by a
   power of two when a same-sign weighted addition would overflow, returns to unscaled
   accumulation once cancellation brings it back in range, and restores the scale after division.

The smoother generally changes total flow because the rows of `W` sum to one and its columns
need not. With zones at x = 0, 1 and 10, unit weights, `neighborhoodSize` 2 and `bandwidthRatio`
0.5, a flow of 100 within the middle zone sums to 125.3 after smoothing. A flow of 100 within
the far zone sums to 77.6.

At distinct centroids, a zero-size neighbourhood returns the input. When all zones are in each
neighbourhood and the Gaussian weights approach one, each smoothed entry approaches the overall mean.

[Guo and Zhu (2014), sections 4.1–4.4](https://vis.cs.ucdavis.edu/vis2014papers/TVCG/papers/2043_20tvcg12-guo-2346271.pdf#page=3)
reach the exact location-size threshold by taking a fraction of the boundary location (definition 2).
Their equations 2–3 calibrate Gaussian weights to the weighted location sizes. Equations 4–5 use
the endpoint product in a weighted flow sum for non-overlapping endpoint neighbourhoods.
Section 4.4 applies a separate flow selection for mapping.


| Prop | Meaning |
| --- | --- |
| `flows` | `{kind: 'matrix', matrix}` with `zoneCount^2` rows, or `{kind: 'pairs', originZoneIds, destinationZoneIds, weights, status: {count, overflow, pairOverflow}}` as written by `GPUFlowAggregation` (distinct pairs) |
| `locationWeights` | Weight of each zone in the neighbourhood size |
| `parameters` | Per-frame, `getGPUKernelFlowSmoothingParameterValues`: neighbourhood size, bandwidth ratio |
| `output.smoothed` | `zoneCount^2` rows |
| `output.radii` | Optional neighbourhood radius of each zone |

Pair imports with no producer use `{count, completeness: 'known-complete'}` only when those rows
are known complete. The standalone `count` view can contain additional rows, and only its first
word is read. Every named producer status view must contain exactly one uint32 row. Producer
status needs final `overflow` and available
`pairOverflow`/`candidateOverflow`; absent candidate evidence means unknown completeness unless
`status.completeness: 'no-candidate-loss'` explicitly guarantees it. When supplied,
`flows.status.complete` must also be nonzero to certify smoothing. Do not mark a bounded producer
as a known-complete import to bypass its loss flags.

Optional `output.status.complete` certifies the supplied pair population. With that port requested,
incomplete smoothing retains incumbent values and reports zero. Without it, incomplete input
suppresses the smoothed matrix with NaN. Dense matrix input is assumed complete. `radii` uses the
centroid distance unit; `smoothed` uses the input flow-weight unit and `locationWeights` determines
the unit of `neighborhoodSize`. `bandwidthRatio` is a fraction.

{/* lens:GPUKernelFlowSmoothing */}

{/* parameters: GPUKernelFlowSmoothing generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUKernelFlowSmoothing` parameters

Import from `@luma-contributors/analysis/gpu-network`: `GPUKernelFlowSmoothing`.

- Packer: `getGPUKernelFlowSmoothingParameterValues(settings)`, writes `GPU_KERNEL_FLOW_SMOOTHING_PARAMETER_LENGTH` (4) `float32` values.

Parameter-buffer settings packed by `getGPUKernelFlowSmoothingParameterValues`:

| Field | Type | Description |
|---|---|---|
| `neighborhoodSize` | `number` | Weighted size `p` of a zone's neighbourhood, in the unit of `locationWeights`: the nearest zones are taken until their weights sum to at least `p`. A value of 0 or less reproduces the input for distinct centroids. Coincident zones receive equal kernel weight under the tie rule. |
| `bandwidthRatio` (optional) | `number` | Gaussian standard deviation as a fraction of the neighbourhood radius: `sigma = ratio * radius`. Defaults to 0.5. |

{/* /parameters */}
