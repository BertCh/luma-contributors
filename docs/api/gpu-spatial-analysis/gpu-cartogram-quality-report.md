# GPUCartogramQualityReport

Import `GPUCartogramQualityReport` and `getGPUCartogramQualityReportParameterValues` from
`@luma-contributors/analysis/gpu-spatial-analysis`.

{/* lens:GPUCartogramQualityReport */}

## Inputs for `GPUCartogramQualityReport`

Pass the original and moved polygon hierarchies in `before` and `after`, with one feature per row
in the same order. Each side has its own vertex and offset views, so callers can pass densified or
independently produced output polygons. Each polygon starts with a shell followed by holes in
either winding. The rings close implicitly. Both sides share one planar spatial context.
Coordinates must be zero or finite normal float32 values with magnitude at most 1e9. Begin each
offset column at zero and terminate it at the child count. Each feature and polygon needs at least
one child, and each ring needs at least three vertices.

Pass physical output views through `output` and add the contributor with `graph.add(new
GPUCartogramQualityReport(props))`. Use
`getGPUCartogramQualityReportParameterValues(positionScale)` to fill a float32
`GPUParameterBuffer`. Its one word is a positive distance between 2⁻³⁰ and 2e9 in the polygon
coordinate units. A caller can rewrite input contents between submissions. View lengths, grid
sizes, pair capacity and optional-port presence are fixed at construction.

- **Area error** uses the absolute relative difference between moved area and the target. Each
  target is the feature's share of positive finite weights in [1e-12, 1e12] multiplied by the
  summed original area over eligible features. Eligibility requires an original area of at least
  1e-16. The reporter accumulates signed shoelace products from the input float32 coordinates,
  subtracts holes before rounding the net area, and uses a filtered determinant with an exact
  fallback for centroid moments. The reporter evaluates the relative error from exponent-scaled
  cross-products so a tiny target remains measurable. A certified, collapsed moved polygon with
  zero algebraic area scores 1. The mean and maximum use finite area errors with equal weight per
  region.
- **Shape error** aligns centroids and scales each footprint to unit area. A per-region
  `shapeGridSize × shapeGridSize` cell-center grid covers both aligned footprints. The score is
  symmetric-difference occupancy divided by the sum of both occupancies, in [0, 1]. The default
  grid side is 32.
- **Position error** is centroid displacement divided by `positionScale`. It expresses movement in
  caller-chosen distance units and can exceed one.
- **Paper statistics** are optional in `output.paper`. Polygons correspond by ordinal within
  each feature. If any feature has unequal polygon counts, both scores are NaN and both counts
  are zero. `totalShapeError` sums one minimum Hamming score per corresponding polygon over
  bounded integer cell shifts in both axes. The radius defaults to min(8, grid side −
  1). The two sampled footprints keep their full occupancies when shifted. The output approximates
  the continuous translation minimum of Table 1 and covers the complete discrete shift range when
  the radius is grid side − 1. `relativePositionError` averages the smallest angular change of
  usable unordered polygon-centroid pairs, including pairs within one feature, and divides by π. `shapeValidCount` and
  `positionPairCount` give the populations. A statistic without any usable samples is NaN. [Gastner
  et al., SI §4](https://arxiv.org/pdf/1802.07625#page=15)
- **Tissot distortion** accepts optional `deformationGradients` and requires `output.tissot` when
  supplied. Write Jacobian rows as `[dX/dx, dX/dy, dY/dx, dY/dy]`. Equal-area samples give the
  sample mean and maximum of `ln(major/minor)` and `2 asin((major-minor)/(major+minor))`, with the
  latter in radians. Scaled determinant products use an exact fallback for cancellation.
  `validCount` counts finite scores, `unresolvedCount` counts missing or singular samples, and
  `complete` is one when every gradient contributes. The aggregates represent the finite sample
  subset when completeness is zero. [Gastner et al., SI Eqs.
  34–35](https://arxiv.org/pdf/1802.07625#page=15)

The crossing pass assigns each nonzero edge to a cell in an adaptive uniform midpoint grid using
luma.gl's `GPUGridIndex`. Cell widths are at least twice the largest edge span. Intersecting edges
are local to the same or adjacent cells. The segment predicate tests proper intersections. At a
vertex contact the incoming edge owns the candidate and the four incident rays must alternate to
certify a transverse crossing. This preserves the count when either edge is subdivided at the
crossing. Tangencies, collinear shared borders, and containment are outside the crossing check.
Crowded cells can approach quadratic work.

Request zero retained rows to count crossings without allocating pair storage. Read only the first
`crossings.status.count` rows. A truncated list keeps the same lexicographic prefix as a larger
list. IDs refer to the starting vertex row in `after.positions`. `requiredCount` counts certified
crossings before truncation. `overflow` reports list truncation. `unresolvedCount` adds uncertified
candidate pairs and output regions that the geometry checks skipped. `complete` certifies the count
and full list when both loss flags are zero.

A metric that cannot be computed is NaN. Position and shape require both areas to be at least
1e-16. A region with a self-crossing, a nonadjacent overlapping edge, or an uncertified same-region
candidate has unavailable area, shape, and position scores. An empty sampled footprint pair has no
shape score. Invalid coordinates, empty parts, short rings, and regions exceeding the vertex cap
invalidate only their own regions when the hierarchy is safe to traverse. A structurally unsafe
hierarchy prevents traversal of that side. `validity` is one where all three region metrics are
available, `invalidCount` counts the remaining regions, and `approximation` is one for grid
sampling. Statuses are rewritten on each submission.

## Construction limits

| Allocation or work | Maximum |
| --- | ---: |
| Regions | 256 |
| Vertices in each input geometry | 8,192 |
| Vertices per region | 1,024 |
| Sides of the shape and topology grids | 128 |
| Shape grid cells times the total input vertex count | 16,777,216 |
| Retained crossing pairs | 65,536 |
| Shape-search shift per axis | The lesser of 32 and the shape grid side minus one |
| Corresponding polygons times shape grid cells times shift window area | 16,777,216 |
| Deformation gradients | 65,536 |

## Evidence for the paper statistics

The multipart fixture has a feature-level centroid-aligned Hamming score of 1. Its two polygon
translation minima sum to 0, and its single polygon-centroid pair has zero bearing change.
The translation-only test has nonzero displacement and zero bearing change. A second
fixture uses public-domain 2022 Census boundaries and 2016 electoral totals for Colorado, Utah, and
Wyoming. A controlled quarter-turn sets the expected mean relative position error to 0.5. The
complete 2018 benchmark requires the original paired maps and warp samples. This subset fixture
uses a controlled transform. [U.S. Census cartographic
boundaries](https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.2022.html)
· [2016 Electoral College results](https://www.archives.gov/electoral-college/2016) · [Gastner et
al., Table 1](https://arxiv.org/pdf/1802.07625#page=10)

{/* parameters: GPUCartogramQualityReport generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

## `GPUCartogramQualityReport` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUCartogramQualityReport`.

- Packer: `getGPUCartogramQualityReportParameterValues(positionScale)`, writes `GPU_CARTOGRAM_QUALITY_PARAMETER_LENGTH` (1) `float32` values.
  - `positionScale` (`number`)

{/* /parameters */}
