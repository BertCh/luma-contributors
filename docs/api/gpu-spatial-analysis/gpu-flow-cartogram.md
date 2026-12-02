# GPUFlowCartogram

Import `GPUFlowCartogram` and `GPUFlowCartogramOperation` from
`@luma-contributors/analysis/gpu-spatial-analysis`. The contributor deforms polygon or
multipolygon features through a shared planar flow. Each feature's target area is the total
original area multiplied by its share of the target weights. Identical input vertices
follow the same trajectories.

{/* lens:GPUFlowCartogram */}

## Geometry and density for `GPUFlowCartogram`

Supply packed `float32x2` world positions and `uint32` GeoArrow feature-to-polygon,
polygon-to-ring and ring-to-vertex offsets. Each offset view starts at zero and includes
a terminal offset. Each feature and polygon is nonempty. Rings close implicitly, have
at least three vertices and list shells first within polygons. Supply one `float32`
target weight in `[1e-12, 1e12]` per feature. Features form a non-overlapping coverage
with optional gaps. Each initial feature area must be at least `1e-6` square cells.
Pad the raster around the region of interest and sample shared edges consistently.
`edgeSubdivisionCount` supplies 1, 2 or 4 equally spaced samples per input edge and
defaults to 4. Sample 0 is the original edge start. Matching segments along shared
boundaries produce matching samples in reverse traversal order. The solver checks
the published polyline for proper crossings within and across rings.

The polygon route builds density from each target weight divided by the current
feature area and normalizes it by the covered-area mean. Uncovered fractions use the
mean. The first density phase uses the original shape. Each correction uses the
subdivided, moved shape. With up to 16 cells, eight features and 128 vertices in
the geometry entering a phase, the solver clips polygons to cells and mixes by
intersection area. Larger inputs or an explicit
`crossingCapacity` select the scanline rasterizer's cell-center assignment. Both routes
count positive-weight features without raster support. Fractional coverage also
reports features that share the same sole supporting cell.

An optional `densityRaster` supplies a packed `float32` buffer band in place of
polygon rasterization. Calibrated usable samples must be nonnegative, with positive
values in `[1e-12, 1e12]` and at least one positive usable sample. The band honors
validity and a float32 or NaN raw no-data marker. Missing cells use the mean of
usable samples. The band drives one flow. Feature weights still define area targets.

## Flow and bounds

The solver uses the mirrored density and `GPUFFT2D` to solve a discrete Neumann
Poisson problem for a steady face flux. Velocity divides this flux by the density as
it interpolates toward its mean. Each adaptive trial compares one midpoint step with
two half steps. It accepts the refined trajectory when the maximum coordinate
difference is at most 0.002 cells and displacement on each axis is at most 0.5 cells.
Rejected trials shrink the step and consume one attempt. When a polygon flow reaches
unit time above the area tolerance, the solver can rerasterize the moved geometry,
halve its smoothing blend and continue the vertex and cell-center trajectories.

Use a planar axis-aligned raster affine with positive column steps and signed row
steps. Both sides must be powers of two in `[2, 1024]`. Absolute pixel steps are
in `[1e-12, 1e12]` with at most a 16:1 aspect ratio. Each absolute corner origin
must be at most 1,048,576 cells from zero. Use local projected coordinates to
retain float32 precision.

- The input vertex limit is 1,048,576. Polygon mode bounds `crossingCapacity` to
  `[2, 1048576]` and defaults the scanline budget to
  `min(positions.length * edgeSubdivisionCount * grid.height, 1048576)`.
  Omit it in caller-band mode.
- `maximumIterations` allows 0–512 attempts per flow and defaults to 96.
  `maximumCorrections` allows 0–5 additional polygon flows and defaults to five.
  In caller-band mode, omit `maximumCorrections` or set it to zero.
- The largest reflected complex plane holds `4 * width * height` rows of eight bytes
  each. Device storage limits also apply.

Use `graph.add(new GPUFlowCartogram(props))`. Import the eight `float32` words
from `getGPUFlowCartogramParameterValues(grid, options)` through `GPUParameterBuffer`.
The packer accepts `areaErrorTolerance` (0–0.5, default 0.05),
`minimumDensity` (1/1024–1 relative to the mean, default 0.05), `smoothing`
(0–1, default 0), and `maximumTimeStep` (1/256–1/4 of unit time, default 1/8).
Buffer contents and packed raster placement can change between encodings. Raster
shape, spatial context, budgets, capacities, band metadata, optional ports and
view layouts are fixed for a compiled graph.

## Outputs and status

Allocate `output.positions` as `positions.length * edgeSubdivisionCount` rows of
`float32x2`. Allocate `output.ringOffsets` as `ringOffsets.length` rows of `uint32`.
The output ring offsets equal the input offsets multiplied by `edgeSubdivisionCount`
and are zero for malformed geometry or affine. Reuse the input feature and polygon
offsets. Provide one `float32x2` `displacement` row per raster cell in world units
from the original cell center, in stored row order.
Provide one `uint32` `sourceFeatureRows` row per feature and one `float32`
`maxAreaError` row. The diagnostic measures the published float32 geometry and
reports the largest absolute relative difference between a moved area and its target.
Measured areas are float32. Totals and the cross-product difference are exact for
those measured areas and float32 weights up to the final division. A nonzero error
below normal float32 range is reported at the minimum normal value.

| Status field | Meaning |
| --- | --- |
| `validity` | 1 when the inputs define a usable flow, including a partial result at budget exit. |
| `iterationCount` | Attempted adaptive trials across all flows, including rejections. Uniform density requires zero trials. |
| `converged` | 1 when integration completed, area error is within tolerance and absence of proper crossings is certified. |
| `crossingDetected` | 1 when two published float32 edges cross in both interiors. An uncertifiable crossing check also clears convergence. |
| `iterationLimitReached` | 1 when a flow exhausts its attempt budget or polygon correction ends above tolerance. |
| `candidateOverflow` | 1 when the scanline rasterizer exceeds `crossingCapacity`. |
| `approximation` | 1 for a valid raster-discretized result. |
| `unresolvedCount` | Positive-weight features without usable raster support in the latest phase. Zero in caller-band mode. |

Every status has one `uint32` row. An invalid frame writes NaN positions,
displacement and area error and still writes the source rows and status. A budget
exit publishes the current geometry. A nonzero `unresolvedCount` stops further
correction and prevents convergence. Use a raster that resolves those features.
A completed caller-band flow can exceed the area tolerance with both convergence
and iteration-limit flags zero.

## `GPUFlowCartogramOperation`

`GPUFlowCartogramOperation` binds the same inputs, outputs and status by graph
value name, with declared `vertexCount`, `ringCount` and `featureCount`. Its optional density
band takes the graph value name of `values` and optional `validity`, plus the band
calibration and no-data metadata. See
[operation forms and CPU twins](../operation-forms-and-cpu-twins.md) for graph
compilation and execution.

The flow follows [Gastner, Seguy and More (2018)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5877977/).

{/* parameters: GPUFlowCartogram generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

## `GPUFlowCartogram` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUFlowCartogram`.

- Packer: `getGPUFlowCartogramParameterValues(grid, options?)`, writes `GPU_FLOW_CARTOGRAM_PARAMETER_LENGTH` (8) `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges

Parameter-buffer settings packed by `getGPUFlowCartogramParameterValues`:

| Field | Type | Description |
|---|---|---|
| `areaErrorTolerance` (optional) | `number` | Maximum acceptable relative area error per feature, from 0 to 0.5. Default 0.05. |
| `minimumDensity` (optional) | `number` | Floor relative to the mean source density, from 1/1024 to 1. Default 0.05. |
| `smoothing` (optional) | `number` | Initial blend with a separable three-tap binomial blur, from 0 to 1. Halved per correction. Default 0. |
| `maximumTimeStep` (optional) | `number` | Upper time step in the unit-time flow, from 1/256 to 1/4. Default 1/8. |

{/* /parameters */}
