---
title: "GPU Spatial Analysis: Geometry utilities"
sidebar_label: "Geometry utilities"
description: "Geometry utilities contributors in @luma-contributors/analysis/gpu-spatial-analysis."
---


# Geometry utilities

Import from `@luma-contributors/analysis/gpu-spatial-analysis`.

Direct GPU classes are contributors: construct, then `graph.add`. Where a class accepts a
parameter buffer, update it with the matching `getGPU...ParameterValues` helper for per-frame values.
Operation forms below declare named graph inputs and outputs; see
[operation forms and CPU twins](../operation-forms-and-cpu-twins.md) for compilation and execution.

Use [`GPUFlowCartogram`](./gpu-flow-cartogram.md) to deform a planar polygon coverage toward
weighted target areas. It publishes moved vertices, raster cell displacement and area error.

Use [`GPUCartogramQualityReport`](./gpu-cartogram-quality-report.md) to compare original and
moved regions, measure their errors and identify transverse boundary crossings.

For equality after normalization, `GPUCanonicalGeometryEquality` and `GPUCanonicalPolygonEquality`
default to `toleranceMetric: 'per-coordinate'`. Select `'euclidean'` to match the distance metric of
[`GPUGeometryPredicates.equalsExact`](./operators-validity.md#gpugeometrypredicates).
Tolerance uses planar position units: displacement `(0.75,0.75)` passes a per-coordinate tolerance
of 1 but fails Euclidean tolerance 1. Canonicalization changes ordering policy independently of this metric.

## `GPUAbsolutePoseConsensus`

Estimate a rotation and translation from paired observations with outliers. Supply packed
`float32x3` source points in a local, right-handed Cartesian frame and one target per source row.
An optional `uint32` mask keeps rows with nonzero entries.

| Mode | Target | Fit |
| --- | --- | --- |
| `p3p` | `float32x2` pixels | World-to-camera pose with known intrinsics. Each draw uses three rows and reserves four hypothesis slots. |
| `dlt` | `float32x2` pixels | World-to-camera pose with known principal point and focal aspect ratio. Normalized DLT uses six rows and fits a common focal scale within `focalScaleRange`. |
| `rigid` | `float32x3` coordinates | Proper source-to-target motion in native units. Each draw uses three rows. The `GPUAbsolutePoseConsensus.fromRigidCorrespondences(props)` factory selects this mode. |

Pack the per-frame `uint32` parameter view with
`getGPUAbsolutePoseConsensusParameterValues(mode, settings)`. It contains
`ABSOLUTE_POSE_PARAMETER_LENGTH` words. `inlierThreshold` uses pixels for cameras and native
units for rigid fitting. Its float32 range starts at 2⁻⁶². Use
`getGPUAbsolutePoseConsensusMaximumInlierThreshold(correspondenceCount)` for the upper bound,
and pass the same row count to the packer. Omitting the count packs for the largest supported
row count. Camera intrinsics use right/down/forward axes and pixel principal point coordinates.

Set `hypothesisCount` for the expected outlier and mask rates. `seed` and `scenario` key replayable
draws with distinct rows within each sample. A draw with masked or nonfinite rows is unavailable.
Degenerate samples can leave empty slots. Normalized DLT needs a numerically full-rank,
noncoplanar sample. The default `hypothesisBatchSize` is `min(256, hypothesisCount)`.

Each slot is scored against all correspondences by the sum of squared residuals truncated at the
squared threshold. A residual strictly below the cutoff is an inlier. Nonpositive camera depth
adds the full truncated cost. Masked and nonfinite rows add zero cost and have zero inlier flags.
Candidates need at least the sample size in inliers. Ties favor more inliers, then the earliest
slot. Improving batch winners enter local optimization. A final camera pass uses componentwise
Cauchy Levenberg–Marquardt on the frozen radial inlier set. Rigid refinement recenters the
current consensus and fits a proper rotation with Horn's quaternion method.

Allocate distinct caller-owned buffers for the following outputs. Add the contributor with
`graph.add(producer)`. All fit stages execute on the GPU. Input and parameter contents can change
between submissions, and view shapes and budgets are fixed at construction.

| Output | Layout and meaning |
| --- | --- |
| `transform` | 13 `float32` words: `[r00, r01, r02, tx, r10, r11, r12, ty, r20, r21, r22, tz, focalScale]`. Camera projection uses `R * source + translation`, with each focal length multiplied by `focalScale`. The scale is one for P3P and rigid. |
| `inliers`, `inlierCount` | One `uint32` flag per correspondence and one exact `uint32` count. |
| `truncatedCost`, `validity` | One `float32` cost and one `uint32` validity word. A failed solve writes NaN transform and cost and zero flags, count, validity and status. |
| `status` | One `uint32` each for `iterationCount`, `converged` and `iterationLimitReached`. A valid pose survives budget exhaustion with `converged = 0` and `iterationLimitReached = 1`. |
| `hypotheses` | Optional raw transforms, counts and costs in slot order. Empty slots have NaN transform and cost and zero count. Optional `sampleRows` holds `hypothesisCount * sampleSize` row IDs in draw order. |

`maximumIterations` defaults to 24 and counts attempted refinement steps. Local search uses up
to half the budget, with one attempt when the budget is one. Final refinement can use all
remaining attempts. A zero budget publishes the best raw hypothesis. Scratch and supported
problem sizes depend on storage binding sizes, uint32 dispatch indexing and the graph node
limit. Initial score scratch uses two words per scored slot per 64-row correspondence tile.
Use a nearby Cartesian origin for float32 precision.

The solver uses Grunert's P3P, normalized Direct Linear Transform, Horn's quaternion absolute
orientation and locally optimized RANSAC. Its camera refinement and score batching adapt the
MIT-licensed Rigi implementation.

{/* lens:GPUAbsolutePoseConsensus */}

{/* parameters: GPUAbsolutePoseConsensus generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUAbsolutePoseConsensus` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUAbsolutePoseConsensus`.

- Packer: `getGPUAbsolutePoseConsensusParameterValues(mode, parameters)`, writes the `uint32` parameter view.
  - `mode` (`GPUAbsolutePoseConsensusMode`)

Parameter-buffer settings packed by `getGPUAbsolutePoseConsensusParameterValues`:

| Field | Type | Description |
|---|---|---|
| `inlierThreshold` | `number` | Pixels for cameras. Native coordinate units for rigid registration. |
| `correspondenceCount` (optional) | `number` | Row count for the threshold bound. Omit to pack for any supported row count. |
| `seed` (optional) | `number` | Counter stream key. |
| `scenario` (optional) | `number` | Counter stream scenario key. Assign distinct scenarios to independent uses. |
| `tolerance` (optional) | `number` | Relative objective and absolute step tolerance for refinement. Default 1e-5. |
| `camera` (optional) | `{ focalLengthX: number; focalLengthY: number; principalPointX: number; principalPointY: number; }` | OpenCV pixel intrinsics. Required for P3P and DLT. DLT fits one common focal multiplier. |
| `focalScaleRange` (optional) | `readonly [number, number]` | Inclusive bounds on the DLT focal multiplier, also enforced during LM. Default [0.2, 5]. |

{/* /parameters */}

## Build hulls from points

<a id="hull-construction"></a>

For planar point sets, use `GPUGroupConvexHull` for an enclosing convex ring, or `GPUConcaveHull`
and `GPUGroupConcaveHull` for an alpha-complex area hull: retain Delaunay triangles with
`maximumCircumradius` in planar position units. Triangle and directed boundary-edge rows retain
original source point indices; `triangleValidity` and `edgeValidity` mask their fixed reservations.
The area hull may have holes and disconnected components; isolated points and collinear sets
produce no area boundary. `status.converged` must pass before consuming it. The grouped packed
route has separate triangle/edge ranges; see [group outlines and output limits](../gpu-raster/expansion.md#group-outlines-and-recipes).

For ratio-based erosion instead, use [`GPURatioConcaveHull`](../gpu-geometry-refinement.md):
`ratio` is a fraction in `[0,1]`, not a radius. It removes exposed Delaunay triangles in parallel
rounds, so it can retain different triangles from GEOS's largest-first erosion. See that guide
for hole policy, bounded status and input restrictions. For an existing valid planar polygon,
[`GPUSubdividePolygons`](../gpu-geometry-refinement.md) produces bounded convex pieces rather than
a new point-set hull. The [geometry refinement examples](./geometry-refinement-lenses.md#gpuratioconcavehull)
include ratio erosion; historical C10 hull examples remain reachable at the
[raster-expansion URL](../gpu-raster/expansion.md#operations-and-contracts).
For a polygon interior mesh, go to [constrained Delaunay triangulation](#constrained-delaunay-triangulation).

### `GPUOutlineGeometry`

Compact output layouts are opt-in; offsets and counts describe only emitted geometry. Position
addressing is at most 2,147,483,647 and candidate/fragment word counts must fit uint32.

Builds round-joined triangle outlines around points, lines or polygon rings at a fixed distance, for drawing only.

::lens{scenario=gpu-spatial-analysis.outline-geometry rung=result caption="Grey: 51 Chicago parks · blue: 100 m outline triangles, overlaps not unioned"}

Buffer-like outline geometry for drawing (turf `buffer` and `lineOffset`, PostGIS `ST_Buffer` as a
picture). Props: `positions`, `geometryType` (`'points'`, `'lines'` or `'polygons'`; lines take `lineOffsets`, polygons the four-level
`featureOffsets`, `polygonOffsets` and `ringOffsets`), `spatialContext` (omitted is planar; `{coordinateSpace: 'longitude-latitude', metric:
'great-circle'}` gives meters on a sphere of `sphereRadius`, default the mean Earth radius; this replaces
the removed `coordinateSystem` and `radius` props, and other contexts throw), `joinSegments` (default 16),
`parameters` (`getGPUOutlineGeometryParameterValues({distance})`) and `output.positions`. The default fixed-stride layout writes a
non-indexed triangle list with exactly `positions.length * getGPUOutlineGeometryVerticesPerInput(joinSegments)`
vertices: per input vertex a round-join disc fan plus a quad to the next vertex, with unused triangles
degenerate. Fixed-stride output has no capacity or overflow. With `output.layout: 'compact'`,
`vertexOffsets` and status delimit the emitted triangle vertices; `sourceRows` is optional.
Compact capacity overflow retains a bounded prefix and reports required counts. Overlaps are not unioned, so it is for drawing only;
queries use `dwithin` and `GPUBufferSelection`. Spherical mode converts meters with each vertex's local
east and north scale (equirectangular, not geodesic; wrong near the poles and across the antimeridian).
It measures distance, so `local-lambert-equal-area` frames throw. There are no negative buffers. A one-sided offset line is [`GPUOffsetCurve`](#gpuoffsetcurve-and-gpuvertexsnap).

Pass optional `spatialContext` to `getGPUOutlineGeometryParameterValues(settings)` to warn on short `distance` values; see [Precision of longitude/latitude positions](./concepts.md#precision-of-longitudelatitude-positions).

#### How it computes

{/* lens:GPUOutlineGeometry */}

::lens{scenario=gpu-spatial-analysis.outline-geometry rung=datum datum=0 caption="Park vertex 0, the first corner of Winnemac Park"}

::lens{scenario=gpu-spatial-analysis.outline-geometry rung=formula caption="Each outline vertex is the input vertex plus distance along a join direction"}

::lens{scenario=gpu-spatial-analysis.outline-geometry rung=kernel caption="One thread per park vertex writes its disc fan and quad"}

::lens{scenario=gpu-spatial-analysis.outline-geometry rung=graph caption="One outline node: positions and distance in, triangle list out"}

{/* parameters: GPUOutlineGeometry generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUOutlineGeometry` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUOutlineGeometry`.

- Packer: `getGPUOutlineGeometryParameterValues(settings)`, writes `GPU_OUTLINE_GEOMETRY_PARAMETER_LENGTH` (4) `float32` values.

Parameter-buffer settings packed by `getGPUOutlineGeometryParameterValues`:

| Field | Type | Description |
|---|---|---|
| `spatialContext` (optional) | `GPUSpatialContext` | Spatial context of the positions; when it is longitude/latitude, a distance under 10 float32 quanta (about 17 m) logs a warning (see Precision of longitude/latitude positions). Does not change the packed values. |
| `distance` | `number` | Offset distance, in position units (planar context) or in the context's `units` on its sphere (longitude/latitude context, meters by default). Must be non-negative; `0` draws nothing visible. |

{/* /parameters */}

### `GPUOffsetCurve` and `GPUVertexSnap`

`GPUOffsetCurve`: Compact output is opt-in; vertex offsets/counts bound written vertices while
line/ring slots follow the input layout. Position addressing is at most 2,147,483,647 and candidate/fragment word counts must fit
uint32.

`GPUOffsetCurveOutput` is the default fixed-stride output: `positions` is `float32x2`, with
`inputVertexCount * getGPUOffsetCurveRowsPerVertex(...)` rows, and optional `counts` is `uint32`
with one row per input vertex. Each vertex's unused stride rows repeat its last point. This
type has no compact count or overflow status; allocate the full fixed layout.

`GPUOffsetCurveCompactOutput` (`layout: 'compact'`) has `float32x2` positions and `uint32`
`lineOffsets`. It preserves one slot per input line or polygon ring, including empty or fully
truncated lines: `count` and optional `requiredCount` equal the input line/ring count.
`lineOffsets` must have exactly that count plus one rows, including the terminal offset; a shorter
or longer view fails construction. Only vertex capacity can set this route's `overflow` word.
Optional `status.vertexCount` and `status.requiredVertexCount` give written and required vertex
counts. All these status words belong to the compact `GPUOffsetCurve` route only.
Use adjacent offsets `[lineOffsets[i],lineOffsets[i+1])` to read each line's written vertices.
For two two-vertex lines and two output vertex slots, offsets are `[0,2,2]`, both line-count
words are 2 and overflow is 1: the second line slot has no written geometry.
Unused position capacity is unspecified.
Optional `sourceLineIndices` names input line/ring rows and `sourceRows` names input vertex rows.
The compact type refuses `measures` and declares `status.approximation` as optional `never`,
matching its runtime refusal even for prepared output variables.

**`GPUOffsetCurve`** — Offsets lines or polygon rings to one side by a signed distance, with round, mitre or bevel joins.

::lens{scenario=gpu-spatial-analysis.offset-curve rung=result caption="Grey: 223 Wicker Park streets · blue: the same streets offset 20 m to the left"}

**`GPUVertexSnap`** — Moves each vertex onto the nearest reference vertex closer than a tolerance, keeping the layout unchanged.

::lens{scenario=gpu-spatial-analysis.vertex-snap rung=result caption="Grey: 51 parks · blue: park vertices snapped to community-area vertices within 50 m"}

`GPUOffsetCurve` is a one-sided offset of lines (`lineOffsets`) and polygon rings (`geometryType: 'polygons'` with the four-level
layout; the ring count is preserved, so the input `featureOffsets` and `polygonOffsets` describe the output rings)
(`shapely.offset_curve`, geo `OffsetCurve`);
a positive distance is to the left of the path direction. Per vertex it writes a round arc
(`quadSegments` per quarter circle, at most `GPU_OFFSET_CURVE_MAXIMUM_QUAD_SEGMENTS` = 256), a mitre (clipped beyond `mitreLimit`, default 5) or a bevel on the
outside of a turn, the single intersection point on the inside, and a plain normal offset at path ends.
Size fixed-stride output with `getGPUOffsetCurveRowsPerVertex(joinStyle, quadSegments, insideTurns)`
rows per input vertex. Round joins use `2q + 1` rows; bevel and mitre use 2 with the default
`insideTurns: 'intersection'`, or 3 for `insideTurns: 'buffer'` (offset end, original vertex,
offset start). The optional
`output.counts` gives the distinct points per vertex and padding repeats the last point. Distance and mitre
limit are per-frame. Which side of a vertex is the inside of its turn is an exact orientation sign, so
the join is on the right side where two edges nearly reverse (the tip of a sliver thinner than one float32
step). It is render-grade: GEOS loop removal is not done, so tight inside corners can
self-cross. GEOS clamps `quad_segs` to at least 8, so round-join parity is pinned at 8 and 16; GEOS
leaves the corner at a ring's first vertex open on the outside and this closes it. Points were within 2e-4
of Shapely 2.1.2. Planar only (`spatialContext` defaults to planar; a longitude/latitude context throws,
so project first with `createGPULocalFrame` and `GPULocalFrameProjection`), rings are implicit-closed.
Both `GPUOffsetCurve` and `GPUVertexSnap` measure distance and reject `local-lambert-equal-area` frames.

`GPUVertexSnap` is the vertex-to-vertex subset of `shapely.snap`: each vertex with a reference vertex
strictly closer than the per-frame `tolerance` moves to the nearest one (lowest row on ties) and the layout
is unchanged. Optional pairwise mode (`featureOffsets` and `referenceOffsets`) and `output.referenceRows`.
Its `GPUVertexSnapOutput` contains `positions: GraphDataView<'float32x2'>`, one row per input
vertex, and optional `referenceRows: GraphDataView<'uint32'>` in that same input-vertex domain.
The latter indexes `referencePositions`, or is `GPU_VERTEX_SNAP_NO_REFERENCE` (`0xffffffff`)
when no reference wins. It has no compact status, offsets, count or overflow output.
The outputs may share a buffer if their aligned storage binding ranges are disjoint.
The tolerance must be non-negative and round to a finite `float32`. Distance comparisons use
squared `float32` distances with scaling at extreme magnitudes.
Pairwise mode and global reference sets of at most 64 vertices use a linear search. Larger global
reference sets use a BVH. Segment insertion and snapping onto segments, which GEOS also does, are out of scope.
It matched Shapely on 60 random lines.

#### How it computes

{/* lens:GPUOffsetCurve */}

::lens{scenario=gpu-spatial-analysis.offset-curve rung=datum datum=0 caption="Street vertex 0: how many distinct offset points it wrote"}

::lens{scenario=gpu-spatial-analysis.offset-curve rung=kernel caption="One thread per street vertex emits its corner rows"}

::lens{scenario=gpu-spatial-analysis.offset-curve rung=graph caption="One offset node: positions and distance in, corner rows out"}

{/* lens:GPUVertexSnap */}

::lens{scenario=gpu-spatial-analysis.vertex-snap rung=datum datum=19 caption="Park vertex 19 in Margate Park: the area vertex it snapped to"}

::lens{scenario=gpu-spatial-analysis.vertex-snap rung=formula caption="Nearest reference vertex closer than the tolerance wins, lowest row on ties"}

::lens{scenario=gpu-spatial-analysis.vertex-snap rung=kernel caption="One thread per park vertex searches the reference vertices"}

::lens{scenario=gpu-spatial-analysis.vertex-snap rung=graph caption="A BVH over the area vertices, then the snap search"}

{/* parameters: GPUOffsetCurve generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUOffsetCurve` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUOffsetCurve`.

- Packer: `getGPUOffsetCurveParameterValues(settings)`, writes `GPU_OFFSET_CURVE_PARAMETER_LENGTH` (4) `float32` values.

Parameter-buffer settings packed by `getGPUOffsetCurveParameterValues`:

| Field | Type | Description |
|---|---|---|
| `distance` | `number` | Signed offset in position units: positive is the left of the line direction, negative the right. |
| `mitreLimit` (optional) | `number` | Mitre length over `abs(distance)` beyond which a mitre corner is clipped. Default 5, at least 1. |

{/* /parameters */}

{/* parameters: GPUVertexSnap generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUVertexSnap` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUVertexSnap`.

- Packer: `getGPUVertexSnapParameterValues(parameters)`, writes `GPU_VERTEX_SNAP_PARAMETER_LENGTH` (4) `float32` values.

Parameter-buffer settings packed by `getGPUVertexSnapParameterValues`:

| Field | Type | Description |
|---|---|---|
| `tolerance` | `number` | Snap radius in position units. A vertex snaps when a reference vertex is strictly closer. |

{/* /parameters */}

### `GPUPolygonOverlay` and `GPUBufferSurface`

`GPUPolygonOverlay`: Optional `featureSources` publishes representative retained-boundary source row,
operand and mixed flag; it does not enumerate all input contributors. Tolerance is at most 2^127 and
positive shader values must survive float32 conversion.

`GPUBufferSurface`: Optional `featureSources` publishes representative retained-boundary source row,
operand and mixed flag; it does not enumerate all input contributors. Tolerance is at most 2^127 and
positive shader values must survive float32 conversion.

**`GPUPolygonOverlay`** — Computes intersection, union, difference, symmetric difference or dissolve of planar polygon sets as compact polygons.

::lens{scenario=gpu-spatial-analysis.polygon-overlay rung=result caption="Grey: 51 parks, light grey: 17 areas · blue: parks clipped to Uptown, area 3"}

**`GPUBufferSurface`** — Buffers lines or polygons by a signed distance into dissolved polygons, with round, mitre or bevel joins.

::lens{scenario=gpu-spatial-analysis.buffer-surface rung=result caption="Grey: 51 Chicago parks · blue: dissolved 50 m buffer polygons"}

Maximum (`GPUPolygonOverlay`): both operands together have at most `getGPUSegmentIntersectionMaximumVertexCount(device)` (4194304 on a default device: the 32-byte segment-table row per vertex must fit one storage binding) `positions` rows plus one per ring. Those rows plus `capacity.intersections` must also fit `floor(device.limits.maxStorageBufferBindingSize / 128)`: snap rounding keeps four diagonal vertices per hot pixel in the segment table. This is a device-derived limit of 1,048,576 on a 128 MiB device or 8,388,608 on a 1 GiB device, not a fixed row cap. The 23-bit lattice keys encode coordinates, independently of the row count.

`GPUBufferSurface` maximum: the boundary rows (raw offset-curve rows plus one closing vertex per raw ring, `(1 + 2 * rowsPerVertex) * vertices + 3 * rings` for polygons) plus `capacity.intersections` are at most `getGPUBufferSurfaceMaximumBoundaryRowCount(device)` (1,048,576 on a default device, a quarter of the overlay's segment table); 17 rows per vertex for the default round joins.

Both classes are planar only: `spatialContext` defaults to native planar coordinates and a longitude-latitude context throws. `GPUBufferSurface` measures distance and rejects `local-lambert-equal-area` frames; its distance is in position units, so project first (`createGPULocalFrame`, `GPULocalFrameProjection`) and buffer in the frame's meters; buffering degrees gives an ellipse on the ground.

`GPUPolygonOverlay` produces polygon geometry for `intersection`, `union`, `difference`,
`symmetric-difference`, and unary `dissolve`. It combines both operand boundaries and nodes them by
snap rounding on a lattice (`vertexTolerance` is the grid: the step is the smallest power of two
that is at least `vertexTolerance`, at least 2^-22 of the input extent and at least 2^-24 of the
largest coordinate magnitude (one float32 step there, so every lattice point is a float32 value),
anchored at a multiple of the step, so a power-of-two `vertexTolerance` reproduces shapely
`grid_size` and GEOS fixed precision whenever float32 can store that grid at the coordinates of the
data; at a projected northing of 4,000,000 the step is 0.25 to 0.5 whatever the tolerance, so use
coordinates relative to a local origin for a finer result). Vertices and crossings are rounded to the lattice, every edge is rerouted through the
hot pixels it passes, and the resulting pieces meet only at shared lattice vertices; coincident
pieces are bit-identical. The faces are then labelled without testing pieces against rings: one
ray toward +x per group of coincident pieces finds the nearest group to its right (exact predicates
on the lattice, a BVH walk), and pointer jumping along those parents sums the winding number of
each polygon beside each group and then the number of covering polygons of each operand. A group
is kept where the Boolean result changes across it, oriented with the result interior on the left,
and the kept edges are assembled into shells and holes by exact vertex matching. The result is
compact polygon geometry rather than a face mask, with every vertex on the lattice. For valid
pointwise lattice-rounded operands, the result equals GEOS OverlayNG with `grid_size` applied to
those operands (shapely on `set_precision(..., mode='pointwise')` inputs). Invalid rounded rings
retain the specified winding-rule meaning on their snap-rounded linework; GEOS polygon overlay on
invalid operands is not the oracle. In the three `crowded-pixel` intersection fixtures (grid sizes
0.25, 1 and 1/64), rounding makes both star rings self-touch with retraced spikes. The even-odd
result has one ring and lattice area 2.5, while GEOS 3.14.1 returns four polygons with area 53.5.
For example, lattice point `(31.25, 29.5)` has operand windings `(0, 1)` yet lies in that GEOS
intersection. GEOS raises for union, difference and symmetric difference on these same inputs.
The fixtures retain the GEOS output, validity reasons and counterexample alongside an independent
exact rational snap-rounding and winding oracle; this difference is specific to invalid operands.
`output.boundary` retains the operand and source feature of one row per kept group (the first piece
of the group in lattice order, so a boundary shared by two features reports one of them).

Operand membership follows `fillRule`, applied to the winding number `w` of all rings of one
polygon (counter-clockwise +1, clockwise -1). The default `'even-odd'` keeps `w` odd, which is the
shell-and-holes reading for valid polygons and also defines self-touching or self-crossing rings,
holes outside their shell and overlapping holes. `'positive'`, `'negative'` and `'nonzero'` keep `w > 0`, `w < 0` and `w != 0`,
so regions a raw boundary covers twice stay inside; a point is in the operand when it is inside any
polygon. Every decision is exact: coordinates are lattice integers, crossings are rounded by exact
integer division and ordered along the ray with 96-bit integer arithmetic. Noding reports
uncertain segment pairs, non-finite vertices and candidate loss from either intersection BVH
through `candidateOverflow`, and final output capacity loss
through `overflow`. An uncertainty counter is diagnostic; omitting it does not clear incompleteness.
`uncertainCount` counts uncertifiable retained segment pairs, rather than rejected input vertices.
The current snap-rounding path classifies finite integer endpoints in `[0, 2^22 + 1]`, within the
exact predicate's supported exponent span, so its expected uncertainty count is zero. Non-finite
or unrepresentable input still sets `candidateOverflow` even when `uncertainCount` is zero and
even when the counter is omitted. After correcting the input, the next submission rewrites both
diagnostics. Always inspect `candidateOverflow` as well as `overflow` before consuming results.
The optional `output.status.requiredRingCount` is the unclamped ring (shell plus hole) requirement
of the assembly, for sizing the output ring capacity, and the optional `ringCount` is the number of
rings written. There is no `output.status.requiredCount`: contributor contract rule 8 reserves it
for features, and the unclamped feature count is not known once rings were dropped. An output
polygon is a piece of operand unions and can cover several input features, so it has no single
source row and `output.geometry` has no `sourceIds` (a view passed there throws); provenance is per
boundary edge (`output.boundary.operandIds`, `sourceFeatureIds`). **Breaking (2026-11-10):**
`status.requiredCount` (it held the ring requirement) and the deprecated `geometry.sourceIds` (it
held the output row index) are removed. A `GPULabelPoint` joined to each operand with
`GPUPointInPolygonJoin` identifies features containing that point, not every source under the output
polygon. For example, dissolving adjacent parcels `[0,1] × [0,1]` and `[1,2] × [0,1]` yields one shell,
but the interior point `(0.5,0.5)` belongs only to the first parcel. Even all matches at that point
cannot recover the second parcel. For membership, join each output polygon to each operand with an
explicit polygon relation, such as positive-area interior intersection, and record boundary-only
contacts separately. Attribute preservation requires a relation with output feature row, operand
and source row. Optional `featureSources` reports a representative retained boundary owner and
whether retained boundary ownership is mixed; it does not enumerate that membership relation.
Boundary `sourceFeatureIds` maps each retained edge through its operand's caller `sourceIds` when
supplied, falling back to its feature row otherwise. Representative `featureSources.sourceRows`
always contains row indices, selected before caller identities are published. Assembly and
representative-owner selection use source rows internally; the final row-to-caller-ID publication
maps boundary `sourceFeatureIds` through the corresponding operand's `sourceIds`, after assembly
and representative selection. Each supplied identity view must hold at least one entry per feature
and be disjoint from output buffers.

Both operand geometry maps and their view identities are captured once at construction,
including inherited accessor-backed ID columns. Deleting or replacing caller map entries
later does not change published boundary provenance. Buffer contents remain GPU-resident data.
Assembly and representative selection retain source rows; only final boundary publication
maps those rows through the captured caller-ID views.
`GPUBufferSurface` has the same output and dissolves all features into one surface.
Both classes accept only the status views they publish: top-level `count`, `overflow`,
`candidateOverflow`, optional `ringCount`, `requiredRingCount`, `uncertainCount` and
`nodedSegmentRequiredCount`; boundary status has `count`, `requiredCount`, `overflow` and
`candidateOverflow`. Other status views throw at construction, including `invalidCount`,
`iterationCount`, `converged`, `iterationLimitReached` and `approximation`, because this pipeline
does not compute those diagnostics. Omit them and inspect the documented overflow flags and
top-level uncertainty counter. Boundary uncertainty is included in `candidateOverflow`; a
boundary `uncertainCount` view is refused.
Status fields are captured once at construction, including inherited and non-enumerable known
fields. Supplying a refused view through either form still throws. Replacing a status member on
the caller's object afterwards does not redirect deferred graph construction.
Declared constructor fields, the output descriptor and its boundary descriptor are also read
once. Inherited options such as `fillRule` retain their value, and endpoint bindings use the same
boundary descriptor as the validated status views. Result-only ring counters are refused at the
boundary location, including inherited and non-enumerable views.
The buffer and overlay demos suppress drawable rings while either completeness flag is set;
clearing both flags allows retained geometry to be drawn on the next submission.
Optional `output.status.nodedSegmentRequiredCount` reports the unclamped piece count for
`capacity.nodedSegments` (exact when `candidateOverflow` is zero). Once boundary overflow is zero,
size the three output offset arrays to `requiredRingCount + 1` and positions to
`output.boundary.status.requiredCount + requiredRingCount` (one closing vertex per ring).
Ring capacity is independent of input feature count: the A/B star-grid intersection at 1,000
vertices per operand needs 521 rings, exceeding its former 512-ring allocation. Each additional
ring needs 12 bytes across the caller's offset arrays, plus assembly scratch. For the
snap noder, expanded input rows `V` and crossing capacity `I` reserve `V + I` hot pixels; their
diagonal segment table alone needs `128 * (V + I)` bytes. Incidence capacity is
`max(nodedSegments + V, 2 * (V + I))`, with twice that many candidate pairs. Size from reported
requirements before timing repeated runs; reject truncated candidate plans. Boundary groups are
already unique, so overlay assembly skips the redundant opposing-edge cancellation search.

`GPUBufferSurface` is the topology-producing counterpart of `GPUOutlineGeometry` and
`GPUOffsetCurve`. Consecutive duplicate vertices are dropped from lines and rings first, and a
polygon ring's closing vertex is dropped when it repeats the first (GeoJSON and GeoArrow rings are
closed, the offset curve needs open rings). Lines receive independent left and right offsets plus
`round`, `flat`, or `square` caps and emit their clockwise outline. Polygons are a union of simple
pieces: the polygon itself (rings normalized to counter-clockwise shells and clockwise holes, then
reversed) plus the stroke of every ring, the region between its two closed offset rings at `+|d|`
and `-|d|`; a positive distance keeps polygon plus strokes, a negative one polygon minus strokes.
Inside turns of buffer offsets meet at the offset-line intersection while it lies on both offset
segments and are otherwise routed through the input vertex (the GEOS buffer rule), so tight
switchbacks keep a consistent winding. A ring whose envelope is narrower than `2|d|` (the GEOS eroded-ring
test) drops its offset toward its own interior, so the stroke covers that whole interior. Both paths
finish with the same noding and dissolve as overlay, using the `'negative'` winding fill rule, so
regions the raw boundaries cover twice (hairpins closer than twice the distance, self-crossing lines,
slots narrower than twice the distance) stay inside, holes a positive buffer collapses disappear, holes
a negative buffer merges through a thin wall join, and necks thinner than twice the distance split, as
in `shapely.buffer`. Checked on hairpin, figure-eight, slot, thin-neck, collapsed-hole and thin-wall
shapes. A polygon ring of `n` vertices contributes `n (1 + 2 rowsPerVertex)` raw boundary rows, so
size `capacity` for about twice the segments of a plain ring offset. Joins are `round`, `mitre`, or `bevel`; round resolution is controlled by `quadSegments`.
Positive polygon distances grow shells and shrink holes, negative distances do the reverse, and
non-positive line distances produce an empty surface.

Both contributors are planar float32 operations with explicit `intersections` and `nodedSegments`
workspace capacities plus caller-owned boundary, ring, and vertex capacities. `candidateOverflow`
means arrangement construction was incomplete, including uncertifiable predicates and non-finite
input, as well as open assembly edges and continuation conflicts. Those assembly losses set
`candidateOverflow` even when final vertex, ring and boundary capacities have spare room; increasing
only final capacity does not certify the result. Geometry, boundary provenance and representative
`featureSources` are eligible only when both `output.status.overflow` and
`output.status.candidateOverflow` are zero.
`overflow` covers capacity loss in noded segments, compact boundary or
polygon capacity. Capacity, optional outputs, join/cap style, and topology are compile-time; distance
and mitre limit remain GPU parameters and can change per encoding.

Plan overlays before allocating recipe resources with the published dimensions-only planner, then
preflight existing views before registering stages. Their public signatures are:

```ts
import type {Device} from '@luma.gl/core';
import type {GPUCommandGraph} from '@luma.gl/graph/api';
import type {
  GPUPolygonOverlayPlanningProps,
  GPUPolygonOverlayProps,
  GPUPolygonOverlayPlan
} from '@luma-contributors/analysis/gpu-spatial-analysis';

declare function planGPUPolygonOverlay(device: Device, props: GPUPolygonOverlayPlanningProps): GPUPolygonOverlayPlan;
declare function preflightGPUPolygonOverlay<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUPolygonOverlayProps
): GPUPolygonOverlayPlan;
```

Import both functions and their overlay types from
`@luma-contributors/analysis/gpu-spatial-analysis`; `Device` is from `@luma.gl/core` and
`GPUCommandGraph` from `@luma.gl/graph/api`. The planner needs only the device and dimensions:
`left: {vertexCount, ringCount}`, optional `right` with the same fields,
`output: {vertexCapacity, ringCapacity, boundaryCapacity}`, `capacity: {intersections, nodedSegments}`,
`operation` and `vertexTolerance`, plus optional `id`, `fillRule`, `leafCapacity`, `spatialContext`
and `rightSpatialContext`. Operand counts are total allocated rows, including padding, not live
counts; output capacities are vertex, ring and segment rows respectively. Dissolve accepts only
`left`; other operations require `right`. The planner validates options, dimensions and derived
device scratch-binding limits without a graph or allocation, so a recipe can plan every overlay
before its first allocation. Resident preflight takes the full constructor props, additionally
checks resident binding ranges and graph ownership, and does not mutate the graph.

Both return a frozen `GPUPolygonOverlayPlan` with `expandedVertexCount`, `inputRingCount`,
`hotPixelCapacity`, `nodedSegmentCapacity`, `boundaryCapacity`, `outputRingCapacity` and
`outputVertexCapacity`. `expandedVertexCount` is allocated operand vertex rows plus input ring
rows; `hotPixelCapacity` adds `capacity.intersections`. These allocation checks do not certify
runtime completeness: read both overflow flags after each submission.

#### How it computes

{/* lens:GPUPolygonOverlay */}

::lens{scenario=gpu-spatial-analysis.polygon-overlay rung=datum datum=0 caption="Kept boundary edge 0: its operand and source feature"}

::lens{scenario=gpu-spatial-analysis.polygon-overlay rung=kernel caption="Noding, winding labelling, edge selection and ring assembly kernels"}

::lens{scenario=gpu-spatial-analysis.polygon-overlay rung=graph caption="Combine operands, node, label faces, select edges, assemble rings"}

{/* lens:GPUBufferSurface */}

::lens{scenario=gpu-spatial-analysis.buffer-surface rung=kernel caption="Ring offsets and compaction kernels feed the overlay dissolve"}

::lens{scenario=gpu-spatial-analysis.buffer-surface rung=graph caption="Orientation and two offset curves, then the overlay dissolve stages"}

{/* parameters: GPUBufferSurface generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUBufferSurface` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUBufferSurface`.

- Packer: `getGPUOffsetCurveParameterValues(settings)`, writes `GPU_OFFSET_CURVE_PARAMETER_LENGTH` (4) `float32` values.
  - Input port: `parameters`.

Parameter-buffer settings packed by `getGPUOffsetCurveParameterValues`:

| Field | Type | Description |
|---|---|---|
| `distance` | `number` | Signed offset in position units: positive is the left of the line direction, negative the right. |
| `mitreLimit` (optional) | `number` | Mitre length over `abs(distance)` beyond which a mitre corner is clipped. Default 5, at least 1. |

{/* /parameters */}


### `GPUPolygonOverlayWithMembership`

Compute even-odd planar overlay and look up the original feature rows that contribute interior
area to each assembled polygon. Import `GPUPolygonOverlayWithMembership` from
`@luma-contributors/analysis/gpu-spatial-analysis`. Supply the same packed operands, operation,
snap tolerance, arrangement capacities, geometry, boundary and status ports as for
[`GPUPolygonOverlay`](#gpupolygonoverlay-and-gpubuffersurface), with the additional
`output.membership.left` port and, for binary operations, `output.membership.right`. Each
operand also needs polygon input that satisfies the predicate join’s validity rules. Omit the
right operand, its membership port and its candidate capacity for `dissolve`.

Each relation has equal-capacity packed `uint32` views `leftRows` and `rightRows`, ordered by
assembled polygon row and then input feature row. Use `rightRows` to look up source IDs or
attribute columns in that operand. A wholly interior source can be a member without supplying a
retained edge. The relation compares the snapped result against the original input, so a
snap-induced sliver can affect membership. Point and edge contacts contribute no pairs.

| Membership status | Meaning |
| --- | --- |
| `count` | Number of live pairs that fit the destination. |
| `requiredCount` | Matches among retained candidates before pair truncation. Candidate loss makes this a lower bound. |
| `overflow` | Pair capacity dropped matches. |
| `candidateOverflow` | The join lost candidates or inherited an incomplete overlay result. |
| `uncertainCount` | Candidate classifications that used the uncertified fallback. |
| `complete` | One when pair overflow, candidate overflow and uncertainty are all zero. |

All supplied scalar status destinations have exactly one `uint32` row. Use distinct writable
ranges disjoint from the original operands. Both source and assembled polygons must satisfy the
[`GPUSpatialPredicateJoin`](./operators-joins.md#gpuspatialpredicatejoin) geometry contract.
`candidateCapacity` sets optional independent caps for `left` and `right`. The length of each
pair view sets that operand's pair cap. The overlay and both joins share the 32,768-command
budget. `estimatedCommandNodeCount` includes all stages and certificates. Input view contents
can change between submissions. View shapes, capacities, operation and tolerance are fixed at
construction.

```ts
import type {GPUCommandGraph} from '@luma.gl/graph/api';
import {
  GPUPolygonOverlayWithMembership,
  type GPUPolygonOverlayWithMembershipProps
} from '@luma-contributors/analysis/gpu-spatial-analysis';

function addOverlayWithMembership(
  graph: GPUCommandGraph,
  props: GPUPolygonOverlayWithMembershipProps
): void {
  graph.add(new GPUPolygonOverlayWithMembership(props));
}
```

{/* lens:GPUPolygonOverlayWithMembership */}

### `GPUBufferSurfaceWithMembership`

Buffer packed planar lines or polygons and look up the original feature rows that intersect each
result polygon’s interior. Import `GPUBufferSurfaceWithMembership` from
`@luma-contributors/analysis/gpu-spatial-analysis`. Supply the geometry, shared parameters,
joins and caps, snap tolerance, arrangement capacities and caller-owned output ports of
[`GPUBufferSurface`](#gpupolygonoverlay-and-gpubuffersurface), plus `output.membership`.
Allocate `featureOffsets`, `polygonOffsets` and `ringOffsets` with the same length, one more
than the ring capacity. Supply `count`, `overflow` and `candidateOverflow` in both geometry
and boundary status, plus `requiredCount` in boundary status. Use one `uint32` per status field.

The optional `distances` view holds one packed `float32` value per logical input feature,
including empty features. All parts of a multipart feature share its value. Each value
overrides `parameters[0]`, and `parameters[1]` remains the shared mitre limit. Distances use
planar position units. Negative polygon distances erode. Zero carries a polygon through the
snap-rounded arrangement. Non-positive line distances produce empty buffers. A nonfinite
per-feature distance withholds its source buffer and sets geometry `candidateOverflow`. The same flag
reports nonfinite owned line positions even when the distance suppresses the stroke. The
independent path drops triangular insets at the inradius threshold.

With the default `dissolve: true` and a scalar distance, geometry, ordering and boundary IDs
come directly from `GPUBufferSurface`. With per-feature distances, one arrangement repairs each
source buffer before a final union. Set `dissolve: false` to retain overlaps. This path publishes
whole source buffers in input order, using the ordinary assembler’s order within each source.
Destination overflow retains a prefix of whole source buffers. An incomplete independent
arrangement withholds that source, and loss in a source arrangement becomes geometry candidate
loss in the dissolved result. Final dissolve reports noding exhaustion as `candidateOverflow`.
Selected edge counts and required versus written ring counts preserve destination overflow
diagnostics even when noding also runs out of capacity. On the independent route, the optional
`output.status.uncertainCount` saturating-adds
evidence from every source arrangement, including withheld sources, and the final dissolve when
used. `output.status.nodedSegmentRequiredCount` reports peak noding demand across those
arrangements and can be a lower bound after candidate loss.

Supply valid packed planar geometry for the
[`GPUSpatialPredicateJoin`](./operators-joins.md#gpuspatialpredicatejoin). `leftRows` and
`rightRows` are equal-capacity packed `uint32` views of `(output polygon row, original logical
feature row)` pairs in that order. Polygon sources must share positive interior area and line
sources must share positive length through the output interior. A wholly covered source can
appear without supplying a boundary edge. The join uses topology tests at stored coordinates and
reports uncertified classifications. Snap rounding can change membership near a touch.
`sourceIds`, when supplied, control the boundary identity column. Optional `featureSources`
records representative boundary provenance separately from the compact relation.

Each membership status destination holds one `uint32`. The published relation ends before the
first output polygon affected by candidate or pair truncation. Read only the first `count` pairs.

| Membership status | Meaning |
| --- | --- |
| `count` | Number of published pairs in whole output polygon groups. |
| `requiredCount` | Classified matches before publication. This can be a lower bound after candidate loss. |
| `overflow` | The pair destination was too small for the classified matches. |
| `candidateOverflow` | Candidates were lost or geometry generation reported incomplete output. |
| `uncertainCount` | Number of candidate classifications using the uncertified fallback. |
| `complete` | One when geometry, the candidate join, classification and pair publication preserved the whole relation. Retained pairs are provisional when this is zero. |

`candidateCapacity` bounds the join’s bounding-box candidates. The command estimate for
arrangements, the join and publication is capped at 32,768. The independent route sizes its
work from the allocated inputs and outputs, including spare capacity. Each source arrangement
shares the caller’s ring and vertex capacity limits. Dissolve reserves those capacities once per
source in its grouped workspace and remains subject to device binding limits. Contents of the
input geometry, source IDs, parameter and distance buffers can change on replay. View shapes,
options, capacities and spatial context are fixed at construction.

{/* lens:GPUBufferSurfaceWithMembership */}

{/* parameters: GPUBufferSurfaceWithMembership generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUBufferSurfaceWithMembership` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUBufferSurfaceWithMembership`.

- Packer: `getGPUOffsetCurveParameterValues(settings)`, writes `GPU_OFFSET_CURVE_PARAMETER_LENGTH` (4) `float32` values.
  - Input port: `parameters`.

Parameter-buffer settings packed by `getGPUOffsetCurveParameterValues`:

| Field | Type | Description |
|---|---|---|
| `distance` | `number` | Signed offset in position units: positive is the left of the line direction, negative the right. |
| `mitreLimit` (optional) | `number` | Mitre length over `abs(distance)` beyond which a mitre corner is clipped. Default 5, at least 1. |

{/* /parameters */}

### `GPUFeatureConflation`

Compare building footprints, parcels or other bounded polygon features in one planar frame. Pass
baseline geometry as `left` and revised geometry as `right`. Each packed port has float32 XY
`positions` and `featureOffsets`, `polygonOffsets` and `ringOffsets`. Each polygon's first ring
is its shell. Either winding is accepted for shells and holes. Rings close implicitly. A repeated
closing vertex counts against the vertex budget. Supply valid OGC polygons with holes inside their
shells and disjoint multipolygon interiors.

Use a float32 `GPUParameterBuffer` of length `GPU_FEATURE_CONFLATION_PARAMETER_LENGTH`, packed by
`getGPUFeatureConflationParameterValues`. Add the contributor with `graph.add(contributor)`.
Changes to coordinates, offsets and packed thresholds can replay on the compiled graph. Rebuild to
change graph views, spatial contexts, `maximumVerticesPerFeature` or `maximumIterations`.

The spatial-join BVH indexes eligible right features. A pair qualifies when the gap between the
original bounding boxes on each axis is at most `searchDistance`. Touching intervals have zero gap.
The count and write passes use the same predicate, with exact stored-coordinate comparisons at
rounding ties. The pair prefix has uint32 `leftRows` and `rightRows` in lexicographic row order.

| Pair view | Packed columns |
| --- | --- |
| `distances` (`float32x4`) | Boundary Hausdorff, centroid distance, principal-axis separation in radians, centroid-aligned boundary Hausdorff. |
| `scores` (`float32x3`) | Intersection over union (IoU), smaller area divided by larger area, combined similarity. |

IoU uses signed triangle intersections with ring-local origins. A pair is unresolved if translating
a fan materially changes its area. Both Hausdorff distances follow the GEOS discrete boundary
definition with default vertex sampling, taking the larger directed vertex-to-segment distance over
all boundary rings. For the aligned distance, each footprint is centered on its own centroid.
Orientation is the shortest separation between undirected area principal axes. When either
central moment tensor's eigenvalue gap is at most 10⁻⁵ times its trace, the orientation difference
is zero. All distances use the input coordinate unit.

The combined score is `0.35 × IoU + 0.20 × distanceSimilarity(Hausdorff) + 0.20 × distanceSimilarity(centroidOffset) + 0.10 × (1 − angle/(π/2)) + 0.15 × areaRatio`,
where `distanceSimilarity(d) = max(0, 1 − d/distanceScale)`. Each feature picks its highest
eligible float32 score at or above `minimumMatchScore`, breaking ties by the smaller opposite
feature index. One mutual-best pass keeps a pair when both features choose it.

The overlap graph includes every pair with positive IoU at or above `minimumGroupIoU`, independent
of the matches. The component ID is the smallest node in the component, with all left rows followed
by all right rows. A component with one left and several right features is a split. A component
with several left and one right feature is a merge. A component with several features on both sides
is reshaped. Outside these groups, matched rows are unchanged if they meet the unchanged IoU and
boundary thresholds. A moved match exceeds `unchangedDistance` in centroid displacement and meets
the aligned boundary, area and orientation thresholds. Other matches are reshaped. Unmatched left
and right rows are removed and added, respectively.

`output.left` and `output.right` each contain a uint32 row per input feature in `matchRows`,
`componentRows`, `changeClasses` and `validity`. Interpret the classes with
`GPU_FEATURE_CONFLATION_CHANGE`. Missing matches, isolated components and invalid class codes use
`GPU_FEATURE_CONFLATION_NO_ROW`.

| Status field | Meaning |
| --- | --- |
| `count`, `requiredCount`, `overflow` | Live candidate prefix, exact pair requirement over indexed features, and whether capacity truncated that prefix. |
| `invalidCount` | Features excluded for unsafe offsets, empty or degenerate geometry, vertex cap, or unsupported coordinates or moments. |
| `unresolvedCount` | Retained pairs with NaN metrics due to numerical uncertainty or invalid packed parameters. |
| `iterationCount`, `converged`, `iterationLimitReached` | Executed component rounds and whether overlap labelling reached a fixed point within the budget. The final edge check can certify the last productive round. |
| `complete` | All inputs admitted, parameters valid, all indexed candidates retained and scored, and overlap labelling converged. |
| `approximation` | One for discrete boundary Hausdorff. |

Read `complete` before accepting the full result. Pair overflow, bad parameters or unresolved
pairs clear every feature validity and publish missing row and class codes. On component budget
exhaustion, the contributor retains matches and provisional labels and classes with `complete = 0`.
Provisional component roots can vary with GPU execution order. Pair output tails are unspecified.
Poorly conditioned slivers and float32 rounding near thresholds can affect decisions.

Each side accepts at most 16,384 features. `maximumVerticesPerFeature` accepts 3 to 64
(default 64), `maximumIterations` accepts 0 to 256 (default 32), and all four pair columns must
have the same capacity of 1 to 262,144 rows. Device storage limits apply. Component labelling
with both sides populated and a positive budget requires 256-invocation compute workgroups.
Coordinates must be zero or normal float32 values with magnitude at most 10¹². Each ring and
feature needs a normal float32 area. Distance settings accept [0, 4 × 10¹²], with a minimum of
10⁻³⁰ for `distanceScale`. IoU, combined score and area ratio use [0, 1]. Orientation uses [0, π/2].

{/* lens:GPUFeatureConflation */}

{/* parameters: GPUFeatureConflation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUFeatureConflation` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUFeatureConflation`.

- Packer: `getGPUFeatureConflationParameterValues(parameters?)`, writes `GPU_FEATURE_CONFLATION_PARAMETER_LENGTH` (9) `float32` values.

Parameter-buffer settings packed by `getGPUFeatureConflationParameterValues`:

| Field | Type | Description |
|---|---|---|
| `searchDistance` (optional) | `number` | Expand the left bounding box by this distance on each axis. Default 1. |
| `distanceScale` (optional) | `number` | Length at which the boundary and centroid distance similarity terms reach zero. Default 2. |
| `minimumMatchScore` (optional) | `number` | Minimum combined score for a pair to compete in mutual-best matching. Default 0.35. |
| `minimumGroupIoU` (optional) | `number` | Minimum positive IoU for an edge in the overlap graph. Default 0.15. |
| `minimumUnchangedIoU` (optional) | `number` | Minimum IoU for an unchanged match. Default 0.98. |
| `unchangedDistance` (optional) | `number` | Maximum boundary distance for unchanged, and minimum exclusive centroid displacement for moved. Default 0.05. |
| `maximumMovedShapeDistance` (optional) | `number` | Maximum centroid-aligned boundary distance for moved. Default 0.1. |
| `minimumMovedAreaRatio` (optional) | `number` | Minimum area ratio for moved. Default 0.95. |
| `maximumMovedOrientationDifference` (optional) | `number` | Maximum axial angle difference in radians for moved, in [0, π/2]. Default 0.1. |

{/* /parameters */}


### `GPUObjectLineage`

Chain adjacent polygon surveys into stable object IDs, change events and per-object geometry
histories. Import `GPUObjectLineage` from `@luma-contributors/analysis/gpu-spatial-analysis`.

Declare each epoch with packed float32 `areas` and `lengths` in the same feature order as the
conflation inputs. `lengths` holds polygon perimeters, including hole boundaries. Keep units
consistent across epochs. Add one [`GPUFeatureConflation`](#gpufeatureconflation) per adjacent
pair to the same command graph. Pass each producer's `output` as `transitions[k].conflation`
and its original parameter view as `transitions[k].parameters`. Transition `k` connects
epoch `k` with epoch `k + 1`. Add `new GPUObjectLineage({epochs, transitions, output})`
with `graph.add(contributor)`.

The operator uses direct overlap edges in components with multiple members on either side.
Each edge must meet the conflation run's group IoU threshold. Other components use certified
mutual-best matches. A mutual match touching a multi-member component must also qualify as
a group edge. Candidate IoU and similarity must be finite in `[0, 1]`.

An observation row is the zero-based feature index across the concatenated epochs. Each
parent offers its ID to its lowest-index linked child. Each child takes the smallest
offered ID or starts a new ID at its own observation row. Lower IDs correspond to earlier
birth epochs, then earlier feature rows. IDs are unique within each epoch, and appending an
epoch preserves earlier IDs. The assignment can start fresh IDs in a many-to-many component
even when a different assignment could retain more IDs. An observation after a gap starts a
fresh identity.

| Output | Layout |
| --- | --- |
| `objectIds` | One uint32 ID per observation in input order. |
| `history` | One row per observation, sorted by object ID and epoch. Columns are `objectIds`, `observationRows`, `epochs`, float32x2 `geometryMetrics` (area, perimeter) and uint32 `validity`. |
| `events` | Equal-capacity columns `epochs`, `eventTypes`, `sourceObservationRows`, `destinationObservationRows` and float32 `confidence`. Endpoint rows index `output.objectIds`. |
| `status` | One uint32 row each for `count`, `requiredCount`, `overflow`, `complete`, `inputIncomplete`, `invalidCount` and `approximation`. |

`GPU_OBJECT_LINEAGE_EVENT` defines appear, disappear, split, merge, modify and move.
`GPU_OBJECT_LINEAGE_NO_ROW` (`0xffffffff`) marks a missing endpoint or ID. Event epochs refer
to the destination epoch. Within an epoch, disappearances are ordered by source row,
appearances by destination row and structural and match events by candidate order. An edge
that both splits and merges emits split before merge. An unchanged link continues its ID
without an event. The first epoch records an appearance for each feature. The last observed
epoch closes the sequence without a terminal disappearance. Confidence is IoU for split
and merge, combined similarity for move and modify, and 1 for certified presence or absence.

Read events through `status.count`. `status.requiredCount` reports the total before the
capacity clamp, and `overflow` flags dropped events. An uncertified transition, malformed
evidence or conflicting association sets `inputIncomplete`, writes missing IDs and invalid
history in input order, and publishes zero events. Nonfinite or negative metrics invalidate
their history row, replace both metrics with NaN and increment `invalidCount`. Either sign of
zero is valid. Bad metric rows preserve IDs and events when transitions are certified.
`complete` certifies the full history and event table when the input is certified, all
metrics are valid and all events fit. `approximation` is inherited from the conflation runs.

The operator accepts 1–64 epochs, including empty epochs, up to 262,144 observations in
total and up to 262,144 candidate slots per transition. Event slots are the first epoch's row
count plus each transition's left row count, right row count and candidate capacity. The sum
must fit in 1,048,576 slots. Event output capacity is 0–2,097,152 rows. Device storage limits
also apply. Epoch order, views and capacities are fixed at construction. Contents can change
on replay. The history covers area and perimeter from adjacent snapshots. Missing or
occluded observations break the chain across a gap.

{/* lens:GPUObjectLineage */}
### `GPUAffineTransform`, `GPUGeometryOrientation`, and `GPUGeometryCleanup`

**`GPUAffineTransform`** — Applies a scale, skew, rotation and translation to every vertex, about a point, center or centroid.

::lens{scenario=gpu-spatial-analysis.affine-transform rung=result caption="Grey: 51 parks · blue: each rotated 30 degrees and scaled by 0.6 about its centroid"}

**`GPUGeometryOrientation`** — Reverses rings, or orients polygon exteriors clockwise or counter-clockwise, keeping the layout.

::lens{scenario=gpu-spatial-analysis.geometry-orientation rung=result caption="Left: parks as supplied · right: rings reversed to counter-clockwise, flag 1"}

**`GPUGeometryCleanup`** — Snaps vertices to a grid and removes repeated vertices, compacting positions and republishing offsets.

::lens{scenario=gpu-spatial-analysis.geometry-cleanup rung=result caption="Grey: 51 parks · blue: snapped to a 10 m grid, vertices within 20 m of the last kept removed"}

All three classes are planar only: `spatialContext` defaults to native planar coordinates and a longitude-latitude context throws; `GPUAffineTransform` forwards the resolved context (and its frame) to its measures. `GPUGeometryOrientation` `'orient-polygons'` judges ring winding at the lexicographically smallest vertex with exact orientation, so sliver rings are not misjudged by f32 shoelace cancellation (a bow-tie ring is judged by that vertex, like `shapely.is_ccw`, not by its signed area).

Geometry edits that keep the GeoArrow layout. Polygon inputs take the four-level layout (`positions`,
`featureOffsets`, `polygonOffsets`, `ringOffsets`), lines take `lineOffsets` (plus optional
`featureOffsets` for multi-lines) and points take `positions` (plus optional `featureOffsets`); the output
keeps the input offsets, so pass them with the output `positions` to the next contributor.
`GPUAffineTransform` is `shapely.affinity` (`affine_transform`,
`translate`, `scale`, `rotate`, `skew`): either one per-frame matrix packed by
`getGPUAffineTransformParameterValues({rotate, scale, skew, translate, origin})` (applied as scale, skew,
rotate, translate about one origin) or per-feature `featureTransforms` (6 floats per feature, Shapely
order). The origin is a point, or `'center'` or `'centroid'` computed per feature on the GPU (compile-time
`origins`); it is computed once from the input, where Shapely recomputes `'center'` at each step, which
differs only for skew about the center. Agreement was within 0.03 at coordinates near 1e5 (f32 spacing
0.0078).

For `geometryType: 'points'`, omitting `featureOffsets` assigns one feature to each point. Supply six
matrix words per point in global row order, including across chunk boundaries. With a shared
matrix and `origins: ['center']`, selecting `origin: 'center'` leaves only the translation for each
singleton point. Both layouts support packed and chunked positions. Computing the center of a
multipoint feature requires packed positions and `featureOffsets`.

`getGPUAffineTransformParameterValues` accepts a coordinate pair, `'center'` or `'centroid'` as the
origin and composes the matrix in float64. It throws before writing to the destination array if any matrix, translation or origin word would become nonfinite in float32.

Keep `output.positions` and `output.reversedRings` disjoint and separate from the original geometry
buffers, including the feature offsets passed on to the next operation.

`GPUGeometryOrientation` is `shapely.reverse` (`mode: 'reverse'`, polygons or lines) or `orient_polygons`
(`mode: 'orient-polygons'`, which needs the four-level polygon layout and a per-frame `exteriorClockwise`
set by `getGPUGeometryOrientationParameterValues`). The layout is
unchanged and `reversedRings` flags are optional. The sign comes from the exact turn at the
lexicographically smallest vertex; self-intersecting rings still need an explicit fill convention.

`GPUGeometryCleanup` is `remove_repeated_points(tolerance)` and `set_precision(grid_size, mode='pointwise')`:
The cleanup grid origin is zero (coverage snapping instead uses its first ring vertex as origin).
Grid rounding certifies half-grid boundaries against the original float32 operands, rather than
trusting a rounded fractional quotient; this also handles reciprocal-division backends. Certification
runs only when the magnitude of the computed float32 quotient is strictly below `2^24`.
At or above that magnitude, the shader uses the rounded float32 quotient's half-up candidate
without original-operand certification, then multiplies it by the packed spacing in float32.
That fallback can differ from the nearest grid cell of the packed operands: for
`x = 167772.1875` and `gridSize = 0.01`, the nearest cell is 16777219 and its coordinate rounds
to 167772.1875, but the fallback emits 167772.203125. Accepted packer settings do not certify
this larger cell range; `overflow` diagnoses output capacity, not snapping precision.
Within the certified range, exact
ties go toward positive infinity, including negative halves: at `gridSize = 1`, `-0.5` snaps to
`0` and `-1.5` to `-1`. It preserves already integral grid coordinates instead of
adding 0.5 in float32: with `gridSize = 1`, `8388609` stays `8388609`, the immediate float32
predecessor of 0.5 (`0.4999999701976776`) rounds to 0, and 0.5 rounds to 1. At spacing 41,
20.5 selects cell 1 (coordinate 41); at spacing 7, 58720228 stays in its exact cell 8388604.
This is pointwise snapping, not polygon topology repair. Grid size and repeat tolerance use
planar position units.
`getGPUGeometryCleanupParameterValues` preserves explicit zero for `gridSize` (disable snapping)
and `tolerance` (exact-repeat removal). Both settings must be nonnegative and finite before and
after float32 conversion; a positive value that rounds to zero is rejected instead of becoming
a disable control. NaN, infinity and finite values that convert to infinity are rejected before
the target is written. `getGPULineSimplificationParameterValues` applies the same zero,
positive-underflow and finite-conversion rules to its position-unit `tolerance`.
`getGPURectangleClipParameterValues` rectangle bounds must also remain finite after float32 conversion;
all four bounds use position units, and `maxX >= minX`, `maxY >= minY` are required.
Within the certified range, `gridSize` snaps half-up on the packed operands; `tolerance` removes repeats with the exact GEOS semantics (first
and last kept, inclusive tolerance against the previous kept vertex). Even when snapping makes every
vertex coincide, a line with at least two input vertices retains both endpoints: its required vertex
count is 2, so capacity 1 publishes `[count, requiredCount, overflow] = [1, 2, 1]`.
Polygon inputs repeat the first vertex at the end: a closed triangle therefore has four coordinate
rows and requires four output rows before any snapping or repeat removal changes it.
Line and polygon output is compacted
`positions` with republished `lineOffsets` (lines) or `ringOffsets` (polygons) and `status: {count, overflow,
requiredCount, collapsedCount}` (polygon rings with fewer than 3 surviving vertices are emptied, where GEOS
raises; the input `featureOffsets` and `polygonOffsets` stay valid). GEOS `set_precision(pointwise)`
does not drop repeats, so use `removeRepeatedPoints: false` for exact parity. With `geometryType: 'points'`,
each position row is an independent Point: the direct O(n) kernel applies only precision snapping, preserves
coincident rows, and publishes `positions` and `status: {count, overflow, requiredCount?}` without offsets
outputs. The sequential per-ring walk (latency grows with the largest ring) runs when `tolerance > 0`; at
`tolerance = 0` (exact repeats after snapping, the default) a vertex-parallel path does constant work per
vertex: a vertex repeats when its snapped position equals the previous vertex's (`-0` equals `+0`; NaN and
infinite coordinates never repeat), a per-ring step applies the closing-vertex and polygon-collapse rules, and a
per-vertex step clears the affected flags. Both paths are compiled and the GPU chooses per frame from the
`tolerance` word, with output bitwise identical to the sequential walk. Line and polygon cleanup matched Shapely exactly on 5 parameter sets by 24 features; point tests
cover dynamic snapping, ties, duplicate preservation and capacity overflow. `normalize` is not provided.

#### How it computes

{/* lens:GPUAffineTransform */}

::lens{scenario=gpu-spatial-analysis.affine-transform rung=datum datum=0 caption="Vertex 0 of Winnemac Park before and after the transform"}

::lens{scenario=gpu-spatial-analysis.affine-transform rung=formula caption="Vertices move by the packed 2x2 matrix about the origin, then the translation"}

::lens{scenario=gpu-spatial-analysis.affine-transform rung=kernel caption="One thread per vertex applies the matrix about its park origin"}

::lens{scenario=gpu-spatial-analysis.affine-transform rung=graph caption="Centroid measures feed the per-vertex transform node"}

{/* lens:GPUGeometryOrientation */}

::lens{scenario=gpu-spatial-analysis.geometry-orientation rung=datum datum=0 caption="Winnemac Park: was its ring reversed"}

::lens{scenario=gpu-spatial-analysis.geometry-orientation rung=formula caption="A ring reverses when its winding at the extreme vertex mismatches"}

::lens{scenario=gpu-spatial-analysis.geometry-orientation rung=kernel caption="One kernel decides each ring, another copies vertices in order"}

::lens{scenario=gpu-spatial-analysis.geometry-orientation rung=graph caption="Per-ring orientation node, then the per-vertex reverse node"}

{/* lens:GPUGeometryCleanup */}

::lens{scenario=gpu-spatial-analysis.geometry-cleanup rung=kernel caption="Flag, scan and emit kernels compact the surviving vertices"}

::lens{scenario=gpu-spatial-analysis.geometry-cleanup rung=graph caption="Clear, flag, exclusive scan, emit and publish nodes"}

{/* parameters: GPUAffineTransform generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUAffineTransform` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUAffineTransform`.

- Packer: `getGPUAffineTransformParameterValues(settings?)`, writes `GPU_AFFINE_TRANSFORM_PARAMETER_LENGTH` (12) `float32` values.

Parameter-buffer settings packed by `getGPUAffineTransformParameterValues`:

| Field | Type | Description |
|---|---|---|
| `rotate` (optional) | `number` | Rotation angle, counter-clockwise in a y-up system. Degrees unless `useRadians`. Default 0. |
| `useRadians` (optional) | `boolean` | Interpret `rotate`, `skew` as radians. Default false (degrees, as shapely). |
| `scale` (optional) | `number \| readonly [number, number]` | Scale factors `[x, y]`, or one number for both. Default 1. |
| `skew` (optional) | `readonly [number, number]` | Shear angles `[x, y]` (`shapely.affinity.skew`: `xs`, `ys`). Default 0. |
| `translate` (optional) | `readonly [number, number]` | Translation `[x, y]` applied last. Default `[0, 0]`. |
| `origin` (optional) | `readonly [number, number] \| 'center' \| 'centroid'` | Fixed point of the scale, skew and rotation: a coordinate, the per-feature bounding box `'center'`, or the per-feature `'centroid'` of the input geometry. Default `[0, 0]` (shapely defaults to `'center'`; ask for it explicitly). `'center'` and `'centroid'` only work when the contributor was created with the matching entry in `origins`; otherwise they act as `[0, 0]`. |

{/* /parameters */}

{/* parameters: GPUGeometryCleanup generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUGeometryCleanup` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUGeometryCleanup`.

- Packer: `getGPUGeometryCleanupParameterValues(settings?)`, writes `GPU_GEOMETRY_CLEANUP_PARAMETER_LENGTH` (4) `float32` values.

Parameter-buffer settings packed by `getGPUGeometryCleanupParameterValues`:

| Field | Type | Description |
|---|---|---|
| `gridSize` (optional) | `number` | Grid size to snap every vertex to, `round(x / gridSize) * gridSize` with ties rounding up as in GEOS (`shapely.set_precision(mode='pointwise')`). `0` (default) disables snapping. |
| `tolerance` (optional) | `number` | Distance within which a vertex counts as a repeat of the previously kept vertex (`shapely.remove_repeated_points(tolerance)`). `0` (default) removes exact repeats only. Ignored for point input because every row is an independent feature. |
| `removeRepeatedPoints` (optional) | `boolean` | Whether to drop repeated vertices after snapping. Default true. `false` with a `gridSize` reproduces `set_precision(mode='pointwise')`, which snaps but keeps repeated vertices. Ignored for point input. |

{/* /parameters */}

{/* parameters: GPUGeometryOrientation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUGeometryOrientation` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUGeometryOrientation`.

- Packer: `getGPUGeometryOrientationParameterValues(settings?)`, writes `GPU_GEOMETRY_ORIENTATION_PARAMETER_LENGTH` (4) `float32` values.

Parameter-buffer settings packed by `getGPUGeometryOrientationParameterValues`:

| Field | Type | Description |
|---|---|---|
| `exteriorClockwise` (optional) | `boolean` | Winding of polygon exteriors in a y-up coordinate system: `false` (default) is counter-clockwise exteriors with clockwise holes (GeoJSON RFC 7946, `exterior_cw=False`), `true` is clockwise exteriors with counter-clockwise holes (shapefile, `exterior_cw=True`). |

{/* /parameters */}

### `GPUMinimumBounds`

Computes each feature's minimum-area rotated rectangle, minimum bounding circle and longest line
from its hull, plus an envelope of the finite source coordinates.

::lens{scenario=gpu-spatial-analysis.minimum-bounds rung=result caption="Grey: 51 Chicago parks · blue: their minimum-area rotated rectangles"}

Per polygon feature (the four-level layout: `positions`, `featureOffsets`, `polygonOffsets`, `ringOffsets`) or
per `uint32` label group (`positions`, `labels` and `groupCount`; use it for points and lines): the minimum-area rotated rectangle (`rectangleCorners`, four counter-clockwise
corners, and `rectangleSizes` = width, height, angle, area), the minimum bounding circle (`circles` = cx, cy,
r), the longest line (`longestLines`, `diameters`) and the envelope (`sourceBounds`). Equivalents: Shapely
`oriented_envelope`, `minimum_rotated_rectangle`, `minimum_bounding_circle`, `minimum_bounding_radius`;
Sedona `ST_LongestLine`, `ST_MaxDistance`. It is built on `GPUGroupConvexHull` (exact lattice hull) with one
thread per group over the hull. Hulls over `maximumHullVertices` (default 2048) set
`output.status.overflow` to 1 and write NaN to hull-derived shape outputs; source bounds remain
independent. Optional `output.status.groupOverflow` names this hull-limit
condition and has the same 0/1 value. Both are rewritten each frame. `hullSizes` optionally reports the
true hull vertex counts. The GPU and CPU operation forms accept the optional diagnostic; the CPU twin
computes hulls without a size limit and reports both statuses as zero. Rectangle ties (areas
within 1e-6 relative) go to the lowest hull edge, and the circle is Welzl in a hash-shuffled fixed order
with the radius recomputed as the largest hull distance, so it always covers. Parity is by area and radius,
not vertex order: rectangle area within 2e-4 relative, radius 1e-4, diameter 1e-4. Cost is `O(h^2)` per
group, and near-collinear circumcenters fall back to the diametral circle.

Planar only: a longitude/latitude `spatialContext` throws at construction; project first with
`createGPULocalFrame` and `GPULocalFrameProjection`. `output.status` has no `count`: every column has one row per group.

#### Operation forms

`GPUMinimumBoundsOperation` and `CPUMinimumBoundsOperation` are public from
`@luma-contributors/analysis/gpu-spatial-analysis`, with `MinimumBoundsOperationProps`.
They take graph value names for `positions` plus `rowCount`, and either `labels`/`groupCount`
or the three polygon offset columns plus `featureCount`. Requested output names declare live
columns: `rectangleCorners` has four `float32x2` rows per group; `rectangleSizes` (width, height,
angle in radians, area), `sourceBounds` and `longestLines` are `float32x4`;
`circles` is `float32x3`; `diameters` is `float32`; `hullSizes` and optional `precisionLimited`
are `uint32`. All except corners have one row per group.
The optional input `labelsComplete` and output `labelsComplete` each name one `uint32` word for the whole partition,
independent of the number of groups. The input is a graph value name (declared internally as
`inputLabelsComplete`); `output.labelsComplete` names the forwarded completion output.
Zero means the labels are provisional, nonzero means complete; omitted input means complete.
Bounds can be finite with `status.overflow = 0` and `labelsComplete = 0`: they describe the
current partition, not its final groups. Check label completion independently of hull overflow
before treating a grouped result as final. Request the completion output or retain the input
completion value alongside the result.
Lengths use planar position units, areas their square. Required `status.overflow` and optional
`status.groupOverflow` each have one `uint32` row for the whole operation, not one per group.
Both forms capture the shape, route and output names at construction; input values remain live.
The GPU form lowers to the contributor and enforces its hull/device budgets. The CPU form uses
float64 shape arithmetic, rounds output once, and has no hull budget: `maximumHullVertices` does
not truncate it and both status words are zero. Hull quantization and zero-area residuals can
differ between forms; compare area, radius and distance rather than corner order.

`sourceBounds` reports source-position bounds `[minX,minY,maxX,maxY]`, reducing finite source
coordinates per group independently of hull quantization and hull-capacity loss.
A `[0,0.01]^2` square beside a distant group at `(10,000,000,0)` retains its source envelope
`[0,0,f32(0.01),f32(0.01)]`; it no longer collapses with the quantized hull. Optional per-group
`precisionLimited` is 1 when the shared lattice moved a finite source coordinate, warning that
hull-dependent shapes may lose detail even when both overflow words are zero. Use separate
conditioning per group when group extents differ greatly.

#### How it computes

{/* lens:GPUMinimumBounds */}

::lens{scenario=gpu-spatial-analysis.minimum-bounds rung=datum datum=0 caption="Winnemac Park: rectangle width, height, angle, area and bounding circle"}

::lens{scenario=gpu-spatial-analysis.minimum-bounds rung=formula caption="Area minimised over the hull's edge-aligned rectangles"}

::lens{scenario=gpu-spatial-analysis.minimum-bounds rung=kernel caption="One thread per park walks its hull"}

::lens{scenario=gpu-spatial-analysis.minimum-bounds rung=graph caption="Labels, convex hull, then one node per requested shape"}

### `GPUPolygonTriangulation`

Triangulates polygons with holes into vertex-index triangles using Earcut, with a monotone fallback for large polygons.

::lens{scenario=gpu-spatial-analysis.polygon-triangulation rung=result caption="Grey: 51 parks · blue: Earcut triangles, corners gathered on the GPU from the indices"}

Earcut on the GPU (`earcut`, deck.gl `PolygonLayer` tessellation, geo `TriangulateEarcut`, Sedona
`ST_TriangulatePolygon` as earcut, not constrained Delaunay). Props: the four-level layout (`positions`,
`featureOffsets`, `polygonOffsets`, `ringOffsets`), `output: {indices, valid, triangleCount?, triangleOffsets?}` and
`maximumWork` (default 4M steps, roughly rings of a few thousand vertices). Slices, `valid` and
`triangleCount` are per polygon; the polygons of feature `f` are `[featureOffsets[f], featureOffsets[f + 1])`. The first ring is the shell and the others holes, with any winding.
`GPUPolygonTriangulationOperation` and `CPUPolygonTriangulationOperation` capture their
shape, work/routing options, spatial context and graph port names at construction.
Both are public from `@luma-contributors/analysis/gpu-spatial-analysis`, with
`PolygonTriangulationOperationProps`: geometry columns are graph value names, `polygonCount`
and `indexCapacity` declare the shape, and output names declare `uint32` `indices`, per-polygon
`valid` and optional `triangleCount`/`triangleOffsets` (the latter includes a terminal entry).
There is no global compact count; read each polygon's live triangle prefix in its own slice.
Later edits to the caller's props or output map cannot change the declared outputs or
the lowered/executed operation. Input graph values still supply fresh geometry each run;
construct a new operation to change its shape, options or ports.
The CPU function and operation enforce a positive uint32 `maximumWork` per polygon (default
4,000,000 elementary steps). Budget exhaustion publishes `valid = 0`, `triangleCount = 0`
and first-vertex failure padding, discarding partial triangles. The budget resets for each
polygon. The CPU reference uses un-hashed Earcut; its work count can differ from the GPU's hashed
path. Both forms honor `largePolygonMethod` (default `'monotone'`), its vertex threshold and total
routed raw-vertex capacity. With `'none'`, both fail the committed `wavy_grid_holes` case at 1,000
steps; the monotone retry completes it. Both operation constructors reject
zero budgets; dynamic geometry contents still change on every run.
The ear search's diagonal-midpoint inside test is an exact parity (the Simulation-of-Simplicity rule of
`utils/exact-geometry-wgsl.ts`), not an f32 ray crossing.
The hole bridge is exact as well: the shell edge that the ray from a hole's leftmost vertex meets first, the
vertices inside the bridge triangle, the candidate with the smallest angle to the ray (collinear candidates
keep the nearer one, as in Earcut) and the order of holes that share their leftmost vertex are decided by
orientation tests, so a hole a few float32 steps from a shell edge, two shell edges that the ray crosses
closer than float32 resolution, and bridge candidates in almost the same direction are bridged correctly.
CPU and GPU layout preparation skip degenerate rings and scan triangle slice capacities. A ring is degenerate
when it has fewer than three vertices or every first-vertex fan triangle has exact orientation zero;
uncertified orientations are retained, matching `GPUStudyWindowPreparation`. Empty polygons and polygons
with a degenerate shell contribute zero triangles, including any holes, and complete with `valid = 1`.
Other polygons own `3 * (vertices + 2 * holes - 2)` index slots after the skipped rings are removed.
Both Earcut and monotone triangulation retain that live-ring selection. Skipped rings do not become
monotone holes, and output indices still refer to original position rows. Their raw vertices continue
to count toward `monotoneMaximumVertices` when the polygon is routed to monotone.
Optional `triangleOffsets` has `polygonCount + 1` triangle offsets, including the terminal; polygon `p`
starts at index `3 * triangleOffsets[p]`. Non-degenerate layouts retain their original slices and triangles.
`getPolygonTriangulationIndexCount(vertexCount, ringCount, polygonCount)` returns a safe capacity:
`3 * max(0, vertexCount + 2 * ringCount - 4)` when polygons exist, otherwise zero. Smaller legacy buffers
are still accepted, with insufficient slices flagged invalid. Indices refer to rows of `positions`.
Unused polygon slots hold `(first, first, first)`; spare capacity is zeroed. With no positions, the used
triangle count is zero and nothing should be drawn. `valid[p]` is 0 for untriangulable rings, a hole that
cannot be joined to the shell, non-finite coordinates, scratch
overflow or exceeded `maximumWork` (the slice is then all degenerate, unless the monotone path completes it). One
invocation per polygon, so Earcut scales with polygon count, not ring size; ear tests use Earcut's z-order hash
above 80 vertices (`useZOrderHash`). Orientation tests use the exact predicate of
`GPUSegmentIntersection`. Empty rings and polygon slots from `GPURectangleClip` are accepted directly.
Triangle area equaled Shapely `area` and the triangle count equaled the `earcut` npm
package on 14 hand-built cases (order differs), and area matched on 60 random polygons. A seeded search
(`gpu-polygon-triangulation-search.spec.ts`) triangulates random polygons with up to 12 holes, on an integer
lattice and at projected-metre magnitude down to float32 resolution, and checks in exact arithmetic that the
triangles tile the polygon (non-zero areas, every triangle inside, no two overlapping, areas summing to the
polygon area), with the triangle count of the `earcut` package (3.2.4) where that package tiles the polygon.

A result flagged `valid = 1` is a tiling of the polygon whenever the polygon is valid (simple rings, holes
inside the shell and outside each other; any winding). Rings may touch at single points, vertex to vertex or
a vertex of one ring inside an edge of another. More precisely, the positive-area triangles tile the polygon outside its holes;
the monotone route may also emit counted zero-area rows at collinear vertices or touching holes.
These counted zero-area rows retain their original source indices, including distinct input rows
with equal coordinates. They are geometry rows, not failure padding: padding is outside `triangleCount`
in each polygon's slice. In the ten-by-ten square with two two-by-two holes touching at `(4,4)`,
monotone emits 14 rows (12 positive-area and 2 zero-area), versus Earcut's 12; both cover area 92.
The zero-area source triples are `[9,6,8]` and `[11,8,6]`, with rows 6 and 8 coincident but distinct.
Here input rows are the shell `[(0,0),(10,0),(10,10),(0,10)]`, then hole
`[(2,2),(2,4),(4,4),(4,2)]`, then hole `[(4,4),(4,6),(6,6),(6,4)]`.
Do not replace these triples with `(first,first,first)` or weld their source rows when preserving provenance.
Consumers that require positive-area faces, such as an area-sampling frame, must filter these rows.
Three departures from Earcut make the Earcut tiling contract hold. Where Earcut
cures a local self-intersection of its working ring by writing a triangle across it, the port flags the
polygon: that triangle is the only step after which the triangles written and the ring that remains no
longer add up to the polygon boundary. A hole that cannot be joined to the shell flags the polygon instead of
being dropped, and so does a predicate that cannot be certified. What is left writes only counter-clockwise
ears of exact positive area whose boundaries sum to the polygon boundary, so the number of triangles over a
point is the polygon's winding number there. An invalid polygon (rings that cross, a hole outside its shell)
is flagged, or covered as often as its rings wind: **behavior change** for such input, which Earcut's cure
used to return as valid.

A hole whose leftmost vertex lies inside an edge of another ring is joined there: the vertex is inserted into
the edge (exact on-segment test) and the bridge has zero length. Two holes that share their leftmost vertex
are ordered by the edge that leaves it, also when that vertex is repeated, and of two edges that the bridge
ray meets at one point the one whose side holds the hole is taken. On 126,382 valid polygons with up to
twelve holes (90,985 on integer lattices and lattice shears with coordinates up to six million, 35,397 of
them again at projected-metre magnitude, half of those at float32 resolution; four in five with touching
rings) the Earcut port returned 126,381
tilings and flagged one, a 32-vertex, six-hole sliver at float32 resolution. The diagonal midpoint
rounds before the exact parity test. The regression in
`polygon-triangulation-midpoint-rescue.node.spec.ts` checks a reference tiling in exact arithmetic.
The default WGSL route retries the projected sliver and reports `valid = 0` and
`triangleCount = 0`. The `earcut` package (3.2.4) returned a wrong triangulation
for 641 of them. Before these rules the port flagged 535 and returned 32 wrong triangulations as valid.
The pinned sample is `gpu-polygon-triangulation-touching-rings.spec.ts` (Shapely validity and area,
`test/oracles/polygon-triangulation-touching-rings.py`). Delaunay variants
are separate because this contributor preserves polygon constraints and holes.

Large polygons (`largePolygonMethod`, default `'monotone'`; `'none'` keeps `valid = 0` past `maximumWork`).
A polygon with at least `monotoneMinimumVertices` vertices (default 4096, all rings) skips Earcut, and every
polygon on which Earcut fails (`maximumWork` exceeded or no valid split) is retried, by a parallel y-monotone
decomposition (de Berg et al., chapter 3) followed by a linear stack triangulation of each monotone piece.
The output contract is unchanged: the same slice, `valid` and `triangleCount`, unused slots degenerate, and
polygons that Earcut triangulates are bit-identical to `'none'`. The steps are data parallel and dispatched
over the vertices of routed polygons only, sized by GPU-resident counts: clean the rings (consecutive
duplicates and the closing vertex dropped), rank the vertices in sweep order (y descending, x ascending, row
last, a total order that needs no special case for equal y), orient the rings (shell counter-clockwise, holes
clockwise) and classify every vertex as start, end, split, merge or regular with the exact orientation, find
the edge directly left of every split, merge and right-boundary vertex through the shared edge-slab index,
derive the helper diagonals from the members of each left edge sorted by (edge, rank), order the at most four
diagonals of a vertex by exact angle, label the pieces by pointer jumping on the half-edge `next` pointers
(rounds in GPU-gated pairs), and triangulate each piece on one invocation. A piece is triangulated by one
invocation, so a single huge convex piece is linear but not parallel. Triangles are counter-clockwise, and a
polygon with collinear points keeps zero-area triangles (`triangleCount` counts them), which Earcut would
have filtered. `valid` is 0 when the piece triangles do not add up to `vertices + 2 * holes - 2`, a chain is
not monotone, a predicate is uncertain, a diagonal is out of order, a walk does not close, a ray finds no
edge, or a triangle would be clockwise. The triangles of the pieces sum to the polygon boundary by
construction (every ring edge is in one piece, every diagonal in two with opposite directions, and each
triangle replaces two consecutive edges of its piece by the third side), so with no clockwise triangle a
valid result tiles a valid polygon; triangles of zero area between collinear vertices add nothing. Not
detected: rings that cross or overlapping holes that leave all of these consistent, which are then covered
as often as the rings wind. Not supported (flagged invalid by the monotone path): most polygons whose rings
touch at a vertex (87 of every 100 in the search above; the others are tiled). The clockwise test is what
flags the rest of them: without it the path alone returned 106 wrong triangulations as valid on those 126,382
polygons, and one in the default configuration on a polygon of 4,306 vertices that `'none'` tiles. A polygon that
skipped Earcut and that the monotone path flags
(or that exceeds the capacity) is then given to Earcut within `maximumWork` in a second pass, so `'monotone'`
never does worse than `'none'`: it is valid wherever `'none'` is, and a polygon the monotone path returns as
valid is a tiling. Cost: the sweep sort, the member sort and the scans are sized by the capacity
(`monotoneMaximumVertices`, default all vertices, at most `getGPUPolygonTriangulationMonotoneMaximumVertexCount(device)`,
3,355,443 on a default device), so they run even when no polygon is large; pass `largePolygonMethod: 'none'` or a
smaller capacity for inputs known to be small. Large polygons beyond the capacity (in row order) go to the
Earcut fallback pass. Inputs with more rows than that limit skip the monotone path entirely and behave like `'none'`; only an explicit `monotoneMaximumVertices` above the limit throws. Scratch is roughly 100 `uint32` words per vertex (the largest binding, the pointer-jumping arrays,
is 40 bytes per vertex). The GPU spec `gpu-polygon-triangulation-monotone.spec.ts` checks polygons of 5,000 to
200,000 vertices against the area of Shapely and of `shapely.constrained_delaunay_triangles`
(`test/oracles/geometry-triangulation-large.py`), the exact triangle count, and the cancellation of the directed
triangle edges to the polygon boundary (which proves coverage without overlap); the CPU model of the algorithm
and the WGSL kernels (in a WGSL interpreter) are checked on adversarial polygons: combs, spirals, stars, 50 holes,
collinear runs, equal heights, duplicate vertices and random polygons.

Maximum: the scratch holds `2 * vertices + 5 * (rings - polygons) + 8 * polygons` nodes (`getPolygonTriangulationNodeCount`; one node per hole more than before 2026-11-11, for the vertex inserted into a touched edge), at most `getGPUPolygonTriangulationMaximumNodeCount(device)` (4,793,490 on a default device, 28 bytes per node; 8,388,608 with `useZOrderHash: false`). `GPURandomPointsInPolygon` and `GPUDotDensity` triangulate internally and apply the same limit under their own ID.

Planar only: `spatialContext` defaults to native planar coordinates and a longitude-latitude context throws; project to a planar frame first (`createGPULocalFrame`, `GPULocalFrameProjection`). Orientation signs are exact.

#### How it computes

{/* lens:GPUPolygonTriangulation */}

::lens{scenario=gpu-spatial-analysis.polygon-triangulation rung=datum datum=0 caption="Winnemac Park: triangle count and whether Earcut finished"}

::lens{scenario=gpu-spatial-analysis.polygon-triangulation rung=kernel caption="One thread per park clips ears from its ring list"}

::lens{scenario=gpu-spatial-analysis.polygon-triangulation rung=graph caption="Layout preparation, Earcut and monotone fallback, then the display gather"}

<a id="constrained-delaunay-triangulation"></a>

### `GPUConstrainedDelaunayTriangulation`

Use `GPUConstrainedDelaunayTriangulation` for a valid planar polygon's interior mesh, retaining
shell and hole boundaries as constraints. It starts with the polygon triangulation above, then
performs bounded Lawson flips of strictly illegal interior edges; cocircular diagonals stay put.
The input is the four-level polygon layout, not an unconstrained point cloud. Output indices
refer to original position rows. `valid`, `triangleCount`, optional `triangleOffsets`, padding
and counted zero-area rows follow [`GPUPolygonTriangulation`](#gpupolygontriangulation).
The per-polygon `output.status.converged` is independent of `valid`. If illegal edges remain
after `maximumFlips`, the mesh stays valid and reports `converged = 0`.
The GPU's `flipMethod: 'auto' | 'serial' | 'parallel'` selects scheduling, not another constraint rule.

`GPUConstrainedDelaunayTriangulationOperation` and `CPUConstrainedDelaunayTriangulationOperation`
are public from `@luma-contributors/analysis/gpu-spatial-analysis`, with
`ConstrainedDelaunayTriangulationOperationProps`. They take graph names for `positions`,
`featureOffsets`, `polygonOffsets` and `ringOffsets`, compile-time `polygonCount`/`indexCapacity`,
and graph output names for scalar `uint32` indices, per-polygon `valid`, optional `triangleCount`,
optional terminal `triangleOffsets`, and required per-polygon `status.converged`.
Read only `triangleCount[p]` triples from polygon `p`'s slice; indices outside that prefix are padding.
Both graph forms require at least one polygon slot and one index row; empty polygon slots are
allowed. Their pure CPU function also accepts zero-length outputs.

The GPU form lowers to the bounded contributor. The CPU form uses budgeted un-hashed Earcut
and the selected monotone route for the initial mesh. Both forms accept an integer
`maximumFlips` from 1 to 4,294,967,294 per polygon and check for an illegal edge after the last
permitted flip. The GPU defaults to 4,096 flips per polygon. The CPU flips to completion when
the option is omitted. The CPU uses arbitrary-precision predicate fallbacks for all finite
float32 exponent spans, while the GPU's incircle fallback is bounded to span 55. Initial triangulations
can differ with GPU hashing. Both forms preserve slice allocation and hole exclusion.
See the [historical raster-expansion route](../gpu-raster/expansion.md#operations-and-contracts)
for capability C24; this task destination preserves that page's URL.

### `GPUDelaunayTessellation` and `GPUVoronoiDiagram`

`GPUDelaunayTessellation`: Scratch triangles are bounded by 1,073,741,823 and output triangles by
1,431,655,765, in addition to device bindings.

`GPUVoronoiDiagram`: Triangle and segment counts are bounded by 357,913,941 and 1,073,741,823
respectively, with device bindings imposing lower limits.

**`GPUDelaunayTessellation`** — Triangulates planar points into counter-clockwise triples of point rows, with exact predicates.

::lens{scenario=gpu-spatial-analysis.delaunay-tessellation rung=result caption="Grey dots: 319 Wicker Park places (every fourth) · blue: their Delaunay triangles"}

**`GPUVoronoiDiagram`** — Derives clipped Voronoi edges from Delaunay triangles and optionally publishes bounded polygon cells with source-site rows.

::lens{scenario=gpu-spatial-analysis.voronoi-diagram rung=result caption="Same 319 places · blue: Voronoi edges, hull rays clipped 100 m beyond the places"}

`GPUDelaunayTessellation` builds an unconstrained planar point triangulation by parallel insertion
and flipping. Exact duplicate coordinates use first-row ownership. Collinear input produces no
triangles, so the Voronoi edge output is empty. The optional [bounded polygon output](#bounded-voronoi-cells)
constructs cells from collinear sites directly. Simulation of Simplicity on row order (a lifted
perturbation) breaks cocircular ties, giving a unique perturbed triangulation for any parallel
schedule. Every output triangle is counter-clockwise, rotated so its smallest row comes first, and the
rows are sorted by their first two indices.
`output.status` uses canonical `count`, exact `requiredCount`, `overflow`, and optional
`invalidCount`; `status.duplicateCount` reports discarded site rows. Optional `status.converged`
is one only for successful convergence, `status.iterationCount` counts active steps, and
`status.iterationLimitReached` distinguishes budget exhaustion from invalid input. Use
`getDelaunayMaximumTriangleCount(pointCount)` for the general-position upper bound.
Grouped `triangleCounts` and `triangleOffsets` describe the unclamped required layout, even when
output capacity truncates the stored triangles. Intersect each group's range
`[triangleOffsets[g], triangleOffsets[g] + triangleCounts[g])` with `[0, status.count)` before
indexing the triangle output. For required counts `[2,2,0]`, offsets `[0,2,4]` and capacity one,
the readable group lengths are `[1,0,0]`.

#### Delaunay operation forms

`GPUDelaunayTessellationOperation` and `CPUDelaunayTessellationOperation` are public from
`@luma-contributors/analysis/gpu-spatial-analysis`, with `DelaunayTessellationOperationProps`.
They take a `positions` graph value name (`float32x2`, planar position units), triangle `capacity`,
and optional `groups: {ids, count}` (`uint32` labels). `output.triangles` declares `capacity`
`uint32x3` source-row triples. Required one-row `uint32` `status.count`, `requiredCount` and
`overflow` delimit the readable prefix and its unclamped requirement. Optional diagnostics
use the same status names described above. Grouped input and `output.groups` are supplied together;
group `triangleCounts`, optional `triangleOffsets`, and `status.converged` have one `uint32` row
per group. Their required ranges must still be intersected with the global readable prefix.

The GPU form uses parallel insertion and bounded Lawson rounds. The CPU form uses sequential
cavities, exact arbitrary-precision predicate fallbacks, and no GPU step/scratch/command budget;
`iterationCount` counts inserted distinct finite sites rather than GPU active rounds, and
`iterationLimitReached` is always zero. It retains first-row duplicate ownership and row-order
cocircular tie breaking. CPU padding is zeroed; GPU rows beyond `status.count` are unspecified.
Both Delaunay graph forms accept `capacity: 0`, as does the pure CPU function. This count-only
route allocates no triangle rows; read `status.requiredCount` for demand, `status.count` for the
stored prefix and `status.overflow` for truncation. Three noncollinear sites such as
`(-1,0),(1,0),(0,3)` give `count = 0`, `requiredCount = 1`, `overflow = 1` at zero capacity.
This measures the result's required triangle capacity without claiming that any triangles were stored.

#### Construction and Voronoi consumption

The first three steps insert a seed simplex: the first and last distinct sites in the coordinate-bit
sort, then the first site not collinear with that edge (exact orientation). This puts a lone apex
into the triangulation before bulk insertion of collinear sites, preventing the former linear flip
chain. Collinear input simply skips the third seed. Subsequent steps insert, in parallel, one site into every triangle that still contains one (the site of
smallest pseudo-random priority, a bijective hash of its row; a site on an edge splits both triangles of
the edge), then runs one parallel Lawson flip pass: an edge whose quad fails the exact in-circle test
flips when it holds the smallest key of both of its triangles. Insertion is valid in any triangulation
and exact Lawson flipping converges from any planar triangulation, so no repair stage is needed (gDel2D
needs star splaying only because its float flips are inexact). Steps stop on the GPU when every site is
in and no edge is illegal: the remaining steps are indirect dispatches of nothing. The initial budget
`B = 4 ceil(log2(n + 2)) + 32 + ceil(sqrt(n) / 2)` now continues on those same GPU state words up to
`T = min(4096, max(B, 2n + 32))` steps for nonempty input. Eligibility for the short parallel
schedule and serial GPU continuation requires both `pointCount ≤ 2048` sites and allocated scratch triangles
`2 * pointCount + max(groupCount, 1) + 7 ≤ 4104`, including empty groups. On that route
`P = min(B, T)` rounds are encoded in parallel. The two bounded GPU continuation kernels are added
only when `P < T`; they finish any remaining insertion
and then exact Lawson legalization with one active invocation each. They reuse the topology and
predicates, without CPU readback or
reducing the iteration limit. For 3 sites, `P = 45` and `T = 45`: no continuation kernels are
encoded. For 10 sites, `P = 50` and `T = 52`: two continuation kernels are encoded.
Empty input encodes zero rounds and no continuation kernels.
At 1,000 sites this encodes 794 iteration nodes instead of 18,288.
Exceeding either bound retains parallel execution for every allowed round, with nine nodes per
round. For 2040 sites, 17 groups allocate 4104 scratch triangles and encode 99 parallel rounds;
18 groups allocate 4105 scratch triangles and encode 4096 parallel rounds. The GPU phase counter
keeps parallel steps on the same nine pipelines; no host iteration enters shader source or overrides.
Active work is O(n) per pass, with no universal logarithmic convergence claim. The rare small-input continuation trades
parallel throughput for fewer encoded dispatches; its worst-case latency remains input-dependent.
At the documented maximum, unconverged work retains the currently accepted real triangles,
increments `invalidCount`, and publishes `converged = 0`, `iterationLimitReached = 1`,
`approximation = 1` and the actual `iterationCount`. This partial triangulation may omit sites
and need further legalization; consumers requiring a complete Delaunay triangulation must reject it.
This is a bounded
safety net, not a proof that every arbitrary Lawson chain finishes in 4096 steps. The CPU WGSL executor
checks 2000 collinear-plus-apex sites against `T = 2n - 2 - h` (1998 triangles) and exact empty circles.

The starting super triangle is symbolic: its three vertices are points at infinity (towards +x, +y and
-x, with infinitesimally tilted directions and hierarchically growing radii), never finite coordinates.
Every orientation or incircle test that touches one reduces to exact comparisons of real coordinates:
a triangle with one infinite vertex has the half-plane left of its real edge as circumcircle (a site on
the edge's line is inside only when strictly between the endpoints), and a triangle with two or three
infinite vertices is decided by one exact orientation sign. Real hull triangles are therefore never
lost to a finite super vertex, so the result is the complete Delaunay triangulation of the convex hull,
`2n - 2 - h` triangles for `n` distinct sites and `h` hull-boundary points. An earlier finite
supertriangle (corners at 32 extents) dropped hull triangles, for example 2 of about 1200 for 600
uniform points and 51 of 185 for a 1e-2-thick band.

`GPUVoronoiDiagram` consumes those triangle rows and their GPU-resident count without readback.
Optional Delaunay `candidateOverflow` and `uncertainCount` receive zero; `approximation` is one
when iteration exhaustion retains partial topology and zero after a successful solve. These
diagnostics are also available on the Delaunay GPU operation and CPU form.

Forward the triangle producer's available failure evidence through `triangleStatus`. Either
`overflow != 0` or `candidateOverflow != 0` reports upstream capacity loss. `converged = 0`
reports solver exhaustion, and any supplied `complete` word other than one reports a failed
certificate. Each condition suppresses derived geometry. When `triangleStatus` is supplied,
requesting more rows than the triangle view contains also suppresses derived geometry and reports
upstream capacity loss. Solver exhaustion and certificate failure alone clear both capacity flags.

For otherwise valid triangles, let `R` be the required clipped segment count from complete input
and `C` the final segment capacity. These counts refer to the edge output. The optional status
fields appear when their views are supplied.

| Input/result condition | `count` | `requiredCount` | `converged` | `complete` | `overflow` | `candidateOverflow` |
| --- | --- | --- | --- | --- | --- | --- |
| Complete input and sufficient final capacity | `R` | `R` | `1` | `1` | `0` | `0` |
| Reported solver exhaustion or failed certificate, with sufficient storage | `0` | `0` | `0` | `0` | `0` | `0` |
| Reported triangle capacity loss, or oversized requested count with `triangleStatus` supplied | `0` | `0` | `0` | `0` | `1` | `1` |
| Final segment overflow with complete input | `C` | `R > C` | `1` | `0` | `1` | `0` |

Completeness reflects the requested count, local validation and the producer evidence actually
supplied. A producer that already clamped its triangle count can hide capacity loss if its
capacity status is omitted. Zero required segments under suppression describes the current
publication. Without `triangleStatus`, an oversized `triangleCount` uses the readable prefix for
edges. `requiredCount` describes that prefix, `count` is clamped to `C`, `candidateOverflow = 1`,
`converged = 0`, and `complete = 0`. In this case `overflow` reflects final segment capacity and
the polygon output is suppressed. The Voronoi lens supplies Delaunay overflow and convergence.

Voronoi performs no iterative solve: optional `iterationCount`, `iterationLimitReached`,
`uncertainCount` and `approximation` receive zero, even after upstream solver exhaustion. Those
local zeros do not replace the producer's solver evidence. Optional `converged` is one only when
no input triangle was rejected (`invalidCount = 0`), the requested triangle count fits the view
and supplied upstream evidence is successful; it does not certify final capacity. Optional
`complete` additionally requires the segment demand to fit the final capacity. Ordinary float32
rounding still applies. `converged` must use a separate physical buffer from `invalidCount`. `complete` must use a
separate physical buffer from both `invalidCount` and `requiredCount`, even for disjoint byte
ranges, because its publication reads both diagnostics. A disjoint packed
`requiredCount`/`converged` layout remains supported when no completeness destination aliases
those reads. `count` and `overflow` must use a separate physical buffer from `requiredCount`.
`unresolvedCount` is unsupported and rejected at construction. Status fields are
rewritten on every submission. Output slots beyond `count` are not written.
Internal edges connect adjacent circumcenters; hull bisectors extend to a dynamic one-row
`clipBounds` view. Its compact `float32x4` segments retain the two source site IDs and canonical
bounded status. Input triples may have either winding; hull rays always point away from the
opposite site. Voronoi and alpha hull share independently power-of-two-scaled edge equations,
preserving the short-axis component when edge lengths differ greatly. The center is restored after
adding its origin in a scaled frame, so an overflowing relative offset or radius does not invalidate
a representable center. Hull directions use scaled endpoints when subtraction would overflow;
ray exits come from the clip bounds without a fixed distance cap.
Collinear triangles, an uncertifiable orientation, or an unrepresentable final center produce no
Voronoi edges and increment `status.invalidCount` when supplied. The solve remains float32;
exact orientation does not promise an exact center for nearly collinear triangles.

Circumcircle conditioning matters independently of the predicate sign. Two nearly cancelling
products may produce a zero cross or a nonzero but inaccurate cross after edge subtraction rounds.
The shared Voronoi/alpha-hull construction detects cancellation when the cross magnitude is at
most `2^-10` times the sum of the product magnitudes. It chooses an origin incident to the edge
with the smallest maximum component magnitude, preserving the nearby vertices' separation, and
recomputes the product difference with integer significands. Correcting the products alone cannot
recover an edge component already lost during subtraction. Scaled center restoration then adds
that selected origin before returning to the original coordinate scale.

The two integer controls are `(0,0),(8192,8191),(8191,8190)` and
`(0,0),(8388608,8388607),(8388607,8388606)`: both have exact determinant -1 and
exercise product cancellation. Separate symmetric dyadic probes use `(1,1),(u,0),(0,u)`,
`u = 2^-26`, with analytic center `(0.5000000037252903,0.5000000037252903)`.
The asymmetric dyadic probes use `(1,1),(0,2^-26),(2^-24,0)`, with center
`(0.2000000247359275,0.7999999871850011)` and radius `0.8246211042342516`;
an earlier construction returned `(0,1)` and radius 1 despite a nonzero cross. Both dyadic
families test all three cyclic orders. Public-consumer probes separately check clipped Voronoi
bisectors and alpha-hull retention at circumradius 0.9. The earlier thin-integer helper test log
records a device pass for its tested revision; it does not qualify the later origin-selection
change or public-consumer outputs. Only retained device readbacks qualify the specific fixture,
revision and output fields read. Current dyadic/cyclic-order and public-consumer device readbacks
remain pending; interpreter and arithmetic-model results are not device qualification.

For adjacency, require a positive-length shared Voronoi boundary. Cocircular triangles can have
equal circumcenters, so a Delaunay diagonal alone does not establish Voronoi neighbors. The square
probes check both triangulations and retain active segment rows, site IDs and counts when run.
No retained device observation here establishes whether a counted zero-length diagonal is emitted;
do not infer one from the triangle indices or present it as an observed row.

Both operations are deterministic for a fixed row order and use finite planar float32 coordinates.
Delaunay orientation and incircle tests are adaptive exact on those coordinates. Project longitude/latitude
input to a planar frame with `createGPULocalFrame` and `GPULocalFrameProjection` before supplying it.

#### Bounded Voronoi cells

Supply `output.polygons` alongside the required edge views to publish one closed, counter-clockwise
convex ring per distinct site whose float32 intersection with the clip rectangle has positive area.
Site positions and the dynamic `clipBounds` row share a planar frame. Each coordinate must be zero or a finite normal
float32 value, and each minimum bound must be strictly below its maximum. Clipping uses the closed
rectangle. A site outside the rectangle can still own a cell. Coincident sites, including signed
zeros, use the lowest source row.

The polygon pass reuses the sorted Delaunay edge topology. It starts each cell at the rectangle
and clips it against the bisector half-plane of every incident neighbor. Supply triangles for the
complete, ungrouped site set. With zero active triangles, a single distinct site owns the
rectangle, and exactly collinear sites use the preceding and following distinct sites in
lexicographic coordinate order. Noncollinear sites require triangle topology. The headless
comparison fixture checks cell ownership and total area against independent all-site float64
half-plane clipping.

Import `GPUVoronoiPolygonOutput` and `GPUVoronoiPolygonStatus` from
`@luma-contributors/analysis/gpu-spatial-analysis`. Set `geometry.kind` to `'polygons'`. For feature
capacity `F`, supply `sourceFeatureRows` as `F` packed `uint32` rows and
`geometry.featureOffsets`, `geometry.polygonOffsets` and `geometry.ringOffsets` as `F + 1`
packed `uint32` rows each. Supply `geometry.positions` as a packed `float32x2` view with its own
vertex capacity. Every feature has one polygon and every polygon has one ring. Ring `r` occupies
`[ringOffsets[r], ringOffsets[r + 1])`, including its repeated first vertex. Read source ownership
in ascending row order through the first `status.count` rows. Unused source rows contain
`0xffffffff`, and unused vertex bytes are unspecified.

Each submission writes the full offset tables. The feature and polygon offsets increase by one
through the live terminal and repeat `status.count` from there onward. Ring offsets repeat
`status.vertexCount` from the live terminal onward. Empty output zeros all three tables. The unused
slots therefore describe empty ranges when the full geometry views feed a consumer such as
`GPUBufferSurface` on the same graph, including after a smaller replay. Use nonoverlapping writable
views and keep their aligned binding ranges disjoint when used together in a dispatch.

Each polygon status view contains one `uint32` word. Edge and polygon final capacities and status
are independent.

| `output.polygons.status` field | Meaning |
| --- | --- |
| `count`, `requiredCount` | Written feature count and feature demand before final publication. |
| `vertexCount`, `requiredVertexCount` | Written vertex count and vertex demand before final publication, including closing vertices. |
| `overflow` | Final feature or vertex capacity truncated the output to a prefix of whole rings. |
| `complete` | One when all eligible cells fit and the supplied input and polygon construction passed their checks. |
| `invalidCount` (optional) | Rejected site rows and active triangles, plus one for an invalid clip window. |
| `candidateOverflow` (optional) | Inherited triangle capacity loss or a site above the neighbor limit. |
| `unresolvedCount` (optional) | Rows with missing, inconsistent or unsupported neighborhoods or numerical construction failure. Each row touching one or more edges incident to more than two triangles is counted once. |

Upstream loss, invalid inputs and detected structurally incomplete topology suppress all cells.
Topology checks detect missing site owners, references to non-owning duplicates and edges incident
to more than two triangles. The caller supplies valid Delaunay coverage. A triangle with an
unrepresentable circumcenter is rejected by the shared validity stage. A per-site neighbor-cap or
numeric failure can omit just that cell. Required counts then cover the rings that reached
publication. Check polygon `complete` before treating the published subset as the full diagram.

A cell uses at most 64 distinct neighbors and 69 vertices including closure. Ring scratch takes
552 bytes per site, and neighbor-link scratch takes 16 bytes per slot of
`max(siteCount, 3 * triangleCapacity)`. Device binding limits apply in addition to the edge limits
above. Clipping uses float32 with power-of-two scaling. Axis-aligned bisectors check rounded zero
evaluations with the exact orientation predicate and report a rounded false tie as unresolved. A
ring entirely inside the cancellation band of an oblique bisector is unresolved. Individual
oblique crossings and boundary classifications use float32, and independently clipped rings can
differ by roundoff along their shared boundary. View
contents and clip bounds may change per submission. View shapes, the presence of `output.polygons`
and the planar spatial context are fixed at construction.

#### How it computes

{/* lens:GPUDelaunayTessellation */}

::lens{scenario=gpu-spatial-analysis.delaunay-tessellation rung=datum datum=0 caption="Triangle 0: three place rows, counter-clockwise, smallest row first"}

::lens{scenario=gpu-spatial-analysis.delaunay-tessellation rung=kernel caption="Exact incircle tests decide every Lawson flip"}

::lens{scenario=gpu-spatial-analysis.delaunay-tessellation rung=graph caption="Seed simplex, parallel insertion and flip rounds, then triangle publication"}

{/* lens:GPUVoronoiDiagram */}

::lens{scenario=gpu-spatial-analysis.voronoi-diagram rung=datum datum=0 caption="Segment 0: its endpoints and the two places it separates"}

::lens{scenario=gpu-spatial-analysis.voronoi-diagram rung=kernel caption="One thread per triangle edge joins circumcenters or casts a hull ray"}

::lens{scenario=gpu-spatial-analysis.voronoi-diagram rung=graph caption="Sorted edge keys give adjacency, then segments are compacted"}

### `GPUMeshDifferentialOperators`

Add `GPUMeshDifferentialOperators` to a command graph with `graph.add`. Supply packed
`float32x3` positions and `uint32x3` triangle indices. Use a native Cartesian coordinate frame
with the same linear unit on all three axes. An explicit `spatialContext` uses `planar` coordinates
with the `native` metric. Height participates in the intrinsic mesh metric.
Either triangle winding is accepted. For named-value graphs, use
`GPUMeshDifferentialOperatorsOperation` and declare `vertexCount`, `triangleCount` and the input
and output value names.

Supply caller-owned packed output views with the following shapes.

| View | Format | Rows |
| --- | --- | --- |
| `output.laplacian.rowOffsets` | `uint32` | `vertexCount + 1` |
| `output.laplacian.columnIndices`, `output.laplacian.values` | `uint32`, `float32` | `getMeshDifferentialEntryCapacity(vertexCount, triangleCount)` each |
| `output.mass` | `float32` | `vertexCount` |
| `output.gradient`, with `vertexValues` | `float32x3` | `triangleCount` |
| `output.divergence`, with `faceVectors` | `float32` | `vertexCount` |
| `output.geodesic.distance`, `output.geodesic.validity`, with `geodesic` | `float32`, `uint32` | `vertexCount` each |
| Each named status view | `uint32` | 1 |

Inputs use separate storage from outputs. Packed outputs can share a buffer at disjoint logical
offsets if used in separate dispatches. Outputs written together require disjoint aligned
bindings. Put divergence and its read-only mass view in separate buffers.

CSR rows contain strictly ascending columns and an explicit diagonal. The final row offset gives
the live entry count. The matrix stores the signed coefficients of the cotangent stiffness
`K = Gᵀ A G`, positive semidefinite in exact arithmetic, where `G` is the piecewise-linear
gradient and `A` is the face-area matrix. The strong Laplace–Beltrami operator is `−M⁻¹K`.
Each retained triangle contributes one third of its area to the lumped mass `M` at each corner.
The optional gradient is tangential and uses one scalar per vertex. The optional divergence
applies the mass-normalized negative adjoint `−M⁻¹GᵀA` to one ambient XYZ vector per triangle.
Its normal component contributes zero. A vertex with zero mass or a nonfinite incident vector
receives NaN divergence. Invalid faces, nonfinite scalars, or differences and gradients outside
float32 range produce NaN at the affected gradient rows.

The mesh accepts 3–65,535 vertices and 1–131,072 triangles. Allocate
`vertexCount + 9 × triangleCount` CSR columns and values. Malformed indices, repeated corners,
nonfinite coordinates and nearly degenerate or ill-scaled triangles are omitted and counted in
`output.status.invalidCount`. The greatest absolute edge component over the three edges must lie
within `[1e-8, 1e8]`. After dividing both edges from one corner by that scale, their cross-product
norm must be at least `1e-6`.

Assembly `status.code` is 1 if a vertex exceeds 128 retained incident triangles. CSR, mass and
divergence are unusable on that route. Code 2 marks unsupported stiffness. Each retained element
must have a conservative nonzero eigenvalue ratio bound `(3/4) / trace(K_face)²` of at least
`2^-22`. A diagonal sum that rounds away an entire positive incident contribution also triggers
code 2. This route writes CSR for diagnosis and suppresses geodesics. Mass and differential fields
still describe the retained geometry. Code 1 takes precedence over code 2. Assembly
`status.complete` is one when the code is zero and all supplied triangles participated.

For geodesics, pack `sourceVertex` and `timeStep` into a two-word `float32` parameter view.
The time step is in squared coordinate units, accepts `[1e-16, 1e16]` and is typically the square
of the mean edge length. The source must have retained incident mass. The heat step uses backward
Euler with natural boundary conditions. The two systems use Jacobi PCG, with the heat system
scaled by the time step and the Poisson unknown scaled by its square root. A zero or nonfinite
heat gradient contributes zero direction and clears completeness if it occurs on a retained
face in the source component. The Poisson system removes both couplings at the source and uses
a unit source diagonal. A component-wide additive shift puts the minimum at zero and preserves
potential differences. A source more than `1e-5 × sqrt(timeStep)` above this minimum triggers the
material undershoot status. Unseeded components publish NaN and zero validity.
[Geodesics in Heat, Crane, Weischedel and Wardetzky (2013)](https://arxiv.org/abs/1204.6216)

The graph can replay with updated positions, indices, fields, source and time step. Component
labeling uses up to 32 rounds. Each PCG solve defaults to `maximumIterations: 64` and accepts
1–128 iterations. `toleranceSquared` is the absolute squared residual tolerance of the scaled
systems and defaults to `1e-12`. The published luma.gl 10.0.0 `GPUJacobiPCG` takes that tolerance
as a host number. Both solves capture the same float32 threshold at construction, including for
status. A different tolerance or iteration budget requires rebuilding the graph.

| Geodesic status | Meaning |
| --- | --- |
| `code` | 0 ordinary estimate, 1 invalid source or time step, 2 source has zero retained mass, 3 unsupported assembly, 4 component budget exhausted, 5 heat solve failure, 6 Poisson solve failure, 7 nonfinite distance, 8 unresolved heat direction, 9 material undershoot below the source |
| `converged` | Both PCG residuals meet the threshold, heat directions resolve and distances are finite in the source component. |
| `iterationLimitReached` | Component labeling or a finite PCG solve exhausted its budget before meeting its convergence criterion. |
| `complete` | Code zero, converged distances cover the source component and all supplied triangles participated. |
| `approximation` | The heat method produced a distance field. |

A finite budget exit or codes 8 and 9 can retain valid per-vertex estimates with
`complete = 0`. Code 8 takes precedence over code 9. Omitted triangles also clear completeness
even if the retained mesh produces usable distances.

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUMeshDifferentialOperators,
  getGPUMeshDifferentialParameterValues,
  MESH_DIFFERENTIAL_PARAMETER_LENGTH,
  type GPUMeshDifferentialOperatorsProps
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/api';

export function addMeshDistances(
  graph: GPUCommandGraph,
  props: Omit<GPUMeshDifferentialOperatorsProps, 'geodesic'> & {
    output: GPUMeshDifferentialOperatorsProps['output'] &
      Required<Pick<GPUMeshDifferentialOperatorsProps['output'], 'geodesic'>>;
  }
) {
  const parameters = new GPUParameterBuffer(graph.device, {
    id: 'mesh-heat-parameters',
    format: 'float32',
    length: MESH_DIFFERENTIAL_PARAMETER_LENGTH
  });
  parameters.write(getGPUMeshDifferentialParameterValues({sourceVertex: 0, timeStep: 1}));
  graph.add(new GPUMeshDifferentialOperators({
    ...props,
    geodesic: {parameters: parameters.importToGraph(graph), maximumIterations: 64}
  }));
  return parameters;
}
```

Destroy the returned buffer when the graph no longer uses it.

{/* lens:GPUMeshDifferentialOperators */}

{/* parameters: GPUMeshDifferentialOperators generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUMeshDifferentialOperators` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUMeshDifferentialOperators`.

- Packer: `getGPUMeshDifferentialParameterValues(props)`, writes the `float32` parameter view.
  - Input port: `geodesic.parameters`.

Parameter-buffer settings packed by `getGPUMeshDifferentialParameterValues`:

| Field | Type | Description |
|---|---|---|
| `sourceVertex` | `number` | - |
| `timeStep` | `number` | - |

{/* /parameters */}

### `GPUMeshHelmholtzHodge`

`GPUMeshHelmholtzHodge` projects a piecewise-constant vector field on a triangle surface onto
gradients of a continuous piecewise-linear vertex potential. Add the contributor to a command
graph with `graph.add`. For named graph values, use `GPUMeshHelmholtzHodgeOperation` with
`vertexCount`, `triangleCount`, and names for every input and output leaf.
Import both classes from `@luma-contributors/analysis/gpu-spatial-analysis`.

| View | Format | Rows |
| --- | --- | --- |
| `positions` | `float32x3` | One native Cartesian XYZ row per vertex in a common linear unit |
| `triangles` | `uint32x3` | One vertex-index triplet per triangle, either winding |
| `faceVectors` | `float32x3` | One ambient Cartesian vector in triangle input order |
| `output.potential` | `float32` | One per vertex |
| `output.gradient`, `output.residual` | `float32x3` | One per triangle |
| `output.residualSquared` | `float32` | One squared Euclidean norm of the integrated weak residual |
| Each `output.status` field | `uint32` | One |

The packed outputs are caller-owned and use storage separate from the inputs. Writable views
must be disjoint. Views written together by one dispatch require disjoint aligned bindings.
The mesh admits 3–65,535 vertices and 1–131,072 triangles with up to 128 incident faces per
vertex. It requires the complete, numerically supported assembly described in
[`GPUMeshDifferentialOperators`](#gpumeshdifferentialoperators), including its face scale,
degeneracy and stiffness checks. The device must support eight storage bindings per shader
stage and the required packed storage sizes.

With per-face areas `A`, piecewise-linear gradient `G`, and lumped mass `M`, the stiffness is
`K = Gᵀ A G` and divergence at positive-mass vertices is `−M⁻¹Gᵀ A`. The projection solves
`K u = Gᵀ A X` and minimizes the area-weighted squared difference between the input field `X`
and the gradient `G u`. It forms the integrated right-hand side directly, avoiding a float32
division and multiplication by mass. Up to 32 labeling rounds identify components of the
structural vertex graph. The solve imposes a symmetric zero-potential constraint at the
lowest vertex ID in each component. Isolated vertices have zero potential.

The weak formulation includes boundary test functions, giving natural co-normal flux matching
`∂ν u = X · ν` at open boundaries, where `ν` is the outward tangent co-normal. The residual
`X − G u` retains any ambient-normal component and contains the remaining solenoidal and
harmonic contributions together. After Jacobi PCG, the operation measures
`||Gᵀ A (X − G u)||₂²` over all vertices, including the constraint vertices.

The safe magnitude for an integrated load at a free vertex is `2 ** 63 / sqrt(vertexCount)`,
rounded to float32. Larger finite loads are flagged before PCG squares them. The internal PCG
threshold is `min(toleranceSquared / (4 * vertexCount), 2 ** 62)`. The cap keeps the upstream
shader literal representable. The full weak residual check uses the caller's float32 tolerance.

| `status.code` | Meaning |
| --- | --- |
| 0 | Converged result or finite PCG budget exit |
| 1 | Incomplete mesh assembly, including an omitted face, excess incidence or unsupported stiffness |
| 2 | Component labeling failed to reach a fixed point in 32 rounds |
| 3 | Nonfinite face vector or integrated right-hand side |
| 4 | Free-row load exceeds the safe magnitude, PCG breaks down, or the solver residual is nonfinite |
| 5 | Nonfinite potential, projected field or measured weak residual |
| 6 | The PCG recurrence met its threshold and the full weak residual check failed |

A converged projection sets `complete = converged = 1`. A finite PCG budget exit publishes the
last iterate and sets `iterationLimitReached = 1` with `complete = converged = 0`. The residual
is provisional in that case. A nonzero code from `MESH_HODGE_CODE` clears `complete` and `converged` and
writes NaN to the numeric result fields. Code 2 also sets `iterationLimitReached = 1`.
Every run rewrites the fields and status. The operation performs no readback.

{/* lens:GPUMeshHelmholtzHodge */}

#### `GPUMeshHelmholtzHodge` parameters

| Field | Type | Description |
|---|---|---|
| `maximumIterations` (optional) | `number` | Jacobi PCG round budget in `[1, 128]`. Default `64`. |
| `toleranceSquared` (optional) | `number` | Absolute tolerance on the measured squared weak residual, in the squared units of the integrated load. Accepts values from float32 `1e-20` through the largest finite float32. Default `1e-12`. |

The context, port identities, row counts, budget and tolerance are compile-time. As with mesh
heat geodesics, the published luma.gl 10.0.0 PCG requires a host scalar tolerance. Changing
either solver parameter rebuilds the graph. Positions, indices and vectors can all change
between submissions on the same graph.

### `GPUMeshMeasures`

Import `GPUMeshMeasures` from `@luma-contributors/analysis/gpu-spatial-analysis` and add
`graph.add(new GPUMeshMeasures({mesh, output}))` after the mesh producer. The contributor reads
the GPU-reported live position and triangle prefixes. Use the producer's Cartesian storage
frame with one linear scale across all three axes. Recognized XYZ and compass labels must be
right-handed in storage order. For custom labels the caller must supply right-handed order.
Bounds use stored coordinates and exclude vertices unreferenced by usable faces. The frame
origin is metadata. Area and volume use squared and cubed storage units, respectively.

#### `GPUMeshMeasures` parameters

| Field | Type | Description |
|---|---|---|
| `id` (optional) | `string` | Graph contributor ID. Default `mesh-measures`. |
| `mesh` | `GPUIndexedMeshPort` | Packed `float32x3` positions, `uint32x3` triangles, frame and six required one-row `uint32` status views. Supply all three smoothing status views together when present. Normals and source rows are unused. |
| `output` | `GPUMeshMeasuresOutput` | Caller-owned, one-row packed destinations with disjoint aligned binding ranges. Use buffers separate from all mesh views, including companions, and one graph import handle per writable buffer. |

| Destination | Format | Meaning |
|---|---|---|
| `area` | `float32` | Area of usable faces. Zero for an empty usable prefix. |
| `minimum`, `maximum` | `float32x3` | Referenced bounds in storage-axis order. Each component is NaN when no face is usable. |
| `signedVolume` | `float32` | Algebraic volume in the supplied winding. NaN when `validity = 0`. |
| `boundaryEdgeCount`, `nonManifoldEdgeCount`, `inconsistentWindingEdgeCount` | `uint32` | Counts of distinct indexed edges with one incident face, more than two, or exactly two with the same direction, respectively. |
| `validity` | `uint32` | One when signed volume meets the input, topology and numerical conditions below. |
| `status.complete`, `status.inputIncomplete`, `status.invalidCount` | `uint32` | Completeness of area, bounds and incidence, upstream loss flag, and number of excluded faces. |
| `status.converged`, `status.iterationLimitReached`, `status.unresolvedCount` (optional) | `uint32` | Component-labeling diagnostics and count of withheld face-volume terms. Both iteration flags are zero when labeling is skipped. |

The mesh has capacity for at most 8,388,608 positions and 1,048,576 triangles, subject to the
device's packed storage and scratch limits. The status-capture kernel can use eight storage
bindings when smoothing status is supplied. Work scales with the supplied capacities. Live
counts are clamped to capacity. Missing producer completeness, overflow, mismatched required
counts or a smoothing budget exit sets `status.inputIncomplete`. Faces with bad indices,
repeated corners, nonfinite coordinates, coordinate magnitude above `2 ** 30`, or a degenerate
or unsupported normal are excluded. The largest absolute normal component must be at least
`2 ** -120`. Area and edge counts are zero with no usable faces. Complete open and empty inputs
can give `status.complete = 1` while volume is unavailable. Every output is rewritten on replay.

#### How it computes

Face normals use filtered projected determinants and share mesh sampling's exact fallback on the
original coordinates for cancellation-prone projections. The fallback rounds the determinant
toward zero to float32. Exactly collinear faces contribute no area or edges. Faces whose exact
fallback is unsupported are included in `status.invalidCount`. The same stored normal is used for
area and volume. Two stable luma.gl sorts group canonical pairs of vertex indices. Coincident
positions with different indices remain distinct. Weld a triangle soup before measuring shared edges.

`validity = 1` requires complete input, at least one usable face, two oppositely directed incidents
per edge, component convergence within 32 GPU-gated rounds and usable signed terms. The volume
sum anchors each component at its lowest-indexed vertex. A face term is withheld if a nonzero
factor is subnormal, if any nonzero displacement-normal product has a sum of factor exponents
below `-123`, or if the nonzero computed determinant has an exponent below `-123`. This
conservative screen keeps terms away from subnormal float32 after division by six. Any withheld
term clears volume validity. Wide components and opposing large terms can lose precision in float32.

Inward shells contribute negatively and separate components can cancel. Self-intersections,
duplicate sheets, non-manifold vertices, nesting and physical solid volume require separate
checks. A consistently inward shell may have a valid negative volume and still needs reorientation
for the outward-positive mesh signed-distance classifier. Mesh differential assembly accepts open
surfaces and either winding under its own contract.

The synthetic comparison fixtures use referenced bounds, indexed edge multiplicities and the
projected-flux volume integral used by trimesh's mass-properties convention. The expected
tetrahedron volumes are `+4` and `-4` for the two windings, including the outward case with padded
capacity. The open sheet has four boundary edges. Three faces sharing one edge have six boundary
edges and one non-manifold edge. Trimesh's `is_volume` requires positive volume. This contributor's
validity flag also accepts an interpretable negative volume and publishes NaN on open surfaces.

{/* lens:GPUMeshMeasures */}

### `GPUMeshSampling`

Add `new GPUMeshSampling({mesh, parameters, sampleCount, output})` to a
`GPUCommandGraph`. Pass the complete `GPUIndexedMeshPort` with packed `float32x3` vertices,
packed `uint32x3` triangles, the frame of the stored positions and the producer's live status
views. The stored XYZ axes must be Cartesian and use one linear scale. The contributor exposes
the captured mesh frame as `frame`. Construction fixes the frame, view identities and layouts,
and `sampleCount`. Pack the seed, scenario and starting sample ID into a caller-owned `uint32`
`GPUParameterBuffer`. Positions, triangles, live mesh status and the three parameter words can
change on replay.

The sampler measures the live triangles in stored 3D coordinates with a scaled cross-product
norm. Ambiguous projected determinants use the shared exact orientation arithmetic. Published
GPU reductions and a split-word scan build an inclusive fixed-point area CDF in original
triangle order. The counter stream uses the absolute sample ID as its cell, with step and draw
both zero. One word selects a face by area. The high 24 bits of each of the next two words
place a point in a unit square, which is folded into the unit triangle to produce barycentric
weights. Every draw is with replacement. On the same device,
keep the live mesh, its order, seed and scenario fixed to reproduce each sample across packed
output slices. Set `sampleIdOffset` to the first absolute ID of each slice. Use separate seeds or
scenarios for independent uses of the counter stream.

| Output | Format | Meaning |
| --- | --- | --- |
| `positions` | `float32x3` | Sample positions in the captured mesh frame. Edge-relative interpolation preserves constant axes. |
| `ids` | `uint32` | Absolute sample IDs. |
| `sourceTriangleRows` | `uint32` | Rows in the supplied triangle view. |
| `barycentricCoordinates` | `float32x3` | Three weights in source triangle index order. |
| `validity` | `uint32` | One in the live prefix and zero throughout spare capacity. |
| Each `status` field | `uint32` | One caller-owned row. |

Every sample column has the capacity of `output.ids`. After `status.count`, float lanes are
NaN and both ID columns contain `0xffffffff`. Use `positions` and `validity` as the positions
and mask of `GPUPointCloudRasterize` in a compatible frame. For `GPUPointCloudFeatures`,
build the neighborhood index and queries over the live position prefix.

| Status | Meaning |
| --- | --- |
| `requiredCount` | Requested draws when positive-weight support exists and the ID range is valid. Otherwise zero. |
| `count` | The required count clamped to output capacity. |
| `overflow` | One when output capacity drops requested rows. |
| `inputIncomplete` | Upstream loss, inconsistent live extents, a smoothing budget exit (`iterationLimitReached`) or a reserved sample-ID range. Surface nets with default disabled smoothing remain eligible for certification. |
| `invalidCount` | Live triangles rejected for indices outside the live vertex prefix or nonfinite or out-of-range coordinates. |
| `unresolvedCount` | Live triangles skipped because of subnormal coordinates or an ambiguous determinant outside the exact helper's normal float32 output range or 200-bit exponent span. |
| `complete` | One when the input is certified, no live faces are rejected or unresolved, the ID range is valid and capacity suffices. This includes a well-formed zero-area or empty mesh. |
| `approximation` | One when any sample was emitted. |

Finite collinear faces contribute zero weight. Positive area below the normal range can produce
an unresolved face. Relative area quantization and the finite 32-bit area draw can make
extremely small intervals unreachable. Usable faces can still yield samples after upstream
loss, provided the ID range is valid. A zero-vertex-capacity mesh is valid with zero live faces.

Vertex capacity, triangle capacity, output capacity and requested count each have a maximum of
8,388,608. Referenced coordinates must be finite with absolute value at most `2 ** 60`.
Seed and scenario are uint32 words. The largest sample ID is `0xfffffffe`. The packer refuses a
reserved first ID, and the GPU suppresses a request whose range would reach `0xffffffff`.
Views and CDF scratch must fit the device's storage limits. Output views may share a backing
buffer when their logical ranges are disjoint. Views written in the same pass also need separate
aligned bindings. Only used, nonempty mesh and output columns are bound. Execution does no
readback.

{/* lens:GPUMeshSampling */}

{/* parameters: GPUMeshSampling generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUMeshSampling` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUMeshSampling`.

- Packer: `getGPUMeshSamplingParameterValues(seed, scenario?, sampleIdOffset?)`, writes `GPU_MESH_SAMPLING_PARAMETER_LENGTH` (3) `uint32` values.
  - `seed` (`number`)
  - `scenario` (`unknown`)
  - `sampleIdOffset` (`unknown`)

{/* /parameters */}

### `GPUMeshSimplification`

For mesh field or containment queries, import the mesh views into the consumer
graph and use `getGPUIndexedMeshSignedDistanceInputs` or
`getGPUIndexedMeshWindingNumberInputs` with the simplifier's latest status.

Add `GPUMeshSimplification` to a command graph with `graph.add`. It takes an oriented
`GPUIndexedMeshPort` with packed `float32x3` positions, `uint32x3` triangle indices and six live
geometry status words. The three axes must use the same Cartesian linear scale. An explicit
`spatialContext` must resolve to the same frame. A producer such as `GPUVolumeIsosurface` can
supply the input via `getGPUVolumeIsosurfaceMesh`. Use `GPUMeshSimplificationOperation` in named
graphs and declare the frame, capacities and value names. The named form also accepts all three
smoothing status names together.

The mesh admits up to 131,072 position rows, 262,144 triangle rows and 32 incident faces per vertex.
Position components must be zero or normal float32 values within ±2²⁰. The device must fit the
packed views and scratch bindings and support eight storage buffers per shader stage.
Each output geometry capacity covers its corresponding input capacity within the same limits.
Supply one source row per output geometry slot and one remap row per input position slot. All
views belong to the command graph. Writable logical ranges must be distinct and their aligned
ranges must be disjoint within each dispatch. Borrowed inputs, including optional normals and
provenance, require backing buffers separate from all writable views.

The round sums incident face-plane quadrics in input face order. Each edge scores its rounded
midpoint and both endpoints. A mixed boundary/interior edge is pinned to its boundary endpoint,
and an interior chord between boundary vertices is refused. Candidates must satisfy the link
intersection check and preserve the orientation of surviving faces. The normalized normal dot
product must exceed 0.05. Input and moved faces require a scaled cross-product norm of at least
0.0001 and a largest absolute edge component of at least 2⁻³⁰. A winding-preserving cyclic order
starting at the lexicographically first position makes the conditioning rule independent of the
submitted starting corner.

An edge wins only if it ranks first across the union of both closed vertex stars. For an edge,
ties prefer lower displacement, then midpoint, first endpoint and second endpoint. Across edges,
the source face row and cyclic edge corner break equal scores. The selected stars are disjoint.
The survivor uses the lower original vertex row. Compaction preserves source order, and provenance
refers to the immediate input. Isolated vertices are kept. For nearly equal quadric costs,
float32 backend arithmetic can affect the rank.

The packed `maximumError` is a per-submission limit in stored units in [0, 2²⁴]. The packer rounds
downward. An edge's displacement bound is the larger endpoint movement, rounded conservatively
outward. The mapping of a triangle moves each point by a convex combination of the vertex
displacements. A removed face maps to an edge in a surviving triangle and each new triangle is
the image of a surviving input triangle. The reported maximum bounds both directed surface
deviations for this round. At ordinary scales the endpoint norm is inflated by 1.00001. A unit
midpoint movement is refused at a limit of 1 and admitted at 1.00002 when otherwise legal. The
limit applies even to zero quadric cost. Global self-intersection checks, attribute simplification
and multi-round scheduling are outside this operation's scope. Later rounds can encounter a
vertex that exceeds the input incidence cap.

| Output | Format | Rows or meaning |
| --- | --- | --- |
| `positions`, `triangles` | `float32x3`, `uint32x3` | Compact mesh prefixes at the published counts |
| `vertexSourceRows`, `triangleSourceRows` | `uint32` | Representative input vertex and surviving input triangle, respectively |
| `remap` | `uint32` | Old vertex to compact output vertex, with `0xffffffff` for inactive or withheld rows |
| `maximumDisplacement` | `float32` | One conservative bound in stored units, zero when unchanged and NaN when withheld |
| `status` | one `uint32` per field | Counts, completion and diagnostics below |

`vertexCount` and `count` give the live prefixes. `requiredVertexCount` and `requiredCount` match
them and `overflow` is zero because destinations cover the input capacities. `complete` certifies a
finished round with valid vertex links. A valid round can finish unchanged. `errorLimitReached`
reports that at least one edge had legal placements and the bound blocked all of them.
`collapseCount` counts applied edges and `approximation` is one if any edge collapsed.

An invalid vertex link clears `complete` and blocks affected candidate neighborhoods. Independent
legal collapses may still publish compact geometry, remap and displacement. `invalidCount`
counts positions, triangles or links in the first failing validation phase. A bad position or
triangle, invalid parameter, incidence overflow (`candidateOverflow`) or refused upstream
certificate, live counts or smoothing budget (`inputIncomplete`) withholds all rows, clears the
live counts, writes an all-missing remap and publishes NaN displacement. Geometry and provenance
tails remain untouched.

The contributor exposes `mesh` with the input axes and units and the compact geometry and source
views. Regenerate normals from the emitted topology when needed. For a static consumer, read a
coherent status snapshot for the same submission and pass it to `mesh.getLiveViews(graph, statusValues)`
to obtain exact-length views and the accompanying status. Check `complete` before handing the
prefixes to a consumer that requires a certified result. Parameter values can be rewritten
between submissions of the same compiled graph.

{/* lens:GPUMeshSimplification */}

{/* parameters: GPUMeshSimplification generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUMeshSimplification` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUMeshSimplification`.

- Packer: `getGPUMeshSimplificationParameterValues(maximumError)`, writes `GPU_MESH_SIMPLIFICATION_PARAMETER_LENGTH` (1) `float32` values.
  - `maximumError` (`number`)

{/* /parameters */}

### `GPULabelPoint`

featureCount is at most 67,108,863 and gridSize at most 65,535; the output and squared grid address
space must also fit the device.

Finds an interior label point for each polygon, its pole of inaccessibility, with the inscribed radius around it.

::lens{scenario=gpu-spatial-analysis.label-point rung=result caption="Grey: 51 parks · points: label points coloured by inscribed radius in metres"}

A label point inside each polygon, the pole of inaccessibility (turf `pointOnFeature`, Shapely
`representative_point`, polylabel). Props: the four-level polygon layout (`positions`, `featureOffsets`,
`polygonOffsets`, `ringOffsets`), `initialGridSize` (16), `refinementGridSize` (8), `refinementRounds` (6), `refinementCandidates` (4) and
`output: {points, publishedCenterClearance?, precisionLimited?, degenerate?}`. The rule is even-odd across rings. It starts from seeds
(scanline interval midpoints, guaranteed interior), then a coarse grid, then refines the best cells whose
bound can still win. If no part of an archipelago is hit by the three feature scanlines, they are repeated
through the bounds of the largest ring before the search falls back to the first vertex. The inside test
is an f32 even-odd crossing that only places candidates (it is not a topology claim; the exact rule is
`utils/exact-geometry-wgsl.ts`). `publishedCenterClearance` is the inscribed radius at the written point,
and `degenerate = 1` means the published point has no positive clearance (including empty or
unusable labels). It tests label usability, not polygon validity or the mathematical existence
of an interior point. It is planar and greedy: on long multi-lobed shapes it can miss the true pole (the worst ratio to
Shapely `polylabel` was above 0.97 in the random test), so raise `initialGridSize` or
`refinementCandidates`. Cost is sequential per feature, except that polygons with more than
`smallFeatureVertexLimit` vertices (default 32) use a workgroup path with bit-identical results.

Label bounds use the contiguous vertex interval from the feature's first ring offset to its final
ring offset. If the final offset is at or below the first, the feature publishes a NaN point and
clearance and sets `degenerate = 1`, even if an individual ring contains vertices.
`CPULabelPointOperation` defaults to the GPU's resident offset semantics and accepts
`storage: 'compact'` to check the full hierarchy. `computeLabelPointOnCPU` defaults to compact
validation and accepts
`storage: 'resident-capacity'` for resident snapshots.

Clearance is recomputed at the published float32 center after rounding the search candidate.
`publishedCenterClearance` has one `float32` row per feature, in planar
position units; optional `precisionLimited` is one `uint32` row per feature and is 1 when the
reported clearance is below the search clearance. Currently this includes clearance scalar rounding:
the diamond `(±3,0),(0,±3)` keeps center `(0,0)` but sets the flag when `3/sqrt(2)` rounds downward.
The flag alone does not prove the center moved. Both clearance spellings must use the same
destination if supplied together.
A square starting at
`(1048576,1048576)` with side 0.125 has true center `(1048576.0625,1048576.0625)` and radius
0.0625, but no float32 coordinate strictly between its edges. Its published point is a boundary
corner: the CPU twin now reports clearance 0, `degenerate = 1` and `precisionLimited = 1`, rather
than assigning the unrounded center's positive radius to that point. Subtract a common local origin before
float32 upload, perform the search and downstream predicates in that frame, and restore the
origin only for presentation. More search rounds cannot recover an unrepresentable coordinate.
Representability and the distinction between search error and roundoff are described for
[`GPUMaximumInscribedCircle`](../gpu-geometry-refinement.md#circle-outputs-and-coordinate-precision).

Planar only: a longitude/latitude `spatialContext` throws at construction; project first with
`createGPULocalFrame` and `GPULocalFrameProjection`. Declares `measure: 'distance'`: a Lambert
equal-area local frame throws; use an azimuthal-equidistant frame.

#### How it computes

{/* lens:GPULabelPoint */}

::lens{scenario=gpu-spatial-analysis.label-point rung=datum datum=0 caption="Winnemac Park: label point and inscribed radius"}

::lens{scenario=gpu-spatial-analysis.label-point rung=kernel caption="A thread or workgroup per park refines a grid search for the pole"}

::lens{scenario=gpu-spatial-analysis.label-point rung=graph caption="One label node: polygons in, points, radii and degenerate flags out"}

### `GPULabelConflictGraph`

Use `GPULabelConflictGraph` from `@luma-contributors/analysis/gpu-spatial-analysis` to
find overlaps between candidate label boxes before placement or displacement. Supply
packed `float32x4` boxes in `[minX, minY, maxX, maxY]` order and one packed
`uint32` owner in `featureIds` per candidate. Two candidates conflict when their
interiors overlap along both axes and their owners differ. Edge and corner contact is
allowed. Use screen pixels or projected planar units consistently across the boxes and
the grid. The optional `spatialContext` declares that frame.

Write `getGPULabelConflictGraphParameterValues({cellSize, gridOrigin})` to a three-word
`float32` `GPUParameterBuffer` and import its view as `parameters`. The origin defaults
to `[0, 0]`, each origin axis may have magnitude up to 2⁶⁰, and the cell side must be in
[2⁻⁶⁰, 2⁶⁰]. Choose a cell size that keeps typical boxes within four cells per axis.
The spatial hash uses conservative cell ranges within [−16,384, 16,383] and pads range
endpoints for WGSL rounding. Valid boxes outside safe hash coverage use exact GPU
comparisons. Dense cells and fallback comparisons can require quadratic work.

Add the contributor with `graph.add(contributor)`. Give it distinct caller-owned
packed `uint32` output buffers that are disjoint from the inputs.

| Output view | Length | Contents |
| --- | --- | --- |
| `leftRows`, `rightRows` | `maximumPairs` each | Retained pairs of input row indices, with the smaller row first and pairs in lexicographic order. |
| `degrees` | Candidate count | Retained neighbor count per candidate. |
| `offsets` | Candidate count + 1 | Start of each row's neighbor list, with a final sentinel of `2 * count`. |
| `neighbors` | `2 * maximumPairs` | Both directions of every retained pair, sorted by neighbor row within each list. |

Each status view has one `uint32` row.

| Status view | Meaning |
| --- | --- |
| `count` | Number of retained pairs. |
| `requiredCount` | Exact number of conflicts among eligible rows before truncation. |
| `overflow` | One when `requiredCount` exceeds `maximumPairs`. |
| `invalidCount` | Rows excluded for an owner ID of `0xffffffff`, nonfinite endpoints, or nonpositive area. Invalid grid parameters exclude every row. |
| `complete` | One when the parameters and every row are usable and all conflicts were retained. |

Read the pair columns through `count` and the adjacency column through `2 * count`.
Overflow keeps the lexicographically first pairs and builds the adjacency from that
same subset. Zero capacity still computes `requiredCount`. Invalid grid parameters
clear `complete` even on empty input. Endpoint comparisons preserve float32 subnormals
and treat signed zeros as the same endpoint.

The operator accepts at most 16,384 candidates and 1,048,576 retained pairs, subject to
device limits. Box, owner and parameter contents can change between submissions. Rebuild
when view identities, lengths or `maximumPairs` change.

{/* lens:GPULabelConflictGraph */}

{/* parameters: GPULabelConflictGraph generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPULabelConflictGraph` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPULabelConflictGraph`.

- Packer: `getGPULabelConflictGraphParameterValues({
  cellSize,
  gridOrigin = [0, 0]
})`, writes `GPU_LABEL_CONFLICT_GRAPH_PARAMETER_LENGTH` (3) `float32` values.

Parameter-buffer settings packed by `getGPULabelConflictGraphParameterValues({
  cellSize,
  gridOrigin = [0, 0]
})`:

| Field | Type | Description |
|---|---|---|
| `cellSize` | `number` | - |
| `gridOrigin` (optional) | `readonly [number, number]` | - |

{/* /parameters */}

### `GPUPointLabelPlacement`

Place axis-aligned label boxes around points in descending priority order. Supply packed
`float32x2` `anchors` and `labelSizes` (width, height) and one `float32` priority per row.
Equal priorities, including signed zeros, are ordered by ascending input row. An optional
`uint32` `mask` keeps nonzero rows, and optional `float32x4` `obstacleBoxes` reserve
`[minX, minY, maxX, maxY]` rectangles. Measure each label before calling the contributor.
Use `coordinateUnits: 'screen'` for x-right, y-down pixels or `'map'` for x-right, y-up
planar map coordinates. An optional planar `spatialContext` describes the map frame. Anchors,
sizes, obstacles and parameters use the same coordinates and units.

Add the contributor with `graph.add(new GPUPointLabelPlacement(props))`. Supply caller-owned
`output.chosenPositions` (`uint32`) and `output.boxes` (`float32x4`) with one row per input.
Each output has a separate buffer disjoint from the inputs. The default candidate order is
upper-right, lower-right, upper-left, lower-left, right, left, above, below. The
`candidatePositions` prop accepts an ordered subset of one to eight unique positions. The
output indices always refer to `GPU_POINT_LABEL_POSITIONS`. An unplaced row receives
`GPU_POINT_LABEL_NOT_PLACED` and four NaNs. Boxes may touch at their edges.

Write `getGPUPointLabelPlacementParameterValues({gridOrigin, cellSize, gap, refinementStep})`
to the `float32` parameter view of a `GPUParameterBuffer` before encoding. Input contents and
these parameters may change on replay. The gap applies on each axis where the box lies to one
side of its anchor. The square grid defaults to 64 cells per side and origin `[0, 0]`.
Each box's exact width and height must fit within one cell. Box minima outside the grid are indexed
in the closest edge cell. Coordinates and origins have magnitude at most 2^60, cell size is
in [2^-60, 2^60], and the gap is in [0, cellSize].

The contributor accepts up to 131,072 labels, 131,072 obstacles, 256 cells per side,
256 indexed boxes per cell, and 256 priority rounds, subject to device storage limits.
`maximumCellOccupancy` defaults to 128 and counts all indexed positions and obstacles before
conflict retirement. Exceeding the occupancy limit suppresses placement. Malformed unmasked
labels and labels with no eligible positions contribute to `invalidCount`. Invalid obstacle
geometry suppresses placement.

Each round considers each label's first available position. It commits that position if no
higher-priority candidate conflicts, then retires the label's alternatives and the conflicting
lower-priority candidates. Obstacles retire their conflicts before the first round. The round
budget (`maximumIterations`) defaults to 32 and accepts zero. At exhaustion, committed boxes stay
published and labels with remaining candidates are counted as unresolved. Exact completion certifies the
sequential greedy result. Every eligible position of an unplaced label intersects an
obstacle or a higher-priority placement.

Candidate edges round outwards when necessary, so collision checks use a box enclosing
the requested footprint. A candidate is omitted if its enclosing box exceeds the accepted
range or its arithmetic cannot be certified. Subnormal obstacle coordinates are unsupported.
Positive `refinementStep` values up to 0.25 add one force-directed adjustment after discrete
convergence. A spring toward the anchor and repulsion from nearby boxes propose a translation
bounded by a quarter cell per axis. The translation must be exact on both edges, preserve
clearance and retain the higher-priority conflicts that justified rejecting eligible positions.
An accepted translation keeps the box on the chosen compass side and preserves the full encoded
anchor gap along each specified axis.

Each status field uses a separate one-row `uint32` view.

| Status field | Meaning |
| --- | --- |
| `count` | Placed rows. |
| `unplacedCount` | All input rows without a box, including masked, invalid and pending rows. |
| `unresolvedCount` | Eligible labels still pending, or all unmasked rows when packed parameters are invalid. |
| `invalidCount` | Invalid unmasked labels and invalid obstacles, evaluated with usable parameters. |
| `validity` | Encoded parameters and all obstacle boxes are usable. |
| `candidateOverflow` | The grid exceeded its cell occupancy limit. |
| `iterationCount` | Priority rounds executed. |
| `converged` | Controls and capacity were usable, and all eligible labels were resolved. |
| `iterationLimitReached` | Controls and capacity were usable, but eligible labels remain pending. |
| `approximation` (optional) | A candidate needed outward rounding or could not be encoded safely. |
| `complete` | Discrete convergence with no invalid rows, capacity loss or candidate precision loss. |

{/* lens:GPUPointLabelPlacement */}

{/* parameters: GPUPointLabelPlacement generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUPointLabelPlacement` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUPointLabelPlacement`.

- Packer: `getGPUPointLabelPlacementParameterValues({
  gridOrigin = [0, 0],
  cellSize,
  gap = 0,
  refinementStep = 0
})`, writes `GPU_POINT_LABEL_PLACEMENT_PARAMETER_LENGTH` (5) `float32` values.

Parameter-buffer settings packed by `getGPUPointLabelPlacementParameterValues({
  gridOrigin = [0, 0],
  cellSize,
  gap = 0,
  refinementStep = 0
})`:

| Field | Type | Description |
|---|---|---|
| `gridOrigin` (optional) | `readonly [number, number]` | Minimum corner of the grid. Rows outside the grid are indexed in its nearest edge cell. |
| `cellSize` | `number` | Positive cell side, at least as large as both dimensions of every label and obstacle box. |
| `gap` (optional) | `number` | Separation from the anchor on each non-centered axis. Defaults to zero. |
| `refinementStep` (optional) | `number` | One optional force-directed displacement, in fractions of a cell side per axis. Defaults to zero. The largest step is one quarter of a cell side. |

{/* /parameters */}

### `GPUTemporalLabelPlacement`

Use `GPUTemporalLabelPlacement` from `@luma-contributors/analysis/gpu-spatial-analysis`
for a sequence of screen-space label layouts. Supply one packed `float32x2` anchor and
measured size per feature, and one `uint32` priority tier from 0 to 255. Use native,
unframed screen pixels with x to the right and y down. Update the projected anchors
and optional obstacle boxes as the camera moves. Optional `mask` and `visibilityFractions`
views use the same row order as the anchors. Visibility fractions in [0, 1] can come
from the caller's depth stage.

Add the contributor with `graph.add(new GPUTemporalLabelPlacement(props))`. Import the
same caller-owned `uint32x4` state across ordered frame submissions and keep the same
feature in each row. Zero all four words before the row's first use or when reassigning
its slot. The words store compass index plus one (zero means missing), admission,
opacity in units of 2⁻²⁴, and the visibility latch. Use distinct writable buffers for
state and each output view, including each one-row `uint32` status view.

Write `getGPUTemporalLabelPlacementParameterValues` to a float32 `GPUParameterBuffer`
with `GPU_TEMPORAL_LABEL_PLACEMENT_PARAMETER_LENGTH` words. Bind its view as
`parameters`. The first five words hold grid origin x and y, cell side, gap and a zero
refinement setting. The remaining words hold opacity increase, opacity decrease, show
threshold, hide threshold, maximum appearances and maximum disappearances. Opacity
steps round down to multiples of 2⁻²⁴. A hidden row becomes eligible at or above
`showThreshold`, and an eligible row stays eligible through `hideThreshold`. A zero
mask or malformed visibility fraction excludes the row and clears its latch on a
usable frame. Malformed tiers and malformed geometry on eligible rows contribute to
`invalidCount`.

`GPUPointLabelPlacement` proposes a fresh layout with incumbency included in the
rank. The temporal pass first tries an incumbent's previous compass position at its
current anchor, then a position from the converged fresh layout, then the remaining
legal positions. If the fresh pass is unfinished, the temporal pass tries the full
configured candidate order after the historical preference. Higher tiers lead
proposals. Within a tier, incumbents lead newcomers and lower stable slot indices
break ties.

Both budgets count changes to the admission bit. Admissions favor higher tiers and
departures favor lower tiers, with ascending slot order for ties. The operator limits
the newcomer shortlist before checking the departure budget. When the shortlist
would exceed that budget or a replacement remains unsettled, a protected layout
places eligible incumbents ahead of newcomers. This can defer competing replacements
even when a subset fits the budgets. Independent newcomers can still use free
positions. A row with no legal placement before label competition can depart while
other choices remain pending.

Opacity steps toward one for admitted rows and zero for other rows. Fading or
displaced rows can draw their historical footprint if it clears obstacles and drawable
primary placements. Remaining fade overlaps resolve in ascending stable slot order.
Geometry, mask and visibility can suppress drawing while admission is retained.
Draw `output.boxes` with `output.opacity` only where `output.validity` is one.
Suppressed rows have `GPU_POINT_LABEL_NOT_PLACED` and four NaN box coordinates.
Drawable `output.chosenPositions` index `GPU_POINT_LABEL_POSITIONS`.

| Status field | Meaning |
| --- | --- |
| `count` | Drawable rows. |
| `appearanceCount`, `disappearanceCount` | Admissions and departures in this frame. |
| `validity`, `invalidCount` | Whether frame controls and obstacles are usable, and the count of invalid inputs. |
| `candidateOverflow` | The placement grid exceeded its cell occupancy limit. |
| `unresolvedCount` | Rows with an unsettled temporal choice, deferred transition or pending fading footprint, counted once each. |
| `iterationCount`, `converged`, `iterationLimitReached` | Total executed rounds across the passes, whether placement converged and whether a pass hit the round limit with work pending. |
| `approximation`, `complete` | Precision loss and whether the frame's placement and admission decisions are certified. Opacity may still be changing in a complete frame. |

Unusable parameters or obstacles, or cell overflow, freeze history and emit no
drawable boxes. At a round limit, known placements remain usable and the unresolved
work is reported. Supply up to 16,384 labels and 16,384 obstacles subject to device
binding limits. Candidate positions are a unique ordered subset of one to eight compass
positions. Label and obstacle extents must fit one grid cell. `gridSize` and
`maximumCellOccupancy` each accept 1–256. `maximumIterations` accepts 0–64 per pass
and defaults to 32. Up to five passes may execute per frame.

{/* lens:GPUTemporalLabelPlacement */}

{/* parameters: GPUTemporalLabelPlacement generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUTemporalLabelPlacement` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUTemporalLabelPlacement`.

- Packer: `getGPUTemporalLabelPlacementParameterValues({
  gridOrigin = [0, 0],
  cellSize,
  gap = 0,
  opacityIncrease = 0.25,
  opacityDecrease = 0.25,
  showThreshold = 0.6,
  hideThreshold = 0.4,
  maximumAppearances = GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_LABEL_COUNT,
  maximumDisappearances = GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_LABEL_COUNT
})`, writes `GPU_TEMPORAL_LABEL_PLACEMENT_PARAMETER_LENGTH` `float32` values.

Parameter-buffer settings packed by `getGPUTemporalLabelPlacementParameterValues({
  gridOrigin = [0, 0],
  cellSize,
  gap = 0,
  opacityIncrease = 0.25,
  opacityDecrease = 0.25,
  showThreshold = 0.6,
  hideThreshold = 0.4,
  maximumAppearances = GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_LABEL_COUNT,
  maximumDisappearances = GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_LABEL_COUNT
})`:

| Field | Type | Description |
|---|---|---|
| `gridOrigin` (optional) | `readonly [number, number]` | Minimum corner of the grid. Rows outside the grid are indexed in its nearest edge cell. |
| `cellSize` | `number` | Positive cell side, at least as large as both dimensions of every label and obstacle box. |
| `gap` (optional) | `number` | Separation from the anchor on each non-centered axis. Defaults to zero. |
| `opacityIncrease` (optional) | `number` | Maximum opacity increase per frame, in [0, 1]. Defaults to 0.25. |
| `opacityDecrease` (optional) | `number` | Maximum opacity decrease per frame, in [0, 1]. Defaults to 0.25. |
| `showThreshold` (optional) | `number` | A hidden row becomes eligible at or above this fraction. Defaults to 0.6. |
| `hideThreshold` (optional) | `number` | An eligible row becomes hidden below this fraction. Defaults to 0.4. |
| `maximumAppearances` (optional) | `number` | Maximum admissions in one frame. Defaults to the label count cap. |
| `maximumDisappearances` (optional) | `number` | Maximum departures in one frame. Defaults to the label count cap. |

{/* /parameters */}

### `GPUFeatureDisplacement`

Separate conflicting point symbols in a native planar frame with `GPUFeatureDisplacement`
from `@luma-contributors/analysis/gpu-spatial-analysis`. Pass packed `float32x2` point
centers and optionally declare their planar `spatialContext`. Supply caller-owned
`output.positions` (`float32x2`), `output.displacementMagnitude` (`float32`) and
`output.validity` (`uint32`), with exactly one row per input, in input order. Each
`output.status` view holds one `uint32` row. Use separate buffers for inputs and writable
destinations. Bound views require storage usage and must fit the device's aligned binding limit.

Write the five words from `getGPUFeatureDisplacementParameterValues` to a caller-owned
`GPUParameterBuffer` and import it into the graph as `parameters`. The word order is
`minimumSeparation`, `maximumDisplacement`, `anchorWeight`, `movementTolerance` and
`separationPaddingRatio`. The first two settings are required. Positive distances and
movement tolerance lie in [2^-20, 2^30] in position units. A zero displacement cap holds the
original positions and dispatches no Jacobi rounds. Dimensionless `anchorWeight` lies in
[2^-10, 2^10] and defaults to 1/16. `movementTolerance` defaults to 2^-16. The padding ratio
lies in [0, 1] and defaults to 1/16.

The grid bucket width is `2 * (minimumSeparation + 2 * maximumDisplacement)`. Eligible
coordinates are finite and lie at most 2^18 bucket widths from the origin on each axis.
Shift positions to a nearer planar origin if needed. Buckets wrap modulo `gridSide`, so
distant rows can share buckets and consume candidate capacity. The contributor accepts at most
1,048,576 input rows. `gridSide` accepts 3 to 512 and defaults to 64. `candidateCapacity`
accepts 1 to 256 other rows per nine-bucket neighborhood and defaults to 64. Its scratch
requires `4 * positions.length * (candidateCapacity + 1)` bytes in one storage binding.
`maximumIterations` accepts 0 to 256 and defaults to 64.

A pair initially conflicts when its distance is strictly below `minimumSeparation`. Each such
pair supplies a least-squares row along its original direction and targets
`minimumSeparation * (1 + separationPaddingRatio)`. Coincident centers use opposing x
directions in input-row order. The anchor weight penalizes movement. Damped Jacobi iterations
project each row's displacement onto its own cap disk. Distance comparisons near float32
rounding ties use exact integer arithmetic on the represented coordinates to check separation
and the cap. Rounding a proposal to fit the cap adjusts only components that moved. Movement
can shrink or vanish when the cap is finer than the position precision.

The final pass checks the published float32 coordinates. If any eligible pair would create a
new conflict or increase an existing shortfall, the contributor publishes the original layout
for every row. Linearization, regularization, caps and the fallback can leave conflicts
unresolved. The result is deterministic for a fixed GPU and inputs.

| Status field | Meaning |
| --- | --- |
| `candidateOverflow` | One when a coarse neighborhood exceeds capacity. The solver stays idle and publishes the original layout. |
| `unresolvedCount` | Distinct eligible pairs still strictly below `minimumSeparation`. A lower bound on overflow. |
| `invalidCount` | Excluded input rows, which retain their input positions with NaN displacement magnitude and `output.validity = 0`. Invalid parameter contents exclude every row. |
| `iterationCount` | Jacobi rounds executed. Zero for conflict-free eligible inputs, a zero cap and disabled solves. The GPU stops launching row sweeps after a sweep reproduces every displacement. |
| `converged` | One for eligible inputs with no conflicts or a zero cap, or when the accepted solve's last step moved every feature by at most `movementTolerance`. Unresolved conflicts can remain. |
| `iterationLimitReached` | One when a solve exhausts its budget without numerical convergence, including a zero-budget solve with conflicts. Overflow and invalid settings clear this flag. A rejected proposal at an early fixed point clears both stopping flags. |
| `approximation` | One for the linearized method. |

Add the contributor with `graph.add(contributor)`. Rewrite the position or parameter
buffer between submissions of the compiled graph. Rebuild to change the shape, views,
spatial context, grid side, candidate capacity or iteration budget.

{/* lens:GPUFeatureDisplacement */}

{/* parameters: GPUFeatureDisplacement generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUFeatureDisplacement` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUFeatureDisplacement`.

- Packer: `getGPUFeatureDisplacementParameterValues(parameters)`, writes `GPU_FEATURE_DISPLACEMENT_PARAMETER_LENGTH` (5) `float32` values.

Parameter-buffer settings packed by `getGPUFeatureDisplacementParameterValues`:

| Field | Type | Description |
|---|---|---|
| `minimumSeparation` | `number` | Strict Euclidean conflict threshold, in position units. |
| `maximumDisplacement` | `number` | Maximum Euclidean movement from each original position, in position units. |
| `anchorWeight` (optional) | `number` | Relative penalty for original-position movement. Default 1/16. |
| `movementTolerance` (optional) | `number` | Maximum last-iteration movement used to report numerical convergence. Default 2^-16. |
| `separationPaddingRatio` (optional) | `number` | Extra separation targeted for initially conflicting pairs, as a fraction of minimumSeparation. Default 1/16. |

{/* /parameters */}

### `GPUPredictionReconciliation`

Compares predicted and reference polygon footprints using mutual-best correspondence and publishes
feature, global and zonal reconciliation scores. Use the class and both parameter packers from
`@luma-contributors/analysis/gpu-spatial-analysis`.

Pack both Polygon or MultiPolygon inputs in one native planar frame. Each offset view needs its
terminal entry, and the rings must be simple, with holes inside their shells and disjoint
multipolygon interiors within each feature. Upload both geometries and allocate the output views
on the command graph. Use `getGPUPredictionReconciliationParameterValues` to fill the caller-owned
float32 parameter buffer and add the contributor with `graph.add(new GPUPredictionReconciliation(props))`.
Replay can change the contents of the views. Rebuild when a view shape, capacity, zone mode or
raster dimension or pixel convention changes.

For a fixed polygon count, declare the `GPURasterMaskPolygons` producer first and pass a numeric
count to `addGPUPredictionReconciliationPolygonInput`. The adapter creates identity feature
offsets, trims the polygon offsets to the live prefix and returns `predictionCount: undefined`
when spread into reused props. Both adapter forms preserve positions and ring offsets, including
holes, and forward producer status.

For a variable count on the same graph, pass the producer’s `status.count` view. Import
`GPURasterMaskPolygons` from `@luma-contributors/analysis/raster-analysis` and the adapter from
`@luma-contributors/analysis/gpu-spatial-analysis`.

```ts
import {
  GPURasterMaskPolygons,
  type GPURasterMaskPolygonsProps
} from '@luma-contributors/analysis/raster-analysis';
import {
  GPUPredictionReconciliation,
  addGPUPredictionReconciliationPolygonInput,
  type GPUPredictionReconciliationProps
} from '@luma-contributors/analysis/gpu-spatial-analysis';

declare const polygonizerProps: GPURasterMaskPolygonsProps;
declare const reconciliationProps: Omit<
  GPUPredictionReconciliationProps, 'prediction' | 'predictionCount' | 'predictionStatus'
>;

graph.add(new GPURasterMaskPolygons(polygonizerProps));
const polygons = polygonizerProps.output;
const predictionInput = addGPUPredictionReconciliationPolygonInput(
  graph,
  'prediction-polygons',
  polygons.status.count,
  polygons
);
graph.add(new GPUPredictionReconciliation({...reconciliationProps, ...predictionInput}));
```

Size each `output.prediction` view to `polygons.polygonOffsets.length - 1` in this form.
For another packed prediction producer, supply `predictionCount` as a single packed `uint32`
row on the graph and set `prediction.featureOffsets.length` to one more than the prediction
capacity. Every submission reads the count and the live terminal feature offset on the GPU.
The inactive suffix contributes no correspondence or zone events. Its output rows have validity
zero, `0xffffffff` for match, change and zone words, and quiet NaN (`0x7fc00000`) for metrics and
distances. A count above capacity sets `status.inputIncomplete` and withholds feature and summary
results. A valid zero count allows eligible reference omissions, skips overlap component rounds
and publishes an `iterationCount` of zero. With competing overlap edges and a finite round
budget, scheduling can affect component iteration and stopping diagnostics. Mutual-best
correspondence and reconciliation scores are computed independently of those diagnostics.

Dispatch and scratch sizes follow the declared capacities. The live path adds a masked feature
offset view of `predictionCapacity + 1` words and one control word.

The conflation settings control candidate search and match acceptance. The highest mutual
scores match, with ties preferring the lower opposite row. Unmatched reference rows are missing
and unmatched prediction rows are extra, including unmatched fragments and duplicates. Matched
rows are flagged when centroid displacement or centroid-aligned discrete boundary Hausdorff
distance strictly exceeds its respective threshold. Both flags can apply to one match.

| Output | Row layout |
| --- | --- |
| Feature `matchRows`, `changeFlags`, `zoneRows`, `validity` | Four separate `uint32` views. Flags are missing (1), extra (2), shifted (4) and reshaped (8). The key `0xffffffff` marks absent rows and withheld flags. |
| Feature `metrics` | `float32x3` with completeness, correctness and quality. |
| Feature `distances` | `float32x2` with centroid displacement and aligned boundary distance in the input distance unit. |
| Summary `counts`, `changeCounts` | `uint32x3` with matched, missing and extra, and `uint32x2` with shifted and reshaped. |
| Summary `metrics`, `validity` | `float32x3` with completeness, correctness and quality, and a separate `uint32` flag. |
| Each named status | One `uint32` row in its own view. |

Feature completeness divides intersection area by reference area. Correctness divides it by
predicted area, and quality divides it by union area. An unmatched feature has zero quality
and zero coverage on the present side, with NaN for the absent-side coverage and both distances.
If the smaller-to-larger area ratio is below the normal float32 range, smaller-footprint coverage
is NaN. This increments `status.unresolvedCount` once per affected match and clears
`status.complete`. Per-feature validity and object counts remain available in that case.

Summary metrics use object counts. With TP matches, FN omissions and FP commissions, completeness
is TP/(TP+FN), correctness is TP/(TP+FP), and quality is TP/(TP+FN+FP). Empty denominators give NaN.
A shifted or reshaped match still contributes one TP. The global summary includes unassigned rows.
The footprint and object-count ratios adapt the corresponding road extraction measures.
[Heipke, Mayer, Wiedemann and Jamet (1997)](https://www.unibw.de/visual-computing/publikationen-vortraege/publikationen-1/pdf-dateien-publikationen/isprs-1997-xxxii-part3-4w2.pdf)

With polygon zones, supply live-sized, packed planar polygons and a zone candidate capacity.
Every offset level starts at zero and ends at the live length of the next level. The lowest
containing row wins and closed boundaries count as contained. Containment translates the zone
vertices and both centroid words relative to the first zone vertex. If the local float32
operands cannot represent this translation exactly, or the local coordinates exceed the supported
range, zoning is withheld. Spatially local zone tiles can preserve the required precision.

With raster zones, supply a single packed, uncalibrated `uint32` buffer band with dense labels.
Set `zones.grid` to the dimensions and pixel interpretation and pack its authoritative forward
affine with `getGPUPredictionReconciliationRasterParameterValues` into the separate 18-word buffer.
Area pixels use containing cells. Point pixels use nearest centers. Exact edge or midpoint ties
go to the increasing-index cell. Sheared and southward rasters follow the affine. If the arithmetic
bounds straddle an edge or cannot certify the determinant sign, zoning is withheld. Outside-grid
centroids, invalid cells, no-data labels and labels outside `zoneCount` go unassigned. A match
uses its reference centroid for both rows. Unmatched features use their own centroids. Empty
zones produce zero counts, NaN ratios and validity one.

Each upstream status view is optional. Supplied `complete` and `converged` must be one, and
supplied `overflow`, `candidateOverflow`, `invalidCount`, `unresolvedCount` and
`iterationLimitReached` must be zero. Upstream loss, candidate loss, invalid inputs or
parameters, and unresolved pair scores withhold the correspondence and summaries as applicable.
Zoning-only failure withholds the zone table and preserves the global summary. Withheld
summaries have zero counts, NaN ratios and validity zero. The component labelling iteration
budget can be exhausted after the mutual-best pairs have been determined. Its iteration
diagnostics describe that separate work. Deliberate approximation in correspondence sets
`status.approximation`.

The caps are 16,384 features per input, 3 to 64 stored vertices per feature, 1 to 262,144
correspondence candidates and 0 to 256 overlap labelling rounds. Zoning supports up to 16,384
zones, with up to 16,777,216 raster cells or 1 to 262,144 polygon candidate slots. The
device's storage, workgroup and dispatch limits can further constrain these sizes.

{/* lens:GPUPredictionReconciliation */}

{/* parameters: GPUPredictionReconciliation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUPredictionReconciliation` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUPredictionReconciliation`.

- Packer: `getGPUPredictionReconciliationParameterValues(parameters?)`, writes `GPU_PREDICTION_RECONCILIATION_PARAMETER_LENGTH` `float32` values.
- Packer: `getGPUPredictionReconciliationRasterParameterValues(grid)`, writes `GPU_PREDICTION_RECONCILIATION_RASTER_PARAMETER_LENGTH` (18) `float32` values.

Parameter-buffer settings packed by `getGPUPredictionReconciliationParameterValues`:

| Field | Type | Description |
|---|---|---|
| `conflation` (optional) | `GPUFeatureConflationParameters` | - |
| `maximumUnshiftedDistance` (optional) | `number` | Exclusive centroid displacement threshold, in native units. Default 0.05. |
| `maximumUnreshapedDistance` (optional) | `number` | Exclusive aligned boundary deviation threshold, in native units. Default 0.1. |

Parameter-buffer settings packed by `getGPUPredictionReconciliationRasterParameterValues`:

| Field | Type | Description |
|---|---|---|
| `affine` | `readonly [number, number, number, number, number, number]` | Pixel-to-world matrix: x = a * column + b * row + c, y = d * column + e * row + f. |

{/* /parameters */}


### `GPUObjectAgreement`

Use `GPUObjectAgreement` from `@luma-contributors/analysis/gpu-spatial-analysis` to score
one class from certified one-to-one matches. Add `GPUPredictionReconciliation` and the scorer
to the same graph. Pass the producer's `output` as `reconciliation`. The scorer borrows
`prediction.matchRows`, `prediction.metrics`, `prediction.validity`, `summary.counts` and
`status.complete`. It scores the live prediction rows using their validity words and reads
IoU from the third word of each prediction metric row. The global summary holds the counts
of matched, missing and extra objects before scoring.

Upload `getGPUObjectAgreementParameterValues({intersectionOverUnionThreshold})` to
`parameters`, a packed one-row float32 view. A pair qualifies when its stored IoU is strictly
greater than the threshold in [0, 1]. Use 0.5 for the standard strictly-greater-than-half
criterion. Standard panoptic quality requires the supplied same-class matches to retain
all eligible pairs. Reconciliation uses its own mutual-best score and candidate settings.
Each supplied pair rejected at the scoring threshold adds one false positive and one false
negative. PQ divides the sum of accepted IoUs by `TP + (FP + FN) / 2`.

| Output view | Packed layout |
| --- | --- |
| `counts` | One uint32x3 row in (TP, FP, FN) order |
| `metrics` | One float32x2 row in (summed accepted IoU, PQ) order |
| `status.complete` | One uint32 row, with 1 for a certified score and 0 for withheld results |

The scorer allows up to 16,384 objects per side, emits up to eleven command nodes and
uses float32 for the IoU reduction. Capacity and packed view layouts are fixed at
construction. The contents of the views, including the threshold, can change on replay.
At zero prediction capacity, the empty prediction views must belong to the graph and
can start at the end of their buffers. The publisher reads the summary and threshold
without binding the empty views. Supply caller-owned output buffers separate from the inputs
and keep the aligned output binding ranges disjoint.

A certified empty class has zero counts, zero summed IoU and NaN PQ. When either side
contains objects and no pair qualifies, PQ is zero. An upstream certificate other than
1, an invalid threshold, out-of-range summary counts or a mismatch between the summary's
match count and the number of readable matches with finite IoU in [0, 1] clears
`complete`, zeroes the counts and writes NaN to both metric words.

{/* lens:GPUObjectAgreement */}

{/* parameters: GPUObjectAgreement generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUObjectAgreement` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUObjectAgreement`.

- Packer: `getGPUObjectAgreementParameterValues({
  intersectionOverUnionThreshold
})`, writes `GPU_OBJECT_AGREEMENT_PARAMETER_LENGTH` (1) `float32` values.

Parameter-buffer settings packed by `getGPUObjectAgreementParameterValues({
  intersectionOverUnionThreshold
})`:

| Field | Type | Description |
|---|---|---|
| `intersectionOverUnionThreshold` | `number` | A supplied match qualifies when its stored IoU is strictly greater than this threshold. |

{/* /parameters */}

### `GPUBinaryExtentAgreement`

Use `GPUBinaryExtentAgreement` from `@luma-contributors/analysis/gpu-spatial-analysis`
to compute critical success index (CSI) and frequency bias for one event class.
Pass `GPUClassificationAgreement`'s two-class output as `agreement`. The scorer reads a
packed `confusionMatrix` of four float32 cells and the one-row uint32 `status.complete`.
Use `getGPUBinaryExtentAgreementParameterValues({positiveClassIndex})` to write the
event class's zero-based index in the producer's `classOrder` to `uint32Parameters`, one
packed uint32 row. Update the word to switch the event class on replay.

The matrix has reference rows and prediction columns. The event diagonal is a hit,
the off-diagonal in its row is a miss, and the off-diagonal in its column is a false
alarm. CSI is `hits / (hits + misses + false alarms)`. Frequency bias is
`(hits + false alarms) / (hits + misses)`.

Supply a caller-owned float32x2 `output.metrics` row in (CSI, frequency bias) order and
a uint32 `output.status.complete` row. All four cells must be finite and in
[0, 2⁵⁶], including both endpoints. This covers the classification producer's supported
weighted sample mass and keeps the float32 sums finite. A certified table with zero
union has NaN CSI. Zero observed event mass or a bias outside the float32 range yields
NaN bias. An upstream certificate other than 1, an index above 1 or an invalid cell
clears the output certificate and writes two NaNs.

Layouts are fixed at construction. The class index, cells and upstream certificate
are per-frame views. The scorer uses one work item and no scratch. Supply output
buffers separate from the inputs and keep the aligned output binding ranges disjoint.

{/* lens:GPUBinaryExtentAgreement */}

{/* parameters: GPUBinaryExtentAgreement generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUBinaryExtentAgreement` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUBinaryExtentAgreement`.

- Packer: `getGPUBinaryExtentAgreementParameterValues({
  positiveClassIndex
})`, writes `GPU_BINARY_EXTENT_AGREEMENT_PARAMETER_LENGTH` (1) `uint32` values.

Parameter-buffer settings packed by `getGPUBinaryExtentAgreementParameterValues({
  positiveClassIndex
})`:

| Field | Type | Description |
|---|---|---|
| `positiveClassIndex` | `number` | The index (0 or 1) of the event class in agreement's classOrder. |

{/* /parameters */}

### `GPUMapGeneralization`

Generalize small groups of planar building footprints at a target map scale with
`GPUMapGeneralization` from `@luma-contributors/analysis/gpu-spatial-analysis`. Add it with
`graph.add(new GPUMapGeneralization(props))`. Supply packed `float32x2` `positions` and
`uint32` `ringOffsets` with a contiguous run per feature. Offsets start at zero and end at
`positions.length`. The input has 1–32 strictly convex single rings with 3–16 distinct
vertices per ring and optional duplicate closure. Use a native planar Euclidean metric. For
collapse the frame must use linear units, and local Lambert azimuthal equal-area and azimuthal
equidistant frames are both supported. Absolute coordinates are bounded by 2^24, input area
must be at least 2^-81 squared native units, and nonzero measured determinants must be normal
float32 values.

- **Typification** selects original footprints in a square grid sized from the requested count.
  It orders footprints within each cell by centroid distance to the cell center and interleaves
  the cells. A greedy clearance test can leave places unfilled even when a different selection
  would meet the requested count. The requested count is clamped to the input count.
- **Aggregation** links occupied footprints within `aggregationDistance`, including contact,
  overlap and containment. Each connected group proposes one convex hull, represented by its
  lowest source row. The emitted hull must enclose its members in the original float32
  coordinates. A proposed hull that contacts or comes within `minimumSeparation` of an outside
  original or another proposal is vetoed. A vetoed group retains its original polygons.
- **Collapse** proposes an area centroid below `minimumArea`. For the remaining polygons it
  proposes a straight-skeleton segment when the minimum width between parallel supports is
  below `minimumWidth`. It prefers the terminal ridge, then the longest individual arc. Ties
  use the canonical endpoints in lexicographic order. Replacements must stay inside the source
  and clear every outside original. Existing source contacts and overlaps are protected.
  A veto or an unusable skeleton retains the source polygon.

Write the five words from `getGPUMapGeneralizationParameterValues` into a caller-owned
`GPUParameterBuffer`. Use matching linear units on the map and in the input plane. The packer
multiplies map lengths by `targetScale` and map area by its square, then rounds each threshold
once to float32. Native distances are bounded by 2^30 and native area by 2^50. Clearance is
inclusive, so equality vetoes the candidate, and zero clearance still vetoes contact. Mode,
spatial context, view identities and sizes are fixed at construction. Rewrite coordinates,
offsets or parameters between submissions of the compiled graph.

For N input features and V supplied vertices, provide V rows for `output.positions`, N + 1
for `geometryOffsets`, and N each for `geometryTypes`, `sourceFeatureRows` and
`representativeRows`. The compact output is in ascending representative source-row order and
has `status.count` features. The offset at that count ends the written vertex prefix. Geometry
types are 1 for a point, 2 for a two-vertex line and 3 for an implicitly closed polygon.
`representativeRows` maps each input to its compact output row or `0xffffffff` when excluded.
Members of an accepted aggregation share a compact output row.

| Status view | Meaning |
| --- | --- |
| `count`, `requiredCount` | Published features. |
| `overflow` | Zero because construction requires sufficient output capacity. |
| `invalidCount` | Rejected input features. |
| `unresolvedCount` | Rejected aggregation groups or collapse edits, or unfilled typification places. |
| `approximation` | One for the bounded generalization algorithm. |
| `complete` | One for usable input and settings with zero unresolved work. |

Every status view is one `uint32` word. Malformed offsets publish an empty result. Invalid
rings or packed settings suppress edits and retain usable inputs. If aggregation's connectivity
solver exhausts its fixed N + 1 rounds, the contributor retains the originals and counts the
connectivity stage as one unresolved item. `complete` covers the selected pass and its
algorithm's checks.

{/* lens:GPUMapGeneralization */}

{/* parameters: GPUMapGeneralization generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUMapGeneralization` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUMapGeneralization`.

- Packer: `getGPUMapGeneralizationParameterValues({
  targetScale,
  minimumArea = 0,
  minimumSeparation = 0,
  minimumWidth = 0,
  aggregationDistance = 0,
  targetFeatureCount = 1
})`, writes `GPU_MAP_GENERALIZATION_PARAMETER_LENGTH` (5) `float32` values.

Parameter-buffer settings packed by `getGPUMapGeneralizationParameterValues({
  targetScale,
  minimumArea = 0,
  minimumSeparation = 0,
  minimumWidth = 0,
  aggregationDistance = 0,
  targetFeatureCount = 1
})`:

| Field | Type | Description |
|---|---|---|
| `targetScale` | `number` | Denominator of the representative fraction, e.g. 10000 for 1:10000. |
| `minimumArea` (optional) | `number` | Map area below which collapse proposes a point. Defaults to zero. |
| `minimumSeparation` (optional) | `number` | Map distance through which a neighbouring footprint vetoes a replacement or selection. |
| `minimumWidth` (optional) | `number` | Map width below which collapse proposes a straight-skeleton segment. Defaults to zero. |
| `aggregationDistance` (optional) | `number` | Map distance through which polygon footprints are connected for aggregation. Defaults to zero. |
| `targetFeatureCount` (optional) | `number` | Desired number of retained polygons in typification, clamped to the input count. Default 1. |

{/* /parameters */}

### `GPUMapBufferClosing`

Import `GPUMapBufferClosing` from `@luma-contributors/analysis/gpu-spatial-analysis` and add it with
`graph.add(new GPUMapBufferClosing(props))`. The operation expands planar footprints by a round
radius, dissolves the expanded footprints, and contracts the union by the same radius. Use it
to close gaps and round concave notches. It is a separate contributor from
[`GPUMapGeneralization`](#gpumapgeneralization).

Supply valid, finite, simple planar rings in packed `float32x2` `positions`. Each polygon starts
with its shell, followed by its holes. A feature can group several polygons. The packed `uint32`
offsets start at zero, and the `featureOffsets` and `polygonOffsets` terminals must cover the
allocated polygon and ring tables, respectively. Source capacity is 32 features, 64 polygon
rows, 64 ring rows and 1024 vertices.

Pack one `float32` radius with `getGPUMapBufferClosingParameterValues({radius})`. The radius must
be in `[2^-20, 2^24]` native linear units. Geometry and parameter contents can change between
submissions. Both stages use round joins with `quadSegments` in `[1, 8]`, defaulting to 8. Each
overlay chooses a snap step at least as large as `vertexTolerance`, which must be in
`[2^-126, 2^127]`. Local planar coordinates preserve finer detail. Arc segmentation and snap
rounding can leave narrow holes or gaps near the resolution of the computation.

The expansion and contraction each support up to 64 rings and 1024 vertices, with separate limits
of 16384 intersections and 16384 noded segments per stage. The noded-segment budget also bounds
the corresponding overlay boundary. Set the expansion’s ring and vertex capacities in
`capacity.expansion`. The contraction derives its ring and vertex capacities from `output.geometry`.
Before winding assembly, both buffers check shrinking convex rings for a feasible inward offset.
Triangles use an inradius check. For other convex rings the operation clips shifted edge lines
against the inward half-planes, with a small extent-relative tolerance near tangency. This
check is bounded to 1024 vertices per ring. Other rings use the envelope and winding repair.

Allocate each output view in a separate buffer, disjoint from the inputs. The output geometry
contains one polygon per feature, with its shell and any holes. All three geometry offset views
must have the same length, one greater than the final ring capacity. Status fields are one-row
`uint32` views.

| Geometry status | Meaning |
| --- | --- |
| `count` | Written features, which can be provisional after capacity loss. |
| `ringCount`, `requiredRingCount` | Retained rings and the final assembly’s ring requirement. Upstream loss can make the requirement a lower bound. |
| `overflow` | Final ring or vertex capacity dropped rings. |
| `candidateOverflow` | Expansion, contraction noding, boundary or other topology loss. |
| `unresolvedCount` | One when the resident radius is invalid, otherwise zero. |
| `approximation` | Always one. |
| `complete` | One when the geometry is complete at the computation’s precision. |

`output.membership.leftRows` and `rightRows` are equal-length `uint32` views. Their capacity can
range from 1 to the final ring capacity times the input feature count, at most 2048 pairs. The
live prefix is sorted by closed feature row then original feature row. A pair requires
positive-area intersection with the original footprint. This includes wholly contained sources
and distinguishes parts that separate during contraction. Edge and point contacts add no pair.
Snap rounding can change near-boundary membership.

Membership has its own `count`, `requiredCount` and `overflow`. Candidate loss, including
incomplete geometry, is reported in `candidateOverflow`. Geometry loss withholds all pairs.
`unresolvedCount` includes uncertified predicates and, when pair storage and candidates are
complete, polygons with no input overlap. Closing can create a detached polygon in a gap.
Its lineage is unresolved even when the geometry is complete. `membership.status.complete`
certifies exhaustive overlap membership with at least one source row for every result polygon.

{/* lens:GPUMapBufferClosing */}

{/* parameters: GPUMapBufferClosing generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUMapBufferClosing` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUMapBufferClosing`.

- Packer: `getGPUMapBufferClosingParameterValues({
  radius
})`, writes `GPU_MAP_BUFFER_CLOSING_PARAMETER_LENGTH` (1) `float32` values.

Parameter-buffer settings packed by `getGPUMapBufferClosingParameterValues({
  radius
})`:

| Field | Type | Description |
|---|---|---|
| `radius` | `number` | Positive dilation and erosion radius in native planar position units. |

{/* /parameters */}

### `GPUShapeDescriptors`

Moment routing selects 256-edge tiles from 4,096 rows when scratch fits; the explicit serial route
remains. Moment tile count is uint32 bounded, and reduction scratch must fit the device.

Computes compactness, elongation, orientation, convexity and sliver flags for each polygon from its rings.

::lens{scenario=gpu-spatial-analysis.shape-descriptors rung=result caption="Left: 51 parks · right: coloured by Polsby-Popper compactness, 1 is a circle"}

Shape indices per polygon (momepy compactness, QGIS shape metrics, esda `shape`). Props: the four-level
polygon layout (`positions`, `featureOffsets`, `polygonOffsets`, `ringOffsets`; ring role by position),
`parameters` (`getGPUShapeDescriptorsParameterValues({sliverThreshold})`) and an `output` with any of `areas`,
`perimeters`, `polsbyPopper`, `schwartzberg`, `elongation`, `orientation`, `convexity`, `clockwise` and
`sliver`. It builds on `GPUGeometryMeasures` (area, perimeter, centroid) plus central second moments.
Both shape operation backends capture supported output columns by name at construction,
including prototype getters; inherited columns are declared and written like own properties.
`elongation = 1 - sqrt(lambda2 / lambda1)`. `orientation` is the major axis in radians in `(-pi/2, pi/2]`, and exactly 0 when the second moments are
isotropic (an axis-aligned square or a circle).
`convexity = area / hull area` uses a private gift-wrapping hull (`O(n * h)` per feature) for small features and `GPUGroupConvexHull` (`O(n log n)`, balanced) for large ones: `convexityMethod: 'auto'` chooses the monotone chain when features average at least 256 vertices, or when the optional `maximumVerticesPerFeature` prop declares a largest feature of at least `GPU_SHAPE_DESCRIPTORS_MONOTONE_CHAIN_LARGEST_VERTICES` (1024) vertices, so one huge feature among many small ones is not walked by a single invocation. The moments node still integrates one feature per invocation; a segmented-sum version (per-edge terms reduced with `sorted-segment-sums`) would balance it. Outputs have one row per feature and no `status.count`. `clockwise` is
read from the first ring (y up), and `sliver` is set when Polsby-Popper is below the per-frame threshold.
Coordinates are planar and degenerate features give NaN. A longitude/latitude `spatialContext` throws at
construction. Project first with `createGPULocalFrame` and `GPULocalFrameProjection`.
If `frame.unit` or a recognized `frame.crs` identifies an angular unit in a planar context, the
constructor rejects `areas`, `perimeters`, `polsbyPopper`, `schwartzberg`, `sliver` and `convexity`.
Project the positions to a planar linear frame for those outputs. For `orientation` alone, use
`coordinateSpace: 'planar'` and `metric: 'none'` with the angular frame and omit `units`. For example,
a planar `EPSG:4326` frame works in that context. Changing its metric to `'native'` throws at
construction. The resolved context, including its `frame` identity,
reaches the internal `GPUGeometryMeasures`. The gift-wrapping hull picks each next vertex with the
exact orientation predicate (`orientSign`) on the original positions.

Both hull methods use the contiguous vertex interval from the first ring offset to the final ring
offset. A final offset at or below the first gives an empty hull interval and NaN convexity. Area,
perimeter and moments are computed from the individual rings, so an earlier ring can still
contribute. If resident feature windows go out of order, the GPU uses per-feature gift wrapping
so that each window can use all its vertices, including rows shared with another window.
`CPUShapeDescriptorsOperation` defaults to these resident offset semantics and
accepts `storage: 'compact'` to check the full hierarchy.
`computeShapeDescriptorsOnCPU` checks the compact hierarchy by default and accepts
`storage: 'resident-capacity'` for resident snapshots.

#### How it computes

{/* lens:GPUShapeDescriptors */}

::lens{scenario=gpu-spatial-analysis.shape-descriptors rung=datum datum=0 caption="Winnemac Park: area, compactness, elongation and convexity"}

::lens{scenario=gpu-spatial-analysis.shape-descriptors rung=formula caption="Compactness, convexity, elongation and sliver flag from area, perimeter and moments"}

::lens{scenario=gpu-spatial-analysis.shape-descriptors rung=kernel caption="One thread per park accumulates area, moments and its hull"}

::lens{scenario=gpu-spatial-analysis.shape-descriptors rung=graph caption="Geometry measures feed the shape descriptor kernels"}

{/* parameters: GPUShapeDescriptors generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUShapeDescriptors` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUShapeDescriptors`.

- Packer: `getGPUShapeDescriptorsParameterValues(settings?)`, writes `GPU_SHAPE_DESCRIPTORS_PARAMETER_LENGTH` (4) `float32` values.

Parameter-buffer settings packed by `getGPUShapeDescriptorsParameterValues`:

| Field | Type | Description |
|---|---|---|
| `sliverThreshold` (optional) | `number` | Polsby-Popper compactness below which a polygon is flagged as a sliver. Default `GPU_SHAPE_DESCRIPTORS_DEFAULT_SLIVER_THRESHOLD`. |

{/* /parameters */}

### `GPULineDensity`

`output.status.requiredCount` counts reserved traversal records, including zero-length records
at an interior grid corner. For `(.5,.5)` to `(1.5,1.5)` on a unit `2 × 2` grid, two positive
cell spans require three records because the traversal advances both axes at the corner.
A `recordCapacity` of two therefore sets `overflow=1`; capacity three fits. Use the reserved
count, rather than the number of positive cell contributions, when sizing this buffer.

`GPU_LINE_DENSITY_PARAMETER_SCHEMA` exposes typed `GPUSpatialParameterSchema<'float32'>`
metadata, including `wordLength` and `fields`, through the public spatial-analysis entry point.
Its type is preserved for native NodeNext TypeScript consumers as well as workspace imports.

Sums street length per grid cell and divides by cell area, producing a line-density raster.

::lens{scenario=gpu-spatial-analysis.line-density rung=result caption="Grey: 223 Wicker Park streets · blue: metres of street per 100 m cell"}

Line length per grid cell and its density (length in the cell over cell area; not the QGIS or ArcGIS "Line density" tool, see Semantics). Props: `positions`, `lineOffsets`,
`columns`, `rows`, optional `spatialContext` (native planar by default, or longitude-latitude with the great-circle metric),
`recordCapacity`, `parameters`
(`getGPULineDensityParameterValues({minX, minY, cellWidth, cellHeight})`) and
`output: {lengths, densities?, status: {overflow, requiredCount?}}`. Segments are clipped to the grid and walked cell
by cell, and the lengths are summed per cell by a stable sort and a fixed-order reduction, so results are
bitwise reproducible. Spherical mode measures each clipped piece in the context's length unit using
the mean radius (`radius`); cell areas use `getGPUAuthalicSphereRadius` (the new `areaRadius` field),
in that unit squared. Lengths default to meters and cell areas to square meters; `units: 'kilometers'`
gives kilometers and square kilometers. A longitude/latitude segment is cut by the grid along the
straight line between its vertices in degrees and each piece is measured as a great circle, so the
total of a long segment depends on the grid (the segment (0, 60) to (90, 60) is 4,605 km as one piece and
about 5,004 km when cut by 1 degree cells): densify long segments first. Exceeding `recordCapacity` sets `status.overflow` and under-counts the
last segments. The intended physical boundary policy assigns an interior horizontal boundary
to the physical northern cell and an interior vertical boundary to the physical eastern cell.
Output row and column order only permutes the classified cells; see the float32 classification
limitation below. Closed rings are not special (pass ring edges as lines). Length per polygon is
[`GPULineLengthPerPolygon`](#gpulinelengthperpolygon).

For axis-aligned raster metadata, pair `getGPULineDensityParameterValues(grid)` with
`getGPULineDensityRasterOutputMapping(grid)` and matching dimensions:

```ts
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  getGPULineDensityParameterValues,
  getGPULineDensityRasterOutputMapping
} from '@luma-contributors/analysis/gpu-spatial-analysis';

const grid: GPURasterMetadata = {
  width: 1,
  height: 2,
  affine: [1, 0, 0, 0, -1, 2],
  pixelInterpretation: 'area'
};
const rasterSettings = {
  columns: grid.width,
  rows: grid.height,
  ...getGPULineDensityRasterOutputMapping(grid)
}; // Spread into GPULineDensity props; upload these packed parameters separately.
const parameterValues = getGPULineDensityParameterValues(grid);
```

Both parameter overloads and the raster mapping helper reject a minimum whose float32 encoding
moves it by at least one original or encoded cell size; subtract a common local origin from
positions and grid placement. The mapping helper also rejects an independently encoded zero
step even if the two corners round to different float32 values.

The packer retains `[minimumX, minimumY, positiveCellWidth, positiveCellHeight]`; the mapping
helper supplies `outputRowOrder: 'north-first' | 'south-first'` and
`outputColumnOrder: 'east-first' | 'west-first'` to match raster storage. Legacy settings default
to south-first rows and west-first columns. For a `1 × 2` north-up area grid with affine
`[1,0,0,0,-1,2]`, the packed values are `[0,0,1,1]` and mapping is north-first/west-first.
Interior segment `(.25,1.5) → (.75,1.5)` and boundary segment `(.25,1) → (.75,1)` each contribute
length `.5` to the physical northern cell: both give `[.5,0]` north-first; the boundary gives
`[0,.5]` south-first. Likewise, on a unit `2 × 1` grid, boundary segment
`(1,.25) → (1,.75)` belongs to the physical eastern cell, giving `[0,.5]` west-first and
`[.5,0]` east-first. Reversing storage order changes indices, not cell ownership or lengths.

These unit-grid examples have exactly representable grid coordinates. General float32 grids can
misclassify an exact physical boundary before permutation: for a `1 × 4` grid with
`h = Math.fround(0.11)`, `minY = -h`, `cellHeight = h`, a horizontal segment of length `.5` at
`y = 2*h` lies on boundary 3. Rounded division produces 2.999999761581421 before `floor`, so the
current traversal assigns south-first row 2 or north-first row 1, rather than the intended rows
3 and 0. The storage permutation cannot repair that earlier classification. The north/east
ownership policy is therefore not an exact-boundary guarantee for arbitrary float32 spacing/origins.

Maximum: `columns * rows` is at most `GPU_LINE_DENSITY_MAXIMUM_CELL_COUNT` (16,777,215), a device-independent constant: the per-cell sum dispatches one 256-thread workgroup per cell and the invocation index is a `u32`.

Uses `resolveGPUSpatialContext` and its shared validation errors. Declares `measure: 'area'`:
an azimuthal-equidistant local frame throws; project into a Lambert equal-area frame.

**Semantics.** `densities` is the line length inside the cell divided by the cell area, a box kernel
with the grid cell as its support, in context length units per square unit (meters per square meter
by default for longitude/latitude, kilometers per square kilometer with `units: 'kilometers'`). It is not the ArcGIS or QGIS circular-search-radius line density,
which spreads each line over a disk and is smooth; those need a smoothing step. For a smooth field,
rasterize `lengths` (or `densities`) and convolve it with `GPUConvolution` (with the same cell-index and
zero-boundary caveats as [`GPUPointDensity`](./operators-density.md#gpupointdensity) smoothing), or sample line points with
`GPURandomPointsOnLine` and use [`GPUKernelDensity`](./operators-density.md#gpukerneldensity).

#### How it computes

{/* lens:GPULineDensity */}

::lens{scenario=gpu-spatial-analysis.line-density rung=datum datum=97 caption="A central cell (column 7, row 6): road length and density"}

::lens{scenario=gpu-spatial-analysis.line-density rung=formula caption="Cell length sums clipped pieces; density divides by cell area"}

::lens{scenario=gpu-spatial-analysis.line-density rung=kernel caption="Segments walk the cells they cross, then pieces are summed per cell"}

::lens{scenario=gpu-spatial-analysis.line-density rung=graph caption="Count, scan and emit pieces, sort by cell, then a segmented sum"}

{/* parameters: GPULineDensity generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPULineDensity` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPULineDensity`.

- Packer: `getGPULineDensityParameterValues(settings)`, writes `GPU_LINE_DENSITY_PARAMETER_LENGTH` (4) `float32` values.
- Packer: `getGPULineDensityParameterValues(grid)`, writes `GPU_LINE_DENSITY_PARAMETER_LENGTH` (4) `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges

Parameter-buffer settings packed by `getGPULineDensityParameterValues(settings)` for `GPULineDensitySettings`:

| Field | Type | Description |
|---|---|---|
| `minX` | `number` | X of the grid's lower-left corner. |
| `minY` | `number` | Y of the grid's lower-left corner. |
| `cellWidth` | `number` | Cell width in position units (degrees for `'spherical'`). |
| `cellHeight` | `number` | Cell height in position units (degrees for `'spherical'`). |

{/* /parameters */}

### `GPULineLengthPerPolygon`

Sums the street length inside each polygon, with the count of segments that contribute.

Optional `featureOffsets` maps feature rows to linestring parts, while `lineOffsets` still maps
parts to vertices. Every part's clipped length contributes; empty features contribute zero.
With grouping, `lineWeights` has one value per feature and weights every segment of every part
of that feature. Without grouping it retains one value per linestring. `segmentCounts` counts
contributing segments, including separate overlapping parts; it does not count distinct features.
Candidate loss in any part sets `status.candidateOverflow` and `status.overflow` for the complete
operation. Retained lengths remain partial when either status reports capacity loss.
An edge with either endpoint nonfinite contributes nothing and consumes no candidate slot.
An all-empty multiline batch clears the polygon outputs and capacity statuses. Boundary-coincident
pieces use closed clipped-intersection semantics: outer/hole edges count, and a shared edge
contributes to both polygons. Point-only touches have zero length and do not count as segments.

::lens{scenario=gpu-spatial-analysis.line-length-per-polygon rung=result caption="Grey: sampled streets crossing three community areas · blue: total clipped street length in metres"}

The 448 sampled street centrelines span Lincoln Park (area 7), Logan Square (22), and West Town (24).
Both inputs use UTM 16N metres with the same false origin. Lengths describe this street extract,
not each community area's entire network. Regenerate only this extract with
`python3 scripts/lens-data/s3-geometry-data.py --line-length-per-polygon-only`.

Total line length inside each polygon (QGIS "Sum line lengths", PostGIS
`sum(ST_Length(ST_Intersection(line, polygon)))`). Props: `positions`, `lineOffsets`, `polygons` (a four-level
`GPUPolygonGeometryPort`), optional `lineWeights`, `spatialContext` (omitted: planar/native; or
longitude-latitude with the great-circle metric, replacing the former `coordinateSystem` and `radius`),
`pairCapacity`
(default `max(1024, 8 * positions.length)`), `maximumCrossingCount` (default 64, at most 1024: the crossings live in private memory) and
`output: {clippedLengths, weightedLengths?, segmentCounts?, status: {overflow}}`. Every vertex row that is not the last of its path
is a segment. Segments meet polygons through `GPUSpatialJoinCandidates`, are cut at every ring-edge crossing, and
each piece whose midpoint is inside (even-odd over all rings, so holes and multipolygons work, decided by the
exact point-in-ring rule of `utils/exact-geometry-wgsl.ts`; the cut parameters are f32 and only place pieces) is kept. Lengths
are summed per polygon by a stable sort and a fixed-order segmented sum, so results are bitwise reproducible
(segment counts use integer atomics). `weightedLengths` is `sum(clipped segment length * featureWeight)`: with `featureOffsets`,
one feature-row weight applies to every segment of every part owned by that feature; without it,
each linestring is its own feature. `segmentCounts` counts segments with positive length inside. A longitude-latitude context clips straight in
longitude/latitude, as `GPULineDensity` does, and measures each piece as the great-circle distance between its
endpoints. `status.overflow` is 1 when the candidate, BVH or crossing capacity was exceeded, and lengths can then be low.
Optional `status.candidateOverflow` isolates the candidate stage (pair capacity or BVH); it is 0 when only the
crossing bound was exceeded. The output is per polygon, so there is no per-row flag.

`computeLineLengthPerPolygonOnCPU` accepts the same typed-array line/feature offsets, polygon
hierarchy, optional feature weights and explicit pair/crossing budgets. It returns `clippedLengths`,
weighted lengths, contributing-segment counts and both overflow diagnostics. Float64 clipping and
accumulation round once into float32 output; near-edge fractions may differ from the GPU.
Boundary-coincident pieces use the same closed intersection on both backends. Invalid offset
hierarchies throw and valid empty arrays are accepted.
Internal `createLineLengthPerPolygonOperation` and `createCPULineLengthPerPolygonOperation` share
one packed planar contract. Geographic lengths remain available through the contributor.

Maxima: `positions` has at most `getGPULineLengthPerPolygonMaximumPositionCount(device)` (8,388,608 on a default device) rows and `pairCapacity` is at most `getGPULineLengthPerPolygonMaximumPairCapacity(device)` (16,777,216; the default is clamped to it). `maximumCrossingCount` is in [1, 1024].

Longitude/latitude edges must be linear. Prepare polygons that cross ±180 or enclose a pole with
`GPULonLatPolygonPreparation`; optional one-row `uint32` fields
`output.status.antimeridianUncertainCount` / `output.status.poleUncertainCount` report unprepared
rings. They are cleared and rewritten every encoding in lon/lat contexts. Supplying them with a
planar context is allowed and leaves them untouched.

Declares `measure: 'distance'`: a Lambert equal-area local frame throws; use an azimuthal-equidistant
frame. Longitude/latitude requires `metric: 'great-circle'`; other metrics throw the shared
`resolveGPUSpatialContext` error. Lengths use the context's length unit (meters by default for
longitude/latitude, kilometers with `units: 'kilometers'`).

Limits: lines are not unioned, so overlaps count once per line, as in QGIS; f32 precision (about
1e-6 of the segment length). The spec
checks 150 paths against 40 polygons against a float64 oracle at 5e-4 relative with exact counts, and spherical
lengths against a haversine oracle. No QGIS pin.

```ts
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  GPULineLengthPerPolygon,
  type GPULineLengthPerPolygonProps
} from '@luma-contributors/analysis/gpu-spatial-analysis';

// Fragment inputs: graph-owned geometry views and caller-owned output views.
declare const graph: GPUCommandGraph;
declare const positions: GraphDataView<'float32x2'>;
declare const lineOffsets: GraphDataView<'uint32'>;
declare const polygons: GPULineLengthPerPolygonProps['polygons'];
declare const clippedLengths: GraphDataView<'float32'>;
declare const segmentCounts: GraphDataView<'uint32'>;
declare const overflow: GraphDataView<'uint32'>;
graph.add(new GPULineLengthPerPolygon({positions, lineOffsets, polygons, output: {clippedLengths, segmentCounts, status: {overflow}}}));
```

#### How it computes

{/* lens:GPULineLengthPerPolygon */}

::lens{scenario=gpu-spatial-analysis.line-length-per-polygon rung=datum datum=2 caption="Community area 24 (West Town): metres of street and segment count"}

::lens{scenario=gpu-spatial-analysis.line-length-per-polygon rung=formula caption="Length inside a polygon sums pieces; weights and counts use the same pieces"}

::lens{scenario=gpu-spatial-analysis.line-length-per-polygon rung=kernel caption="Segments are cut at ring crossings and a midpoint test keeps inside pieces"}

::lens{scenario=gpu-spatial-analysis.line-length-per-polygon rung=graph caption="Candidate segment-polygon pairs, crossing cuts, then per-polygon sums"}

### Group medoids

For a representative point from each planar group, request
[`GPUGroupGeometry.output.medoidIndices`](./operators-statistics.md#gpugroupgeometry). The medoid
minimizes the sum of distances to the group's other points. Very small and very large group spreads
use a shared power-of-two scale to keep squared distances in range.

### `GPUGridGenerator`

Generates square, hexagon, triangle or point grids from an origin and cell size, flagging cells that touch a polygon.

::lens{scenario=gpu-spatial-analysis.grid-generator rung=result caption="Hexagons coloured by contact with West Town · grey: 1,275 places"}

Grid geometry (turf `squareGrid`, `hexGrid`, `triangleGrid`, `pointGrid`, QGIS create grid, PostGIS
`ST_SquareGrid`). Props: `gridType` (`'square'`, `'hex'`, `'triangle'` or `'point'`), `columns`, `rows`,
`parameters` (`getGPUGridGeneratorParameterValues({minX, minY, cellWidth, cellHeight})`) and
`output: {positions?, centers?, corners?, intersects?, cornerIntersects?}`. Size cell outputs with
`getGPUGridCellCount` and `getGPUGridVerticesPerCell`; size the unique square or hex vertex lattice
with `getGPUGridCornerCount`. Hexagons are pointy-top by default (`cellWidth` is flat to flat), triangles come in
alternating strips with half-cell row shifts (not turf's exact layout), and the point grid sits at cell
centers. Construction captures dimensions, orientation, the extent descriptor and view identities.
The graph reads the current contents of the captured parameter and extent views on every
submission. Output slices must have disjoint logical byte ranges. Views bound together in one
pass, including a geometry view read by its mask pass, must also have disjoint aligned binding
ranges. Separate passes can write disjoint slices of the same buffer.
The lattice is planar: `spatialContext` accepts only a planar
context (the default) and throws for longitude/latitude, so project first or use `GPUPointToCell`.

The bounded axes are `columns` and `rows`, not the total number of cells. Construction enforces
these shape/orientation limits so every integer lattice index converted to float32 is at most
`2^24`, where consecutive integers are exactly representable:

| Grid shape and orientation | Maximum `columns` | Maximum `rows` |
| --- | --- | --- |
| Square without `output.centers` | 16,777,216 (`2^24`) | 16,777,216 (`2^24`) |
| Point, or square with `output.centers` | 8,388,608 (`2^23`) | 8,388,608 (`2^23`) |
| Triangle | 8,388,607 (`2^23 - 1`) | 16,777,216 (`2^24`) |
| Pointy hexagon (default) | 8,388,607 | 5,592,405 |
| Flat hexagon | 5,592,405 | 8,388,607 |

Triangle columns use half-width lattice steps; hexagons use doubled and tripled indices, with
the axes swapped for flat hexagons. These are index-precision bounds, not a promise that the
allocation fits a device. Cell/output counts and storage bindings impose additional limits.
Polygon vertices and unique corners share the lattice calculation. Pointy-top and flat-top hex
centers use that lattice too when a large offset could overflow before canceling against a negative
origin. Triangle centers use a scaled vertex mean at large magnitudes. Float32 rounding can still
merge nearby positions when `minX` or `minY` is large relative to the cell dimensions. Use a local
origin and representable cell dimensions.
The center-specific admission bound applies to every point grid and to square grids requesting
`output.centers`: construction rejects either axis above 8,388,608 cells so half-cell indices
stay exact. Without this bound, even with origin zero and unit width, the center expressions at
zero-based columns 8,388,609 and 8,388,610 would both round to 8,388,610. A local origin alone
cannot fix this index-magnitude limit; split the grid into smaller locally indexed tiles.
Square corner-only requests and square polygon output without centers retain the larger integer
lattice bound. Before allocating views, call
`GPUGridGenerator.getMaximumAxisCellCounts({gridType, hexOrientation, centers})`; it returns
`{columns, rows}` maxima, where `centers` indicates whether center output is requested (point
grids always use the smaller bound). Coordinate scaling and translation can still round even
within these index limits; they do not promise distinct coordinates for arbitrary origins/sizes.

- `hexOrientation: 'flat'` (GeoPandas `make_grid(flat_topped=True)`): `cellWidth` is still the
  flat-to-flat distance (GeoPandas `cell_size`), columns step `1.5 * R`, rows step `cellWidth`, odd
  columns shift up half a cell, and the ring is counter-clockwise from angle 0. The lattice is anchored at
  `(minX - R / 2, minY)`, where GeoPandas starts half a cell off the offset. Matched GeoPandas to 1e-5 on
  16 cells.
- `extent` (a nested `{kind: 'polygons', positions, featureOffsets, polygonOffsets, ringOffsets}` port) and
  `output.intersects` (GeoPandas `make_grid(intersect=True)`): a per-cell `uint32` flag
  against a polygon (even-odd rings, holes, multi-polygon) with exact orientation predicates. Boundary
  contact counts, and point grids test the center. Cost is cells times extent edges. It is a flag, not a
  compaction: compact it with `GPUCompaction` for the subset. Matched Shapely `intersects` on five grid
  types (240 cells).
- `output.corners` implements GeoPandas `make_grid(feature_type='corners')` for square and hex grids.
  It emits every shared and boundary vertex exactly once using an integer lattice, without sorting or
  floating-point hashing. `output.cornerIntersects` independently tests those points against `extent`,
  including polygon and hole boundaries. Triangle and point grids do not expose corner output.
- Cell polygons compute every vertex from the same integer-lattice expression as `output.corners`, so
  neighbouring cells share bit-identical vertices (no 1-ulp cracks or overlaps along seams).

#### How it computes

{/* lens:GPUGridGenerator */}

::lens{scenario=gpu-spatial-analysis.grid-generator rung=datum datum=84 caption="A central hexagon (column 6, row 6): corners, centre and area flag"}

::lens{scenario=gpu-spatial-analysis.grid-generator rung=formula caption="Cell centre from the lattice, or the vertex mean for hexagon and triangle cells"}

::lens{scenario=gpu-spatial-analysis.grid-generator rung=kernel caption="One thread per cell builds corners from integer lattice coordinates"}

::lens{scenario=gpu-spatial-analysis.grid-generator rung=graph caption="Cell corners and centres, then the extent mask"}

{/* parameters: GPUGridGenerator generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUGridGenerator` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUGridGenerator`.

- Packer: `getGPUGridGeneratorParameterValues(settings)`, writes `GPU_GRID_GENERATOR_PARAMETER_LENGTH` (4) `float32` values.

Parameter-buffer settings packed by `getGPUGridGeneratorParameterValues`:

| Field | Type | Description |
|---|---|---|
| `minX` | `number` | X of the lower-left corner of the grid. |
| `minY` | `number` | Y of the lower-left corner of the grid. |
| `cellWidth` | `number` | Cell width. For `'hex'` it is the distance between opposite flat sides of a hexagon (the horizontal width when pointy-top, the vertical height when flat-topped; GeoPandas `make_grid(cell_size)`); for `'triangle'` the base of one triangle. |
| `cellHeight` | `number` | Cell height. Ignored by `'hex'` (a regular hexagon's pitch follows from `cellWidth`); for `'triangle'` it is the height of one strip (use `cellWidth * sqrt(3) / 2` for equilateral). |

{/* /parameters */}

### `GPUShapeGenerator`

Generates circle, sector or ellipse rings around centres and radii, with segment count set per frame.

::lens{scenario=gpu-spatial-analysis.shape-generator rung=result caption="Blue: 60 m circles around every 12th place · grey: all 1,275 places"}

Circles, sectors and ellipses around per-feature centers and radii (turf `circle`, `sector`, `ellipse`).
Props include `shape` (`GPUShapeType`), `centers`, `radii`, optional sector `bearings` and ellipse
`rotations`, `spatialContext` (planar by default, or `{coordinateSpace: 'longitude-latitude', metric:
'great-circle'}` with spherical destination and radii in the context's length unit, meters by default on the mean Earth radius; this replaces
the removed `coordinateSystem` prop and `GPU_SHAPE_GENERATOR_EARTH_RADIUS`), compile-time `maximumSegments` and per-frame `parameters`
(`getGPUShapeGeneratorParameterValues`). The segment count and the radius scale are per-frame, up to
`maximumSegments`; size outputs with `getGPUShapeVertexCount` and `getGPUShapeMinimumSegments`. The output
is packed rings plus GeoArrow-style vertex `offsets` (feature `f` starts at `f * V`) and an optional
`vertexCount`. Use `output.offsets` as **`ringOffsets` only**. For one ring and one polygon per
feature, `polygonOffsets` and `featureOffsets` are identity offsets `[0,1,...,featureCount]`;
they index rings and polygons respectively, not vertices. For two closed four-segment diamonds,
the three-level descriptor is:

```ts
import {
  computeLabelPointOnCPU,
  getGPUShapePolygonIdentityOffsets
} from '@luma-contributors/analysis/gpu-spatial-analysis';

// Two generated rings, five stored XY vertices each (including closure).
const generatedPolygons = {
  positions: Float32Array.of(
    1, 0, 0, 1, -1, 0, 0, -1, 1, 0,
    11, 0, 10, 1, 9, 0, 10, -1, 11, 0
  ),
  ringOffsets: Uint32Array.of(0, 5, 10), // rings -> vertices
  polygonOffsets: getGPUShapePolygonIdentityOffsets(2), // [0,1,2], polygons -> rings
  featureOffsets: getGPUShapePolygonIdentityOffsets(2) // [0,1,2], features -> polygons
};
const labels = computeLabelPointOnCPU(generatedPolygons);
// labels.points = [0, 0, 10, 0]; both features survive the handoff.
```

For graph consumers, import/upload these offset columns as `uint32` views alongside the generated
`float32x2` positions. Changing the segment count changes vertex offsets, not identity offsets.
Circles and sectors match turf 7.4 exactly (pinned). Ellipses default to the original
equal-parameter sampling; `ellipseSpacing: 'arc-length'` builds a normalized 257-sample quarter-ellipse
table per feature and inverts it for approximately equal edge lengths. The table is built before rotation
and, for geodesic shapes, before spherical destination; it costs 1028 transient bytes per feature and one
additional compute pass. Coincident sector bearings keep their center spokes. Geodesic f32 coordinates
round to about 0.5 m.

Declares `measure: 'distance'`: a Lambert equal-area local frame throws; use an
azimuthal-equidistant frame.

#### How it computes

{/* lens:GPUShapeGenerator */}

::lens{scenario=gpu-spatial-analysis.shape-generator rung=datum datum=0 caption="Place 0: its 24-segment circle ring of 25 vertices"}

::lens{scenario=gpu-spatial-analysis.shape-generator rung=formula caption="Each vertex offsets the centre by the radius along its bearing"}

::lens{scenario=gpu-spatial-analysis.shape-generator rung=kernel caption="One thread per output vertex"}

::lens{scenario=gpu-spatial-analysis.shape-generator rung=graph caption="Ring vertices, then ring offsets"}

{/* parameters: GPUShapeGenerator generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUShapeGenerator` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUShapeGenerator`.

- Packer: `getGPUShapeGeneratorParameterValues(settings)`, writes `GPU_SHAPE_GENERATOR_PARAMETER_LENGTH` (2) `float32` values.

Parameter-buffer settings packed by `getGPUShapeGeneratorParameterValues`:

| Field | Type | Description |
|---|---|---|
| `segmentCount` | `number` | Segments (arc intervals) per shape this frame, clamped on the GPU to `[minimum, maximumSegments]` (minimum 3 for circles and ellipses, 1 for sectors). |
| `radiusScale` (optional) | `number` | Multiplier applied to every radius. Defaults to 1. |

{/* /parameters */}

### `GPUHilbertKeys`

Computes the Hilbert curve index of each point or box centre, optionally sorting rows into curve order.

::lens{scenario=gpu-spatial-analysis.hilbert-keys rung=result caption="Places coloured by order-6 Hilbert key: neighbours on the curve share colour"}

2D Hilbert curve index (order 1 to 16, `uint32`) of `positions`, or of feature box centers (`minima` and
`maxima`), within per-frame `bounds` `[minX, minY, maxX, maxY]` (or the GPU-reduced bounds of the valid
items when omitted; items outside are clamped to the border cells). `output.keys` holds the keys,
bit-exact against the CPU `xy2d` on exactly representable data, and optional `sortedRows` and `sortedKeys`
give the stable curve-order permutation from a radix `GPUSort`. Invalid items get key `4^order`
(`getGPUHilbertInvalidKey(order)`) and sort last. The default order is `GPU_HILBERT_DEFAULT_ORDER` (15), so the
invalid key never collides with a curve cell; at order 16 the invalid key `0xffffffff` equals the last cell. Cell borders depend on the f32
`(v - min) / extent`, and keys beyond order 16 (two words) are not provided.

`spatialContext` accepts planar coordinates or longitude/latitude with metric `'none'` (plain
coordinates for ordering; no antimeridian wrap). Metric contexts throw.

The Hilbert order clusters better than Morton: a CPU tree-cost proxy (sum of node perimeters of a complete
binary BVH over 16,000 boxes) was 27 percent lower on uniform, 21 percent on clustered and 15 percent on
road-like data. The joins' `spatialSort` now uses it by default (see
[Spatial sort default](./operators-joins.md#spatial-sort-default)).

#### How it computes

{/* lens:GPUHilbertKeys */}

::lens{scenario=gpu-spatial-analysis.hilbert-keys rung=datum datum=0 caption="Place 0: its curve cell and Hilbert key"}

::lens{scenario=gpu-spatial-analysis.hilbert-keys rung=kernel caption="Quantise to a cell, then a bitwise Hilbert transform per place"}

::lens{scenario=gpu-spatial-analysis.hilbert-keys rung=graph caption="Bounds reduction, keys, then a stable radix sort by key"}

### `GPULonLatPolygonPreparation`

Prepares lon/lat polygons for planar consumers by densifying edges, splitting at the antimeridian and capping pole rings.

::lens{scenario=gpu-spatial-analysis.lon-lat-polygon-preparation rung=result caption="Blue: 13 harbour zones densified to 0.005 degrees; none crosses the antimeridian"}

Prepares longitude/latitude polygon rings for linear-degree containment, rasterization and other
polygon consumers. All classification, densification, capping and splitting runs on the GPU;
construction validates only declared properties and view lengths. Non-pole edges take the short
longitude path. A degree-plane edge along the same pole retains its raw longitude step, so
Natural-Earth-style Antarctica needs no extra cap or split.

| Prop | Contract |
| --- | --- |
| `positions`, `featureOffsets`, `polygonOffsets`, `ringOffsets` | `GPUPolygonGeometryFields`; implicit ring closure, shell first and holes afterward. |
| `spatialContext` (required) | Declare `coordinateSpace: 'longitude-latitude'`, metric `'none'` or `'great-circle'`, and optional `edgeModel: 'linear'` (default) or `'great-circle'`. Omission has no default and throws at construction. |
| `parameters` | Four float32 words from `getGPULonLatPolygonPreparationParameterValues(edgeModel, settings?, target?)`; `GPU_LON_LAT_POLYGON_PREPARATION_PARAMETER_LENGTH = 4`. |
| `maximumPieceCount` | Integer in `[1, 65536]`, default `1024`, caps pieces per original edge. |
| `antimeridian` | `'split'` (default) or `'reject'` crossing features. |
| `poleRings` | `'cap'` (default) or `'reject'` pole-enclosing features. |
| `output` | `GPULonLatPolygonPreparationOutput`, caller-owned views and status scalars. |
| `id` | Defaults to `'lon-lat-polygon-preparation'`. |

`GPULonLatPolygonPreparationSettings.maximumSegmentDegrees` is the largest longitude or central-angle
step in degrees: default `0.1` for great-circle input and `0` for linear input. Zero disables
densification; great-circle input with zero is passed through as linear and sets `approximation`.
The helper rejects negative or NaN steps with
`getGPULonLatPolygonPreparationParameterValues maximumSegmentDegrees must be >= 0`.

The output `spatialContext` preserves the input metric, units and datum and declares
`edgeModel: 'linear'`. `output.positions` is a capacity-sized `float32x2` view with written longitudes
in `[-180, 180]`. Given F features, P polygons and R rings, allocate `featureOffsets` with F + 1
rows, `polygonOffsets` with 2P + 1 rows and `ringOffsets` with 2R + 1 rows. Each input feature keeps
its row: `featureOffsetsOut[f] = 2 * featureOffsetsIn[f]`. Within a feature, all main polygon copies
come first, then all east copies. Ring roles are preserved, including zero-vertex east copies for
noncrossing polygons. Unused rings and polygons stay in the topology. Any invalid ring empties its
whole feature; ambiguity, width greater than 360 degrees, nonfinite coordinates, latitude outside
`[-90, 90]`, or either reject option can cause this.

Optional `ringFlags` has R uint32 rows: bit 0 crossing, bit 1 pole-capped, bit 2 ambiguous edge,
bit 3 wider than 360 degrees, bit 4 nonfinite coordinate or invalid latitude, bit 5 densification
clamped. `status.overflow` is required; optional `count` reports vertices written, `requiredCount`
reports the exact final total when no intermediate stage overflowed, `invalidCount` counts rejected
features once each, and `approximation` is one when great-circle densification was clamped or disabled.
Dense, cap and both copies' clip streams each have capacity `output.positions.length`; clipping runs
only against longitude -180 and 180 because classification validates latitudes. Overflow from any
stage, including final merge, sets `overflow = 1`; all offsets remain monotone and within capacity.
Status is rewritten each encoding. If an intermediate stage overflowed, `requiredCount` instead
reports the conservative bound `8 * (D + 3 * R)`, saturated at `0xffffffff`, where D is the unclamped dense vertex count
(after `maximumPieceCount`) and R is the input ring count. Capping adds at most three vertices per
ring, each longitude boundary at most doubles a stream, and there are two copies. When representable,
this bound fits every intermediate stream and the final output on a rerun with the same input and parameters.
Size `output.positions` from `requiredCount`; transient memory scales with it. Dense scan offsets
also saturate at `0xffffffff`, preserving the written prefix after a uint32 carry. Additional source-row
scan arrays and topology metadata scale with input vertices and rings, without a `maximumPieceCount`
multiplier. An overflowed intermediate result is incomplete; use the resized rerun for analysis.

For example, a four-vertex square without seam crossings needs four output vertices. Capacity three
already overflows the dense stream and reports the conservative requirement `8 * (4 + 3) = 56`.
With sufficient capacity, disabling great-circle densification still writes the four original
vertices and sets `approximation = 1`; this does not reject the feature or set `invalidCount`.
Linear edges with no densification instead give `approximation = 0`. These status words and each
full `ringFlags` word overwrite previous caller values on resubmission.

Applications can format readback diagnostics with these exact messages (the library does not log):

- `${n} features rejected: ambiguous or over-wide rings`
- `${n} rings cross the antimeridian; prepare polygons first` (consumer `antimeridianUncertainCount`)
- `${n} rings enclose a pole; prepare polygons first` (consumer `poleUncertainCount`)
- `densification clamped; raise maximumPieceCount`

Sutherland-Hodgman clipping can leave zero-width bridges on the seam. The half-open containment
rule assigns a point at -180 to the west side only; a point at +180 belongs to neither side.
Kept canonical vertices retain their exact float32 bits. Wrapped longitude plus integer turns
persists through intermediate buffers; reconstructed longitudes exist only in shader registers.

A ring winding once around longitude is capped at the nearer pole, using the sign of its
mid-latitude `(minLat + maxLat) / 2`; exactly zero is ambiguous. The cap retains the unwrapped
closing endpoint before the two pole vertices, preserving the final edge. The heuristic ignores
winding direction and can choose the wrong cap for an intended complement. Represent that
complement as a world shell with the ring as a hole, or choose `poleRings: 'reject'`.
Great-circle minor arcs through a pole, and antipodal endpoints, are ambiguous in v1.

Edge models matter for long edges. At 45 degrees latitude, an east-west edge spanning 1 degree
bows about 120 m as a great circle; 10 degrees gives about 12 km. A 60-degree edge reaches about
49.1 N instead of 45 N, a deviation of about 455 km. Approximate H3 average-edge deviations at 45 N:

| Resolution | Average edge length | Great-circle / linear-degree deviation |
| --- | --- | --- |
| 0 | 1281 km | about 32 km |
| 1 | 483 km | about 4.6 km |
| 2 | 183 km | about 660 m |
| 3 | 69 km | about 93 m |
| 4 | 26 km | about 13 m |
| 5 | 9.9 km | about 1.9 m |

Multiply these estimates by about 1.7 at 60 degrees. The originally proposed 1.2 m bound for a
0.1-degree step is slightly low: the binary64 oracle measures 1.336 m on the 60-degree edge at
45 N. Use **about 1.3 m** for that fixture (the regression limit is 1.4 m), before float32 position
rounding; this is not a universal certified error bound. See the longitude/latitude precision
notes for the additional coordinate quantization error.


#### How it computes

{/* lens:GPULonLatPolygonPreparation */}

::lens{scenario=gpu-spatial-analysis.lon-lat-polygon-preparation rung=datum datum=0 caption="Input ring 0: its classification flags"}

::lens{scenario=gpu-spatial-analysis.lon-lat-polygon-preparation rung=kernel caption="Densify, classify, cap, normalise and clip stages"}

::lens{scenario=gpu-spatial-analysis.lon-lat-polygon-preparation rung=graph caption="Scans publish the doubled main and east topology"}

{/* parameters: GPULonLatPolygonPreparation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPULonLatPolygonPreparation` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPULonLatPolygonPreparation`.

- Packer: `getGPULonLatPolygonPreparationParameterValues(edgeModel, settings?)`, writes `GPU_LON_LAT_POLYGON_PREPARATION_PARAMETER_LENGTH` (4) `float32` values.
  - `edgeModel` (`GPUSpatialEdgeModel`)

Parameter-buffer settings packed by `getGPULonLatPolygonPreparationParameterValues`:

| Field | Type | Description |
|---|---|---|
| `maximumSegmentDegrees` (optional) | `number` | Maximum longitude or central-angle step in degrees; zero disables densification. |

{/* /parameters */}

### `GPURectangleClip`

Clips lines or polygon rings to an axis-aligned rectangle, rejoining the surviving line pieces.

::lens{scenario=gpu-spatial-analysis.rectangle-clip rung=result caption="Grey: Wicker Park streets · blue: pieces inside the 900 m by 700 m rectangle"}

Clips lines or polygons to a rectangle (turf `bboxClip`, Shapely `clip_by_rect`, PostGIS `ST_ClipByBox2D`).
Props: `geometryType` (`'lines'` with `positions` and `lineOffsets`, or `'polygons'` with the four-level
`positions`, `featureOffsets`, `polygonOffsets` and `ringOffsets`), `parameters`
(`getGPURectangleClipParameterValues({minX, minY, maxX, maxY})`) and `output: GPURectangleClipOutput`
(`positions`, `lineOffsets`, `status` with `count` (output lines, or rings for polygons), `overflow`, optional `requiredCount` (unclamped lines or rings), `vertexCount` and `requiredVertexCount`, and, for lines,
`sourceLineIndices`). Lines use Liang-Barsky, and the pieces are re-joined into lines, so a line that leaves and
re-enters becomes several lines. When the line slots fill, vertex emission, `status.vertexCount`,
and the terminal line offset stop at the first rejected line's vertex start, or at vertex capacity
if reached first. Both `requiredCount` and `requiredVertexCount` report the full unclamped totals.

Polygons use Sutherland-Hodgman in four count, scan and emit stages. Each input ring keeps an
output slot, which can be empty. `output.lineOffsets` holds the output ring offsets, while the
input `featureOffsets` and `polygonOffsets` still describe the hierarchy. Concave shapes can retain
zero-width bridges along clip edges. The bridges preserve the filled region subject to float32
rounding. All stages share the capacity of `output.positions.length`. Input and output position
views are each limited to `2^31 - 1` vertices. Polygon clipping budgets up to 45 graph command
nodes, including two for the invalid-ring mask.

The line clipper tracks the faces that constrain each retained segment. A piece continues through
an input fix when the fix is inside the rectangle and both neighboring segments survive. An outside
fix separates the pieces on either side. Single-vertex lines and segments that touch the rectangle
at a single point are dropped. Ordinary in-bounds line crossings keep their float32 interpolation
words. Publication corrects clip points that round outside the rectangle.

When rounded clipping parameters make a crossing ambiguous, such as when competing faces tie or
a crossing parameter reaches zero or one, the clipper evaluates the active face from the
represented coordinates. Recovery writes the represented bound on the constrained axis and rounds
the free coordinate to the nearest float32 value, with ties to even. Line face selection considers
up to four faces, and free-coordinate recovery uses at most 31 search steps. Fast-path division
uses divisor magnitudes from `2^-126` through `2^126`. Subnormal endpoint coordinates and subnormal
bounds on the active face use face recovery. Clip comparisons treat `-0` and `+0` as the same
coordinate, including on a zero-width boundary.

Polygon intersections write the represented bound in the constrained axis and use the same
lexicographic interpolation direction on shared edges in either winding. Each polygon stage
publishes float32 vertices for the next face, so intermediate rounding can affect later crossings.
A line fix containing NaN or infinity drops both incident segments, where present. A polygon ring
containing any nonfinite coordinate publishes an empty ring slot. Clipping uses straight planar
edges, including when the units are longitude and latitude.

Both modes require `output.status.count` and `output.status.overflow`; output `lineOffsets` must
have a terminal row (zero output lines with one terminal row is valid), and in polygon mode the
input `featureOffsets` and `polygonOffsets` must each have a terminal row (`ringOffsets` at least
two rows). With `output.polygonFeatures`, `sourceRows`, `status` and `status.count` are required.
Omissions raise a named `AnalysisValidationError` at construction.

With `output.polygonFeatures` wired, `getPolygonOutput()` publishes a `GPUGeneratedGeometryPort`.
Its `sourceFeatureRows` view is `output.polygonFeatures.sourceRows`. It holds the input feature row
for each retained feature slot, including empty features. Write feature counts to
`output.polygonFeatures.status.count` and optionally `output.polygonFeatures.status.requiredCount`.
The counts under `output.status` describe the rings.

`output.sourceRows`, `output.measures` and `output.status.approximation` are refused and typed as
optional `never`, including when callers prepare the output in a variable. Clipped
vertices can lie between input rows, and this operation has no input measure column from which
to interpolate measures. For line provenance request `sourceLineIndices`; omit vertex-row and
measure views. No approximation diagnostic is computed; inspect `overflow` for capacity loss.
The contributor-specific output type omits these three fields as well as rejecting them at runtime.

`spatialContext` defaults to native planar coordinates. A longitude-latitude context is accepted: the rectangle is in the same degrees as the input and edges are straight in longitude and latitude (turf `bboxClip`), with no antimeridian handling; a context declaring great-circle edges throws.

```ts
import type {Buffer} from '@luma.gl/core';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  GPURectangleClip,
  getGPURectangleClipParameterValues,
  type GPURectangleClipOutput
} from '@luma-contributors/analysis/gpu-spatial-analysis';

// parameters is the four-word float32 graph view of viewportBuffer.
declare const graph: GPUCommandGraph;
declare const positions: GraphDataView<'float32x2'>;
declare const featureOffsets: GraphDataView<'uint32'>;
declare const polygonOffsets: GraphDataView<'uint32'>;
declare const ringOffsets: GraphDataView<'uint32'>;
declare const parameters: GraphDataView<'float32'>;
declare const output: GPURectangleClipOutput;
declare const viewportBuffer: Buffer;
declare const minX: number, minY: number, maxX: number, maxY: number;
graph.add(new GPURectangleClip({positions, geometryType: 'polygons', featureOffsets, polygonOffsets, ringOffsets, parameters, output}));
viewportBuffer.write(getGPURectangleClipParameterValues({minX, minY, maxX, maxY}));
```

#### How it computes

{/* lens:GPURectangleClip */}

::lens{scenario=gpu-spatial-analysis.rectangle-clip rung=datum datum=0 caption="Clipped line 0: the road it came from"}

::lens{scenario=gpu-spatial-analysis.rectangle-clip rung=kernel caption="Liang-Barsky clips each segment against the rectangle"}

::lens{scenario=gpu-spatial-analysis.rectangle-clip rung=graph caption="Count, scan and emit surviving pieces, then rejoin lines"}

{/* parameters: GPURectangleClip generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPURectangleClip` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPURectangleClip`.

- Packer: `getGPURectangleClipParameterValues(settings)`, writes `GPU_RECTANGLE_CLIP_PARAMETER_LENGTH` (4) `float32` values.

Parameter-buffer settings packed by `getGPURectangleClipParameterValues`:

| Field | Type | Description |
|---|---|---|
| `minX` | `number` | Left edge. |
| `minY` | `number` | Bottom edge. |
| `maxX` | `number` | Right edge, at least `minX`. |
| `maxY` | `number` | Top edge, at least `minY`. |

{/* /parameters */}

### `GPUGeometryQuantization`

Compresses tile-local planar points, polylines and polygon boundaries into per-feature delta
streams and reconstructs them on the GPU. Round-trip mode writes one to four levels and reports
each level's geometric error against the input.

The round-trip behavior and limits below describe the default configuration with
`simplification` omitted. The opt-in coverage mode has additional requirements.

Pass packed `float32x2` `positions` and strict `uint32` partitions `featureOffsets` and
`partOffsets`. Each starts at zero and ends at the length of the next array. Each feature has at
least one part. Use `GPU_GEOMETRY_QUANTIZATION_PART_KIND` for the `partKinds` rows. A point
has one vertex, a line has at least two, and a shell or hole has at least four including its
repeated closing vertex. Ring roles determine area sign regardless of winding.

Import a float32 `GPUParameterBuffer` view packed by
`getGPUGeometryQuantizationParameterValues({extent, tolerances})`. Supply one nonnegative
tolerance in position units for each level. Zero preserves all source vertices. Positive
tolerances select vertices with shared Douglas–Peucker importance. Each ring also keeps its two
highest-priority interior rows, with ties going to the earlier row, so the retained ring rows are
nested across increasing tolerances. Each inclusive extent axis maps to the integer lattice
`[0, 2^bits - 1]`. The nearest lattice point is selected, with exact halfway cases rounding
upward based on the stored float32 operands.

Pass one `output.levels` descriptor per level and use a separate buffer for every writable view.
Allocate at least twice the source vertex count in `words` and at least the source vertex count
in decoded `positions`. Use one row per feature in `byteCounts` and `errors`, one row per
feature plus a terminal row in `wordOffsets`, and one row per input part plus a terminal row in
the decoded `partOffsets`. The terminal offsets delimit the populated word and vertex prefixes.
`output.sourceFeatureRows` preserves the original feature row order. Check `output.validity`
before consuming a row. Invalid rows have empty stream and position ranges and four NaNs in
`errors`.

Each feature starts on a uint32 word boundary with its delta predictor set to (0, 0). The
predictor carries across parts within that feature. The stream writes x then y as ZigZag-mapped
unsigned base-128 varints in vertex order. Bytes have little-endian significance within a word.
The final word's spare bytes are zero. `byteCounts` excludes that padding.

To decode later, persist the words, word offsets, byte counts, decoded part offsets, original
feature offsets, extent and bits of the saved level. Keep part tags and any polygon or application
metadata alongside the stream. Set `mode: 'decode'` with those views, a separate position
destination, row-aligned `validity` and `sourceFeatureRows`, and one-word `invalidCount` and
`complete` destinations. The decode parameter view uses its first four float32 values as the
extent. Larger backing views are supported when the live terminal offsets fit both the codec
and binding limits. A malformed partition rejects the batch. Missing or malformed payload
rejects the feature, including noncanonical or truncated varints, out-of-range deltas, nonzero
padding and disagreement with the saved vertex offsets. Rejected position ranges are unspecified.

| Error column | Meaning |
| --- | --- |
| 0 | Continuous symmetric Hausdorff distance over feature boundaries in position units. |
| 1 | Reserved zero. |
| 2 | Decoded minus source area in square position units, using shell shoelace magnitudes minus hole magnitudes. |
| 3 | Decoded minus source length in position units, using the sum of line and ring edge lengths. |

The distance compares complete edges in both directions against the opposing boundary.
It evaluates endpoints, projection boundaries and intersections of squared-distance pieces.
Polygon interiors are outside this measure. The event calculation uses float32, so roots and
distances round and subnormal results may flush. Area and length retain accumulation residuals
through the final subtraction. Snapping and simplification can collapse vertices, create
crossings or otherwise change topology.

Round-trip `status.invalidCount` counts rejected features. `status.complete` certifies that
every feature was processed successfully and simplification converged. `status.approximation`
is one for the lossy result. `iterationCount`, `converged` and `iterationLimitReached`
describe the shared simplification pass. Decode reports the number of rejected features and
whether every feature decoded successfully.

Round-trip accepts 1 to 32,767 source vertices, up to 32 vertices per feature including closing
rows, and 1 to 16 bits per axis. Decode enforces the same live vertex and per-feature limits.
Coordinates must lie in the inclusive extent, within ±2²⁰. The float32 extent span on each axis
must be at least 2⁻²⁰. Device binding limits apply. Buffer contents, extent and tolerances may
change on replay. Rebuild when changing mode, view shapes, level count or bits.

#### Opt-in coverage simplification

Set `simplification: 'coverage'` in round-trip mode to simplify shared boundaries before
snapping each level to its grid. Supply one valid, edge-matched planar polygon coverage per
tile. Each feature must have exactly one shell followed by its holes. Use identical vertices
on both sides of every shared edge, including a vertex at every contact. Close every ring
explicitly. Coordinates must be normal float32 values or zero. The mode accepts up to 96 source
rows per tile and 32 per feature, including closing rows, with one to four levels and one to
16 bits per axis. The extent, output capacity and device binding limits above also apply.

At each level, `GPUCoverageSimplification` proposes a common keep mask. The codec compares
snapped results from the proposed mask and the full source vertex set. It checks shared source
chains, new contacts and crossings, cyclic order at junctions, ring winding and containment.
Features that share a source vertex choose one route as a component. The codec audits the
combined tile and considers both uniform routes as fallbacks. Levels choose routes independently.

Each level's tolerance bounds the reported continuous symmetric boundary Hausdorff distance
in planar units, subject to float32 rounding. Zero keeps every source vertex before snapping.
A topology-safe level over tolerance retains its payload and errors and sets `status.complete`
to zero. If no tested route certifies topology, the entire level has zero byte counts, empty
word and decoded vertex intervals, and four NaNs per error row. Use each level's `byteCounts`
to find its published feature payloads. `output.validity` covers all levels, so a withheld level
clears validity across the tile. `output.sourceFeatureRows` still maps rows to the input in order.
A malformed feature makes the coverage tile unusable.

`status.iterationCount` counts proposed levels on a usable tile. `converged` and
`iterationLimitReached` reflect the coverage proposal's line and topology repair budgets.
`status.complete` requires a usable tile, convergence, and topology and tolerance checks to
pass at every level. Rebuild the graph to change `simplification`.

Each saved coverage feature payload starts with the bytes `80 00 02`. The first two bytes
form a noncanonical varint in the legacy format. The third byte identifies version 2. Coverage
certification and version 2 decoding interpolate the exact lattice coordinate between the
stored float32 extent endpoints and round once to float32, with ties to even. The saved-stream
decoder reads the version from each payload and rejects unknown versions. `byteCounts`
includes the version header and excludes word padding. Untagged payloads use the original
float32 interpolation, including in the default round trip.

{/* lens:GPUGeometryQuantization */}

{/* parameters: GPUGeometryQuantization generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUGeometryQuantization` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUGeometryQuantization`.

- Packer: `getGPUGeometryQuantizationParameterValues(settings)`, writes the `float32` parameter view.

Parameter-buffer settings packed by `getGPUGeometryQuantizationParameterValues`:

| Field | Type | Description |
|---|---|---|
| `extent` | `readonly [number, number, number, number]` | - |
| `tolerances` | `readonly number[]` | One planar tolerance per level, in positions' units. Zero keeps every source vertex. For coverage simplification, this also bounds the measured source-to-decoded boundary error. |

{/* /parameters */}

### `GPUProbabilisticGeometry`

Evaluates four predicates for aligned pairs under independent isotropic Gaussian point error.
Construct the contributor with caller-owned packed graph views, then call `graph.add(contributor)`.
Row `i` of `points` gives the mean for row `i` of the predicate's operands. Use a planar
`spatialContext` with the native metric. Express coordinates, radii and standard deviations in
the same linear units. A standard deviation of zero represents a fixed point.

| `predicate.kind` | Additional inputs | Probability and interval |
| --- | --- | --- |
| `distance` | `otherPoints`, `otherStandardDeviation`, `radii` | Probability that the two independently uncertain points lie within the inclusive radius. The Rice scale is the root sum of the two variances. The interval repeats the estimate. |
| `half-plane` | `lineStarts`, `lineEnds` | Normal CDF of the signed perpendicular distance divided by sigma. The positive side is left of the directed line and includes the boundary for a fixed point. The interval repeats the estimate. |
| `segment-buffer` | `lineStarts`, `lineEnds`, `radii` | Midpoint of a lower and upper enclosure for the closed capsule, subject to CDF error and float32 rounding. The lower shape combines the central rectangle and two inscribed rectangles. The upper shape is the bounding rectangle. A zero-length segment uses disk mass. A fixed point uses the closed-segment distance. |
| `polygon` | `polygon`, `parameters`, optional `intersection`, `sampleCount` and [`vertexUncertainty`](#polygon-vertex-uncertainty) | Proportion of draws covered by the operand. With `intersection`, the same point draw must be covered by both operands. Usable rows report a clipped two-sided 95% Hoeffding interval when any contributing uncertainty is positive and a point interval when all contributing uncertainties are zero. |

Distance uses the equivalent noncentral chi-square CDF with two degrees of freedom. The
implementation uses a positive Poisson mixture for moderate standardized arguments and fixed
conditional-normal quadrature over the disk otherwise. Near the radius it recovers the signed
gap from a squared-distance residual. Half-plane and capsule projections evaluate the signed
determinant before dividing by line length. A half-plane with coincident endpoints is unresolved.
Extreme tails can round to zero or one in float32.

Polygon offsets start at zero, are nondecreasing and include terminal entries. Use
`geometryOffsets` from pairs to polygons, `polygonOffsets` from polygons to rings and
`ringOffsets` from rings to packed vertex `positions`. A pair may have an empty polygon span.
Rings close implicitly and use even/odd fill within a polygon, including self-crossings.
Polygons within an operand are unioned. Boundaries recognized by the upstream predicate count
as covered. A malformed offset invalidates the operand batch. Uncertified classifications,
including degeneracies detected by the upstream predicate, are unresolved.

The polygon packer writes `[seed, scenario]` into `predicate.parameters`. Philox addresses normal
draws by pair row, sample ordinal and axis, so reordering pairs changes their draws. For positive
sigma, the reported interval clips `estimate ± sqrt(log(40) / (2 * sampleCount))` to `[0, 1]`.
This covers binomial sampling error per row under the independent Bernoulli model. The finite
normal sampler, float32 rounding and geometric classification contribute separate numerical error.
Omitting `predicate.vertexUncertainty` keeps the polygon vertices fixed.

Each destination column has at least one row per pair. `output.probabilityInterval` stores
`[lower, upper]` in `float32x2`. Invalid rows write NaN to all probability components and zero to
`output.validity`. Both status views have exactly one uint32 row. `output.status.unresolvedCount`
counts invalid rows. `output.status.approximation` is one for nonempty segment-buffer and polygon
batches and zero for distance, half-plane and empty batches. Unused destination capacity stays
untouched.

The view layouts, pair count, spatial context, predicate kind, optional intersection and sample
count are construction-time choices. All view contents can change between submissions. The
maximum pair count and total polygon draw count are each 1,048,576. `sampleCount` defaults to
1,024 and accepts 1–4,096. Each operand per pair supports at most 8 polygons, 16 rings and
256 vertices. Across all draws, each operand can replicate at most 1,048,576 rows at each
hierarchy level. Active buffers must also fit the device's storage binding limit.

Point means and line endpoints must be finite with component magnitudes at most 2^60.
Standard deviations and radii must be zero or in [2^-60, 2^60]. Distance point views and polygon
vertex views start at an eight-byte-aligned offset. Differences below the normal float32 range
can be unresolved. A positive-sigma polygon row is unresolved if
`max(abs(mean.x), abs(mean.y)) * 2^-23 > sigma / 64`. Translating the point and polygons to a
shared local origin can restore draw resolution.

```ts
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  GPUProbabilisticGeometry,
  type GPUProbabilisticGeometryOutput
} from '@luma-contributors/analysis/gpu-spatial-analysis';

declare const graph: GPUCommandGraph;
declare const points: GraphDataView<'float32x2'>;
declare const otherPoints: GraphDataView<'float32x2'>;
declare const standardDeviation: GraphDataView<'float32'>;
declare const otherStandardDeviation: GraphDataView<'float32'>;
declare const radii: GraphDataView<'float32'>;
declare const output: GPUProbabilisticGeometryOutput;
graph.add(new GPUProbabilisticGeometry({
  points,
  standardDeviation,
  spatialContext: {coordinateSpace: 'planar', metric: 'native'},
  predicate: {kind: 'distance', otherPoints, otherStandardDeviation, radii},
  output
}));
```

{/* lens:GPUProbabilisticGeometry */}

#### Polygon vertex uncertainty

Set `predicate.vertexUncertainty` on a planar `kind: 'polygon'` predicate with one operand.
Omit `predicate.intersection`. Vertex positions are means. Point error remains independent
of the vertex errors. Set the point standard deviation to zero for a fixed query.

| `vertexUncertainty.kind` | Packed input | Sampling model |
| --- | --- | --- |
| `independent` | `standardDeviation` with one `float32x2` row `[sigmaX, sigmaY]` per vertex | Each coordinate of each vertex uses its own standard normal draw. |
| `covariance-factor` | `covarianceFactor` with a `float32x2` row `[xLoading, yLoading]` at `vertex * factorCount + factor` | Interleave the x and y loadings as rows of `L`. The displacement is `Lz` and the joint covariance is `LLᵀ`, where `z` is a vector of independent standard normal values. `factorCount` can be 1–16. Singular covariances and zero-variance coordinates are supported. |

For each sample ordinal, the covariance-factor route shares the same `z` across all vertex
rows, including across polygons and query pairs. Pair estimates can therefore be correlated.
Philox draws are reproducible for fixed input ordering, seed and scenario. Point errors use
slots 0 and 1, independent vertex errors use slots 2 and 3 keyed by flattened vertex row, and
covariance modes use slots 4 and higher. Layout, uncertainty kind and factor count are fixed
at construction. Buffer contents, including uncertainty values and seed/scenario, may change
between submissions.

The polygon limits above apply to both error models. These include 1–4,096 samples per pair
(default 1,024), at most 1,048,576 pairs, 1,048,576 pair draws, and 1,048,576 replicated rows per
hierarchy level. A pair supports up to 8 polygons, 16 rings and 256 vertices. Active input,
output and scratch bindings must fit the device's storage binding limit. Each vertex mean
component must be finite with absolute value at most 2^60. Deviations and absolute factor
loadings must be zero or in [2^-60, 2^60]. A moving coordinate is unresolved if
`abs(mean) * 2^-23 > marginalStandardDeviation / 64`. For a factor, the marginal standard
deviation is the Euclidean norm of that coordinate's loadings.

Supply `output.drawCounts` with at least one packed `uint32x3` row per pair on this route.
The row stores `[invalidCount, unresolvedCount, boundaryCount]`. The three counts are disjoint.
Omit this destination for the other routes.

- Invalid draws include malformed offset hierarchies, hierarchy work above the per-pair
  limits, polygons without rings, rings with fewer than three vertices, invalid points or
  vertex means, and invalid uncertainty values. A pair may have an empty polygon span. When
  the batch has no vertices, its zero-row vertex inputs still require the specified layouts and
  graph ownership. They stay unbound.
- Unresolved draws include insufficient float32 spacing, an upstream uncertain classification,
  and boundary contacts that the vertex-sampling route cannot certify. An upstream boundary
  label requires a fixed query that coincides with a fixed vertex or lies on an axis-aligned
  edge with a fixed normal coordinate. The endpoints must bracket the query after accounting
  for their draw-rounding bounds. This check can withhold genuine contacts, including
  non-axis-aligned edge contacts away from fixed vertices.
- `boundaryCount` counts draws with at least one certified component-ring contact, including
  a contact inside the polygon union. Such a draw counts as contained. Rings close implicitly,
  with even/odd fill within each polygon and union across polygons.

Any invalid or unresolved draw sets the pair's validity to zero and writes NaN to its
probability and interval. `status.unresolvedCount` counts the pair once. A usable stochastic row
reports the hit fraction and `estimate ± sqrt(log(40) / (2 * sampleCount))` clipped to `[0, 1]`.
The interval covers binomial sampling error for that row. Float32 and finite-normal-sampler
errors are outside the interval. Usable rows with zero point and vertex uncertainty report a
point interval. The scalar `status.approximation` flags a nonempty polygon batch. Each
submission writes the active rows and preserves destination capacity beyond them.

#### Signed polygon area and delta-method variance

Set `output.areaVariance` alongside `output.drawCounts` on the single-operand polygon route with
`predicate.vertexUncertainty`. Supply a `GPUProbabilisticGeometryAreaVarianceOutput` with packed
`float32` views `signedArea` and `variance` and a packed `uint32` view `validity`, each with at least
one row per aligned pair. Supply exactly one packed `uint32` row in each of
`output.areaVariance.status.approximation` and `output.areaVariance.status.unresolvedCount`.
Choose the port at construction. Updated vertices, hierarchy offsets and uncertainty values take
effect on the next submission. For local projected frames, use `local-lambert-equal-area` with
this port and `local-azimuthal-equidistant` for the route with the port omitted.

The signed shoelace sum closes each ring implicitly and evaluates area at the mean vertices.
Counterclockwise rings contribute positive area, and clockwise rings contribute negative area.
Use opposite winding for holes that should subtract. Overlapping rings and component polygons
contribute algebraically. The kernel accumulates exact products of the stored float32 coordinates
across rings and polygons before converting the final signed area to float32. `signedArea` uses
squared native coordinate units, and `variance` uses native coordinate units to the fourth power.

For vertex `i`, the gradient uses the preceding and following vertices in the same ring.
It is `gᵢ = ((y_next − y_prev) / 2, (x_prev − x_next) / 2)`. With independent axis errors,
the kernel sums `(gᵢₓ σᵢₓ)² + (gᵢᵧ σᵢᵧ)²` over vertices in float32. With a covariance factor
`L`, the variance is `‖Lᵀg‖²`. Each varying column sums exact signed products across all rings
and polygons. The projection is rounded to float32 before squaring, with subnormal projections
contributing zero. Identical loadings at every vertex represent a rigid translation and contribute
exactly zero. The computation uses the supplied factor directly.

Area validity is independent of point error and containment diagnostics. A valid empty polygon
span publishes zero area, zero variance and validity one. Malformed hierarchy offsets or a failed
producer completeness check withhold the whole area batch. A component polygon without rings, a
ring with fewer than three vertices, an invalid vertex or uncertainty value, or a per-pair limit
violation withholds its area row. Publication requires finite float32 area and variance. A nonzero
signed area with magnitude below `2^-126` before rounding also withholds the row. Each withheld
row writes two NaNs and validity zero. `approximation` is one for a submission with any pairs, and
`unresolvedCount` counts the withheld area rows. Both status words are zero for an empty batch.
The area pass writes only active output rows and uses the existing seeded containment route and
draw-count rules.

The existing polygon, draw and numeric input limits apply. Each pair can contain up to 8 polygons,
16 rings and 256 vertices. The vertex-error factor has 1–16 columns. The area pass uses two
transient float32 values per pair plus the valid-row reduction scratch. The area kernel for
nonempty vertex buffers uses 32 lanes per workgroup and seven storage bindings, with up to
3,904 bytes of workgroup memory at 16 factor columns. Device limits still apply.

The delta method reports first-order variance for a fixed ring topology. Higher-order variance,
shifts in expected area, topology-change probabilities and geodesic area are outside its scope.

#### Resident-capacity polygon inputs

The `GPUProbabilisticGeometryPolygon.storage` default is `'compact'`, which requires the terminal
offsets to cover the supplied child allocations exactly. Use `'resident-capacity'` for
fixed-capacity producer views. The terminal pair offset gives the live polygon count, its polygon
offset gives the live ring count, and that ring offset gives the live vertex count. Each reachable
offset prefix starts at zero, is nondecreasing and stays within the allocation. The reachable
prefixes determine the geometry. If the operand supplies `status.complete`, use a packed one-row
`uint32` view. The operand is usable only when that word is one.

For block polygons from `GPUSpatialCrossValidation`, pass `geometry.featureOffsets` as
`geometryOffsets` and use the producer's other polygon views and `status.complete` directly.
Align point rows with feature slots and size the uncertainty views to the allocated vertex count.
Live counts can change between submissions. Resident capacity reserves one point, polygon and ring
slot per draw for classification. The copied polygon and ring row limits include those slots.

{/* parameters: GPUProbabilisticGeometry generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUProbabilisticGeometry` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUProbabilisticGeometry`.

- Packer: `getGPUProbabilisticGeometryParameterValues(seed?, scenario?)`, writes the `uint32` parameter view.
  - `seed` (`number`)
  - `scenario` (`number`)

{/* /parameters */}


## `GPUMeshSignedDistanceField`

For a welded or simplified mesh, spread
`getGPUIndexedMeshSignedDistanceInputs(graph, mesh, status, frame)` into the
contributor props. Import the resident mesh views into the consumer graph and
pass the resulting mesh port with the field's frame. The helper checks compatible
Cartesian frames, refuses lossy producer status and borrows the live vertex and
triangle prefixes from a fresh producer status snapshot.

`GPUMeshSignedDistanceField` from `@luma-contributors/analysis/gpu-spatial-analysis` samples Euclidean
distance to indexed triangles on a dense Cartesian grid. Add it with
`graph.add(new GPUMeshSignedDistanceField(props))`. Supply packed `float32x3` positions,
`uint32x3` triangle indices, and one local coordinate frame with the same linear unit across
all axes. An explicit CRS must resolve to linear units or, when its unit is unknown, carry
a positive finite `frame.unit.metersPerUnit`. Use a local origin when world coordinates
are large.

Set `grid.dimensions` to `[width, height, depth]`. The index is
`x + width * (y + height * z)`. Pack the origin, positive axis spacings and `windingTolerance`
into seven `float32` words with `getGPUMeshSignedDistanceFieldParameterValues(settings)`.
For `lattice-point` sampling the origin is the first sample, and for `cell-center` sampling
the origin is the minimum cell corner. Placement rounds each packed origin-plus-spacing
expression once. Dimensions, placement mode, buffer layouts and tile budget are fixed at
construction. Rewrite packed parameters, positions or indices between encodings.

With a full traversal, a certified surface point publishes positive zero. Degenerate triangles
contribute their closed edges or point to distance and zero to winding. For cancellation-prone
face distances, the kernel uses the original-coordinate volume determinant and the projected
areas. An edge residual or underflow that rounds to zero without an exact surface hit leaves
the sample unresolved. Raw subnormal origin or tolerance words invalidate the frame. Nonzero
constructed coordinates below the normal float32 range invalidate the affected samples.

Elsewhere, `GPUWindingNumber` supplies signed winding, with outward-oriented faces contributing
positive winding. Winding above `0.5 + windingTolerance` gives negative distance and winding below
`0.5 - windingTolerance` gives positive distance. The inclusive band leaves sign unresolved and
retains the available unsigned magnitude. The tolerance defaults to 0.125 and accepts zero or
a positive normal float32 below 0.5. Open or flipped faces can affect the classification.
Topology and orientation remain the caller's responsibility. Float32 rounding can affect the
magnitudes and threshold decisions.

Provide one packed view per port and separate physical buffers for all writable views, disjoint
from the inputs. The grid-sized outputs are `distances`, `unsignedDistances` and `windingNumber`
(`float32`) and `validity` (`uint32`). `validity = 0` accompanies NaN signed distance. The winding
diagnostic is NaN on a detected surface or winding failure. Invalid placement or a malformed
processed triangle invalidates the affected magnitudes. Empty geometry publishes NaN distances,
zero winding on valid samples and zero signed validity.

The five `uint32` status views each have one row. `iterationCount` counts winding tiles.
`converged` requires full winding traversal and no indexed distance query that exhausted its
node budget. `iterationLimitReached` reports exhaustion of either budget. A short tile budget
withholds all signed samples and retains available prefix magnitudes and winding. In exact
arithmetic, a prefix magnitude is an upper bound on the full-mesh distance. `unresolvedCount`
counts missing signed samples, excluding valid placements on an empty mesh. `complete` is 1
when every signed sample is usable or the grid is valid and the mesh is empty.

The limits are 8,192 samples per axis, 65,536 samples total, 1,048,576 positions and 16,384
triangles. Coordinates are bounded by 2⁴⁰ per component. The `maximumIterations` budget
accepts 0–256 tiles of up to 64 triangles and defaults to 256. Each traversal may process at
most 16,777,216 sample/processed-triangle pairs. Device admission checks storage bindings
(including eight for publication), the grid dispatch, and reduction support for 256 lanes
and 3,072 bytes of workgroup storage before reserving scratch IDs.

{/* lens:GPUMeshSignedDistanceField */}

### `GPUMeshSignedDistanceFieldOperation`

Bind `grid.parameters`, `positions` and `triangles` by graph value name. The logical form lowers to
`GPUMeshSignedDistanceField` with the same settings and publishes four grid-sized planes and
five scalar status outputs. Give each output its own graph value.

### Indexed mesh distance

Set `distanceSearch: {}` at construction on `GPUMeshSignedDistanceField` or
`GPUMeshSignedDistanceFieldOperation` to index the unsigned distance search. Omitting the option
selects exhaustive triangle distance. The options type is `GPUMeshSignedDistanceFieldSearchOptions`.
Each encoding builds triangle bounding boxes and refits a complete binary `GPUBVH` over the prefix
selected by the top-level `maximumIterations` tile budget. Winding visits that prefix separately.

The distance traversal visits the child with the smaller lower bound first. A nonempty subtree is
pruned only when its downward-rounded box bound strictly exceeds an upward-rounded upper bound
from a tested triangle's vertex or the zero bound from a certified surface hit. Equal bounds remain
eligible. Surviving triangles use the same selected distance and exact surface predicates as the
exhaustive route, including for degenerate segments and points. Leaves follow input triangle order.
Spatial grouping can improve pruning. Overlapping boxes and loose vertex bounds can require a full
walk. The device must also accommodate the BVH scratch views and refit dispatch.

`distanceSearch.maximumIterations` is a construction-time integer in `[0, 32767]`. It counts nodes
popped per sample, including pruned nodes, and defaults to a full tree budget. A sample that
exhausts this budget keeps its best available unsigned magnitude and publishes NaN signed distance
with `validity = 0`. A zero node budget with a nonempty triangle prefix yields no distance. Samples
whose distance walk finishes can still publish signed results if winding covers the full mesh and
the sign resolves or the sample is a certified surface point.

### Numerical compatibility and cancellation recovery

The default `robustNumerics: false` preserves the original exhaustive triangle, segment and
winding-band formulas. Indexed search uses those formulas on the triangles it visits. In this mode,
face-side cancellation can produce a triangle distance below its geometric box bound, so pruning
can change the result.

Set `robustNumerics: true` at construction on either form to certify near-edge projected membership
using exact signs on the original packed coordinates and to recover cancellation-prone segment
residuals using the original-coordinate cross product. For packed `windingTolerance` values of 0.25
or greater, the lower side of the inclusive ambiguity band compares winding directly with the exact
float32 endpoint `0.5 - windingTolerance`. Both choices use the same winding accumulator and
diagnostic output. The numerical option applies with either distance route.

{/* parameters: GPUMeshSignedDistanceField generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUMeshSignedDistanceField` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUMeshSignedDistanceField`.

- Packer: `getGPUMeshSignedDistanceFieldParameterValues(settings)`, writes `GPU_MESH_SIGNED_DISTANCE_FIELD_PARAMETER_LENGTH` (7) `float32` values.

Parameter-buffer settings packed by `getGPUMeshSignedDistanceFieldParameterValues`:

| Field | Type | Description |
|---|---|---|
| `origin` | `readonly [number, number, number]` | Position of sample (0,0,0) for lattice points, or the minimum corner for cell centers. |
| `spacing` | `readonly [number, number, number]` | - |
| `windingTolerance` (optional) | `number` | Inclusive half-width of the uncertain band around signed winding 0.5. Defaults to 0.125. |

{/* /parameters */}


## `GPURasterMaskPolygonSimplification`

Import `GPURasterMaskPolygonSimplification` from `@luma-contributors/analysis/gpu-spatial-analysis`.
Add `GPURasterMaskPolygons` to the graph, then add
`new GPURasterMaskPolygonSimplification({input: polygonizerOutput, parameters, output})` to the
same graph. Pack the Douglas–Peucker distance with
`getGPULineSimplificationParameterValues({tolerance})` from
`@luma-contributors/analysis/gpu-spatial-analysis`. Use planar units matching the packed positions.
The input geometry, its status and the tolerance can change between submissions. Set the view
shapes, optional planar `spatialContext`, `simplifyBoundary`, `maximumIterations` and
`topologyPairCapacity` when constructing the contributor.

The adapter reads live counts on the GPU, drops the repeated closure vertex for the coverage
solver and supplies one coverage feature per source polygon, including its holes. Adjacent
polygons use the same vertex decisions on a shared arc, so they publish identical XY words
in opposite directions. Unshared boundaries stay fixed by default. Set `simplifyBoundary: true`
to let the solver simplify the tile perimeter or boundaries around no-data holes.

The output uses separate caller-owned buffers. It retains polygon order, `polygonClassValue`,
`sourceFeatureRows` and the original cell-derived area in `sourcePolygonArea`. The simplified
planar area may differ. `positions` contains interleaved float32 XY in explicitly closed rings.
Both `ringOffsets` and `polygonOffsets` include a terminal entry. Read the live geometry and
counts for `materializeGPURasterMaskPolygonsGeoArrow`, using the polygonizer's local origin.

Each side accepts up to 1,310,720 position rows and 262,144 ring and polygon rows, with one
additional offset per offset view. The Douglas–Peucker budget is 1–1,024 rounds and defaults
to 64. The topology solver has four repair rounds and a final check. Its pair capacity
defaults to `max(256, 4 * input.positions.length)`. Scratch and work are sized by capacity.
The device must allow eight storage bindings per shader stage and fit the views and scratch
within its storage-binding and allocation limits. Tiles are simplified independently.

The output keeps the longest prefix of whole polygons that fits the polygon, ring and
position capacities. `count`, `ringCount` and `vertexCount` describe the written prefix.
`requiredCount`, `requiredRingCount` and `requiredVertexCount` describe the selected geometry
available to this stage before its own truncation. Vertex counts include closure vertices.
`overflow` reports final-output loss. For incomplete source input, the adapter copies the
available prefix subject to its own output capacities, sets `inputIncomplete` and clears
`complete`. Read upstream required counts from the input status.

Zero tolerance copies the live source geometry words subject to output capacity. For positive
tolerance, each nonzero packed XY magnitude must lie in [2^-16, 2^22]. The original tile
geometry is selected outside that window or if the topology pair list overflows, in which case
`candidateOverflow` is set. The original is also selected if conflicts remain, contacts or
contact-delimited loops change, ring winding cannot be certified, or coincident shortcuts do
not cover the same original vertex words in opposite directions. A change to a ring that
revisits a point triggers the same fallback. `approximation` reports an accepted shortcut in
the written prefix. `complete` reports whole-tile coverage for the selected geometry.
`converged` and `iterationLimitReached` describe the line solve. A pass-through without a
solve writes 1 and 0 respectively. Each status field occupies one `uint32` row.

{/* lens:GPURasterMaskPolygonSimplification */}

{/* parameters: GPURasterMaskPolygonSimplification generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterMaskPolygonSimplification` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPURasterMaskPolygonSimplification`.

- Packer: `getGPULineSimplificationParameterValues(settings)`, writes `GPU_LINE_SIMPLIFICATION_PARAMETER_LENGTH` (4) `float32` values.
  - Input port: `parameters`.
  - This consumer reads only `tolerance`; other settings in the shared layout are ignored.

Parameter-buffer settings packed by `getGPULineSimplificationParameterValues`:

| Field | Type | Description |
|---|---|---|
| `tolerance` | `number` | Finite, non-negative Douglas–Peucker distance in the units of the packed planar positions. Zero preserves the original live rings subject to output capacity. |

{/* /parameters */}

## `GPUFootprintRegularization`

Add the regularizer after `GPURasterMaskPolygonSimplification` in the same graph. Use the
simplifier's whole output as `input`. Pass separate writable views for positions, per-polygon
change words and scalar status. Coordinates and distances use one planar frame. Each polygon
has one explicitly closed shell followed by its explicitly closed holes. Live offsets start at
zero, increase strictly within the live prefix and end at its ring or vertex count. The regularizer
borrows the ring and polygon offsets, class values, source rows, optional source IDs and
optional source area attribute by identity. The source area attribute is carried through
independently of the geometric area checks.

```ts
import {
  addGPUPredictionReconciliationPolygonInput,
  GPUFootprintRegularization,
  type GPUFootprintRegularizationProps
} from '@luma-contributors/analysis/gpu-spatial-analysis';

declare const simplifiedPolygons: GPUFootprintRegularizationProps['input'];
declare const parameters: GPUFootprintRegularizationProps['parameters'];
declare const output: GPUFootprintRegularizationProps['output'];

const regularizer = new GPUFootprintRegularization({
  input: simplifiedPolygons,
  parameters,
  output
});
graph.add(regularizer);
const prediction = addGPUPredictionReconciliationPolygonInput(
  graph,
  'regularized-prediction',
  regularizer.polygons.status.count,
  regularizer.polygons
);
```

For the live reconciliation handoff, size the simplifier and regularizer for at most 16,384
polygon slots. The adapter checks `polygonOffsets.length - 1` during graph construction. The
regularizer alone accepts up to 1,310,720 position rows and 262,144 ring and polygon rows, with
one terminal entry per offset view. It requires seven storage bindings per shader stage and
declares at most 12 command nodes. Device storage-binding and allocation limits apply.
Shapes, view identities and spatial context are set at construction. The live prefix, coordinates,
upstream status and tolerances can change on each submission.

The length-weighted fourth moment of the shell's edge directions sets a common orthogonal
frame for the shell and holes. The operation fits lines through the weighted midpoints of
consecutive edges on each axis and intersects those lines to form corners. It scales each
ring around its candidate vertex mean to recover the original signed area. It checks the
rounded float32 result against directed edge angle, vertex displacement, unchanged winding,
per-ring and net footprint area, and simple boundaries with strictly contained, disjoint
holes. The angle check uses a conservative sine bound. The area check includes float32
error bounds for the ring fan sums and their combination. Small tolerances can leave too
little room for the rounding bound and select the original.

The operation keeps the original coordinate words for the entire footprint when a check
fails, including self-intersections, collapsed holes and excessive vertex movement. It
also keeps footprints that already share an orthogonal frame within float32 comparison
precision, those with an ambiguous dominant orientation, and those with more than 64
stored vertices including holes and closure rows. Fitting requires nonzero coordinate
magnitudes in [2⁻³², 2³⁰] and rounded edge directions within approximately 0.001 radians
of their fitted axis. A zero tolerance or invalid packed settings selects the original.
Each building is fitted independently. Shared walls between buildings can move independently.

The position view has the same capacity as the input. Position and `regularized` writes
cover only the live prefix. A `regularized` word is one when the footprint's coordinate
words changed. Writable buffers must be separate from all supplied input buffers, including
the simplifier's required counts and approximation word.

Each writable status field occupies one `uint32` row. `complete` certifies a usable live
layout with upstream `complete = 1`, `overflow = 0` and zero `inputIncomplete` when supplied.
A simplifier fallback carrying that final certificate remains eligible for fitting.
Candidate overflow and iteration diagnostics describe the simplification attempt. An incomplete
upstream result with usable ranges passes its live prefix through and sets `inputIncomplete`.
Malformed live counts or offsets withhold the entire prefix and publish zero live counts.
The resident `polygons.status` port aliases `requiredCount`, `requiredRingCount` and
`requiredVertexCount` to the corresponding published counts. This stage performs no capacity
truncation and writes zero `overflow`. `approximation` reports whether any footprint changed.

{/* lens:GPUFootprintRegularization */}

{/* parameters: GPUFootprintRegularization generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUFootprintRegularization` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUFootprintRegularization`.

- Packer: `getGPUFootprintRegularizationParameterValues({
  angleTolerance,
  maximumDisplacement,
  areaTolerance = 0.001
})`, writes `GPU_FOOTPRINT_REGULARIZATION_PARAMETER_LENGTH` (3) `float32` values.

Parameter-buffer settings packed by `getGPUFootprintRegularizationParameterValues({
  angleTolerance,
  maximumDisplacement,
  areaTolerance = 0.001
})`:

| Field | Type | Description |
|---|---|---|
| `angleTolerance` | `number` | Maximum change in a directed edge's angle in radians, in [0, pi/4]. |
| `maximumDisplacement` | `number` | Maximum vertex movement in planar coordinate units, in [0, 2^31]. |
| `areaTolerance` (optional) | `number` | Relative area change in [0, 1] for every ring and the filled footprint. Defaults to 0.001. |

{/* /parameters */}

## GPUPointCloudSection

Import `GPUPointCloudSection` from `@luma-contributors/analysis/gpu-spatial-analysis` and add it to a caller-owned command graph with `graph.add(producer)`.
Supply packed `float32x3` point positions and the packed `float32x2` vertices of one
polyline in the same local planar frame. The optional aligned `uint32` mask admits nonzero
rows. Write `[halfWidth]` with `getGPUPointCloudSectionParameterValues` into a caller-owned
float32 `GPUParameterBuffer` and pass its graph view as `parameters`. Input contents can
change on replay. View identities and lengths, mask presence, output and candidate capacities,
and spatial context are fixed at construction.

Each point is tested in XY against the nearest finite segment. For a segment from A to B,
the foot is `A + t × (B − A)`, where `t = clamp(dot(P − A, B − A) / dot(B − A, B − A), 0, 1)`.
The slab admits distances up to and including `halfWidth`, with round end caps and rounded
outer bends. Chainage adds `t` times the leg length to the cumulative length at A. Equal
distances prefer the earliest segment. Close candidates use exact squared-distance fractions
from the original XY coordinates to resolve their order.

A repeated vertex forms a zero-length segment with its start as the foot and zero signed
offset. For a nonzero leg, offset magnitude is the horizontal distance to the clamped foot.
The directed segment determines its sign from the original XY coordinates. Left is positive,
right is negative, and collinear extensions have zero signed offset. Chainage and offset use
native Euclidean units and are rounded to float32. Elevation is copied from Z in its original
units and datum.

Allocate the four output columns at the same capacity, with separate one-row `uint32` views
for `output.validity` and each status field. Use distinct destination buffers disjoint from the inputs. The live
prefix `[0, status.count)` is in ascending input row order, with zero-based source rows in
`output.ids`. `requiredCount` is the number of rows found before output truncation.
`overflow` flags output truncation. With `candidateOverflow = 1`, `requiredCount` is only a
lower bound and a returned row may have a second-best foot. Increase `candidateCapacity` for
candidate loss and the output column capacity for output truncation. `complete = 1` certifies
a valid frame with no candidate or output loss. An unusable alignment or half-width sets
`output.validity = 0` and produces an empty section. Masked rows, nonfinite XYZ and point XY outside
the supported range are excluded.

Limits are 0–1,048,576 points and output rows, 2–4096 alignment vertices, and 1–8,388,608
bounding-box candidates. XY must be within ±2^40 and `halfWidth` must be in [0, 2^62].
A nonzero alignment leg needs at least one component step of at least 2^-63 for a normal
squared leg length in the chainage prefix. Use a local origin and a scale where meaningful
lengths resolve in float32. Device storage-binding and allocation limits also apply.

The bent-alignment fixture uses hand-derived PDAL crop rows and a host projection. It treats
the section's inclusive circular boundary separately because the PDAL circle predicate is
strict. Independent PDAL capture and computation lens coverage are pending.

{/* lens:GPUPointCloudSection */}

{/* parameters: GPUPointCloudSection generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUPointCloudSection` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUPointCloudSection`.

- Packer: `getGPUPointCloudSectionParameterValues(settings)`, writes `GPU_POINT_CLOUD_SECTION_PARAMETER_LENGTH` (1) `float32` values.

Parameter-buffer settings packed by `getGPUPointCloudSectionParameterValues`:

| Field | Type | Description |
|---|---|---|
| `halfWidth` | `number` | Inclusive horizontal distance from the finite alignment, in native position units. |

{/* /parameters */}

## `GPUTileFeatureMerge`

{/* lens:GPUTileFeatureMerge */}

Use `TileFeatureMergePlan` to normalize decoded Polygon and MultiPolygon features and their
declared tile cores into one planar frame. The plan removes tile-buffer geometry by clipping to
the normalized cores and groups retained fragments by stable provider, layer and feature ID.
`GPUTileFeatureMerge` dissolves one group with the planar overlay's even-odd fill rule. The caller
selects and loads the tiles, handles missing tile responses, and supplies valid XY polygon rings
and compatible core bounds.

### Decoded tiles and identity

Pass a decoded feature array or GeoJSON table as `tiles[].data`. For loader-local output from
`MVTSource` or `PMTilesSource`, supply the full MVT options bag
`{mvt: {shape: 'geojson-table', coordinates: 'local', layerProperty: 'layerName'}}` in
`core.loadOptions`. Use `coordinates: 'planar'` on the plan tile, its actual local core bounds,
and an axis-aligned scale and translation into the common planar frame. A negative scale can
convert downward tile Y. For decoded longitude/latitude, use `coordinates: 'wgs84'` and degree
core bounds at most 360 degrees wide, with latitudes strictly between −90 and 90 degrees.
Longitudes must be consistently unwrapped across the batch. Supply each tile's correct
`tileIndex` when overriding the loader options for a WGS84 decode. The plan projects to Web
Mercator metres before planar clipping. The optional transform maps projected features and
cores to the common frame, for example relative to a nearby origin. Declare that normalized
frame in `spatialContext`.

Scope a provider key to one comparable dataset and revision. The layer property defaults to
`layerName`. Set a tile's `featureIdIsStable: true` only if its provider guarantees top-level ID
stability across tiles in the layer. Alternatively, select a guaranteed stable property with
`featureIdProperty` on the plan. That property takes precedence over the top-level ID. Supported
IDs are nonblank strings and safe integers. Pass exact decimal strings for uint64 IDs beyond
JavaScript's safe integer range. Missing layers or IDs and untrusted top-level IDs give each
admitted fragment its own group with null identity. The group records the original feature row
within each tile, including admitted coincident duplicates. Non-area features and features
without a retained clipped shell are omitted.

### Construction and materialization

Supply the plan, a zero-based `groupIndex`, the overlay's intersection and noded-segment
`capacity`, and caller-owned `output` views. The output contains packed float32 XY polygon
geometry, selected boundary segments and scalar overlay status. The polygon offset views
share one ring capacity and each status view is exactly one uint32 row. Optional
`featureSources` reports representative overlay boundary ownership. Use the plan and
materialized `features` sidecar for group-wide lineage.

```ts
import type {GPUCommandGraph} from '@luma.gl/graph/api';
import {
  GPUTileFeatureMerge,
  materializeTileFeatureMerge,
  type GPUTileFeatureMergeProps,
  type MaterializeTileFeatureMergeOptions
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {
  prepareGeoArrowGeometryPort,
  TileFeatureMergePlan,
  type TileFeatureMergePlanProps
} from '@luma-contributors/analysis/geospatial-analysis';

declare const graph: GPUCommandGraph;
declare const tiles: TileFeatureMergePlanProps['tiles'];
declare const spatialContext: TileFeatureMergePlanProps['spatialContext'];
declare const allocateOverlayOutput: (
  groupIndex: number
) => Pick<GPUTileFeatureMergeProps, 'capacity' | 'output'>;
declare const submit: (graph: GPUCommandGraph) => Promise<void>;
declare const resolveBuffer: MaterializeTileFeatureMergeOptions['resolveBuffer'];

const plan = new TileFeatureMergePlan({tiles, spatialContext, vertexTolerance: 1 / 16});
const merges = plan.groups.map((_, groupIndex) => {
  const merge = new GPUTileFeatureMerge(graph, {
    plan, groupIndex, ...allocateOverlayOutput(groupIndex)
  });
  graph.add(merge);
  return merge;
});
await submit(graph);
const merged = await materializeTileFeatureMerge(plan, {merges, resolveBuffer});
if (merged.status.complete === 1) {
  const sourceIds = Uint32Array.from(merged.features, feature => feature.groupIndex);
  const reference = prepareGeoArrowGeometryPort(merged.table, {sourceIds});
  // Use merged.spatialContext for the reference and keep merged.features for lineage.
}
```

Pass one submitted producer per planned group. Resolve every output destination to its
actual physical buffer for that submission, and keep all output ranges disjoint and live
through the read. The caller retires compiled graphs before destroying merge instances
and output buffers. The producer owns its immutable input uploads.

Raw overlay counts are polygon counts within each group. Explicit materialization assembles
all parts and holes into one native GeoArrow MultiPolygon row per nonempty group with complete
overlay geometry, in first-admitted identity order. The row-aligned `features` sidecar includes
the group index, identity and source rows. `status.count` counts emitted rows. Either overlay
overflow flag withholds the group's geometry while retaining its flags. The plan remains
available for lineage on withheld groups. `status.unresolvedCount` includes each admitted
unkeyed fragment, even if its group collapses on the snap grid or is withheld.

### Limits and completeness

- One plan accepts up to 4,096 tiles, 16,384 decoded features, 262,144 decoded ring positions
  and 262,144 positions after clipping. Each group inherits the overlay's noding, device and
  caller-owned destination limits. Its command-node estimate counts face-labelling and
  ring-assembly pointer jumps and reserves 8,192 nodes for other overlay stages. Schedule many
  groups in bounded graph batches.
- `vertexTolerance` is a power-of-two snap cell between 2⁻¹⁰⁰ and 2⁷⁰ in normalized units.
  Clipped normalized coordinates must be within 2²¹ cells of zero on each axis. Buffered
  normalized coordinates and core bounds must be within 2²⁴ cells of zero.
- Clipped coordinates round half-up in binary64 before float32 upload. The grid can move
  vertices or collapse narrow features. Overlay snap rounding can reroute an oblique edge
  through an off-segment hot pixel, including an uncut ring with on-grid vertices. The plan
  flags snap movement or any unverified oblique edge as `approximation`.
- `status.complete` is zero when `overflow`, `candidateOverflow`, `approximation` or
  `unresolvedCount` is nonzero. A complete result covers the supplied cores under the declared
  grid policy. Exact oblique seam reconstruction and general identity inference remain open.
