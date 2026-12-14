# Raster, terrain and geometry expansion

These experimental command-graph contributors keep inputs and results on the GPU. They add
bounded analytical operations and explicit completeness evidence. They have small independent
reference fixtures; they do not yet establish a speed advantage or large-domain production parity.
All outputs are caller-owned, packed graph views. Input/output buffers must be distinct.
Constructors reject views whose element formats disagree with their named ports, including
status leaves. A buffer band's values must match its declared float32, sint32 or uint32
format; validity is uint32. `makeGPURasterBand` applies the same scalar/validity checks before
borrowing a grid-sized prefix, preserving byte offsets and exact-sized view identities.
Required named ports fail at construction when omitted; optional status words remain optional.
Fractional coverage status accessors are captured once and validated like ordinary fields.
Fractional zonal `quantity` accepts only `'extensive'`, `'density'` or `'intensive'`. Import
raster contributors from `@luma-contributors/analysis/raster-analysis`, terrain contributors from
`@luma-contributors/analysis/gpu-terrain`, and hull/mesh contributors from
`@luma-contributors/analysis/gpu-spatial-analysis`.

`GPURasterRankFilter`, `GPURasterFillNoData` and `GPURasterReprojection` accept the published
`GPURasterBand`: either packed buffer storage or a selected channel of a single-mip, single-layer
2D `r32float`/`rgba32float`, `r32uint`/`rgba32uint`, or `r32sint`/`rgba32sint` texture matching
the band's scalar format. Texture extents must equal the input grid (the source grid for
reprojection). Channels are zero-based; single-channel textures require channel zero. Texture
handles must include `Texture.SAMPLE` usage; `Texture.COPY_DST` alone is insufficient. Supplied
`input.scale` and `input.offset` must remain finite when converted to float32.
The published `GPURasterTextureToBuffer` adds one graph conversion pass, compares nodata in the
raw selected channel, combines it with the band's optional `validity` mask, and applies scale
and offset once. These continuous-value operators produce calibrated float32 values and uint32
validity; integer category/label operators retain their separate exact-integer input contracts.
Texture shape, format, channel and mask are validated at construction; graph ownership is checked
before any conversion scratch or nodes are created. Updating texture contents or mask flags and
resubmitting the compiled graph recomputes the result.
Input band metadata and its storage descriptor are captured at construction, including channel,
calibration, nodata and view/mask identities. Declared fields are read by property access, including
inherited and non-enumerable values on both the band and its storage descriptor. Mutating the caller's
descriptors does not change the measurement read by a wired graph; update the captured GPU contents
or rebuild the contributor.

Rank filtering and nodata fill can read packed float32 values and a uint32 validity mask directly
when `scale`, `offset` and `noDataValue` are all absent. Each read checks the live mask and
excludes NaN and infinities. Supplying calibration or a nodata sentinel keeps the conversion pass.
The surface-preparation recipe validates the texture, target graph and caller-provided output
boundary, including each supplied view's format, packing and exact row count, before allocating
default outputs. A rejected texture or invalid output can be corrected and retried on the same
graph with the same recipe ID.

## Choose a task

- [Morphology and surface preparation](#morphology-and-surface-preparation): fill missing values,
  filter, reconstruct, fill holes, thin or measure medial disks (C05, C06, C22, C26).
- [Costs and travel](#costs-and-travel): directed walking cost (C21).
- [Hydrology](#hydrology): drainage distances/networks and watershed partitions (C07, C08, C25).
- [Geometry and coverage](#geometry-and-coverage): fractional quantities, outlines and constrained
  triangulation (C04, C10, C24). [Reprojection](#gpurasterreprojection) covers C23.

## Operations and contracts

For `n` usable samples, the zero-based rank is `Math.min(Math.floor(q * n), n - 1)` using
the supplied JavaScript quantile. A value just below 0.5 still selects the lower middle sample
in a four-sample window even if it rounds to 0.5 in float32.

The rank filter's optional `output.changed` is one where a valid result differs from its
calibrated input center, zero for an unchanged or invalid center. Omitting it still computes
the same `output.values` and `output.validity`.
Skeleton `output.status.iterationCount`, when supplied, counts whole thinning rounds, including
the round that confirms no deletion. An isolated center reports one; a solid 3 by 3 block that
thins to its center reports two. Omitting this diagnostic does not change the skeleton.
The required nodata-fill `status` object may be empty when `invalidCount` is not needed.
Focal-pair count and status outputs accompany any nonempty subset of float metrics: requesting
only covariance, correlation, slope, intercept, R-squared or residual sum of squares uses the
same paired windows and normalization as requesting every metric. Scalar-ridge strength and
walking-cost iteration/invalid-count diagnostics can likewise be omitted without changing their
required results.

| Proposal | Public API | Contract and current boundary |
| --- | --- | --- |
| C04 | `GPURasterFractionalCoverage`, `GPURasterFractionalZonalStatistics` | Triangulates polygons including holes, clips every triangle to affine raster cells, and emits compact `(zoneId, cellId, fraction)` tuples. Overlapping features retain separate tuples. Coverage candidates are explicitly capped at 4,194,304 zone/cell pairs; positive pairs are compacted in parallel (flag, scan, scatter) in zone-major, cell-ascending order. Weighted aggregation distinguishes extensive cell totals from density/intensive area integrals. |
| C05 | `GPURasterFillNoData` | Searches original valid donors within 1–256 pixels. Choose `nearest`, `inverse-distance` for all donors, or `gdal-four-quadrant` for quadrant selection without smoothing. Preserves observed calibrated values and returns the filled mask, validity and optional remaining invalid count in `status.invalidCount`. |
| C06 | `GPURasterRankFilter` | Square footprints with radius 0–8. Quantile selects `min(floor(q*n),n-1)` (upper middle for an even median). Clamp or nodata borders. Missing neighbors propagate by default or can be ignored. Invalid centers stay invalid. |
| C07 | `GPUTerrainFlowDistance` | D8 paths stop at streams or terminal cells. Defaults to planar affine distance; explicit nonnegative transition costs support other units. Cycles, unresolved directions/stream masks, numerical overflow and budget exhaustion remain unresolved. |
| C08 | `GPUTerrainStreamNetwork` | Compact polylines between headwaters, junctions and outlets, with source/target raster cell IDs, vertex offsets, affine cell-center positions and lengths. Valid D8 stream paths only. Reach order is source-cell order. Stream order can be gathered from the source-cell IDs. |
| C10 | [`GPUConcaveHull`, `GPUGroupConcaveHull`](../gpu-spatial-analysis/operators-geometry.md#hull-construction) | Alpha-complex area hulls retain Delaunay triangles by maximum circumradius. Directed boundary edges preserve holes and disconnected components. This is radius-based alpha geometry, not GEOS ratio-based concave hull. Collinear/isolated points emit no area. |
| C21 | `GPURasterWalkingCost` | Directed eight-neighbor movement from elevation and friction. Tobler time or explicitly supplied GRASS-style energy coefficients; nonnegative finite edges only. Whole-grid Jacobi rounds are gated on the GPU and stop once a round changes nothing; the current costs are always published and `status.converged` tells whether they are final. Required `parameters` (packed by `getGPURasterWalkingCostParameterValues`, 16 float32 values) carry the affine, row edges, `frictionWeight` and GRASS coefficients per frame, so a changed georeference does not recompile. Optional `cellSizeMode` (`'uniform'` default, `'web-mercator'`, `'geographic'`) converts steps and slopes to WGS84 ground meters per row. |
| C22 | `GPURasterReconstruction`, `GPURasterFillHoles` | Grayscale geodesic dilation/erosion under a mask. Hole filling reconstructs background from the boundary. `connectivity` is 4 or 8. Reconstruction defaults to 8 (the 3 x 3 square, the default footprint of `skimage.morphology.reconstruction` and of the published `GPURasterDilation`). It defaulted to 4 before 2026-11-10. Hole filling defaults to a 4-connected background (the rule of `scipy.ndimage.binary_fill_holes`). The current values are always published. `status.converged = 0` marks an unfinished run, whose hole mask reports unreached background as holes. `status.iterationCount` includes the verification pass. Fill holes keeps its border flood because published connected-component labeling in luma.gl 10.0.0 clears all labels on exhaustion. |
| C23 | `GPURasterReprojection` | Generates destination centers, applies an explicit inverse `CompiledProjection`, inverts a nonsingular source affine and samples with nearest, bilinear, Keys cubic or Lanczos-3. Supports rotated grids. One caller-selected source tile; no tile fetching. Same-CRS composition is computed on the host in float64; explicit projections use local float32 or double-single coordinates, subtracting the split source origin before tile-relative float32 sampling. Grids in the same CRS are differenced at their origins in float64, so large projected origins (UTM northings) keep sub-cell accuracy; with an inverse projection, keep `destinationGrid` in a local frame and set the projection's `destinationOrigin` near the source grid origin. |
| C24 | [`GPUConstrainedDelaunayTriangulation`](../gpu-spatial-analysis/operators-geometry.md#constrained-delaunay-triangulation) | Existing shell/hole triangulation followed by bounded constrained Lawson flips. Boundary edges remain fixed. Per-polygon triangulation validity and Delaunay convergence are separate; exhaustion retains a valid initial/refined mesh with `output.status.converged=0`. |
| C25 | `GPURasterWatershedSegmentation` | Default `'fifo'` and opt-in `'scikit-image'` are marker-controlled priority floods for GPU grids of up to 16,384 cells. `'minimum-spanning-forest'` uses parallel rooted Boruvka contraction with linear scratch and device-sized domains. All three support four- or eight-neighbor connectivity and fixed markers. See [Watershed methods](#watershed-methods) for the plateau rules and parity limits. |
| C26 | `GPURasterSkeleton`, `GPURasterMedialAxis` | Zhang–Suen thinning is separate from maximal Euclidean disk centers. The thinning is the 1984 algorithm unchanged, so an isolated 2 x 2 block is deleted completely and two-pixel-thick strokes can vanish. Medial axis uses an exact distance transform and an integer lattice-step containment test, with linear storage and dimensions up to 32,768 subject to device storage limits. Exterior pixels are background; radii remain in pixel units. Even-width plateaus can retain multiple centers. |

## Hydrology

See also [drainage outputs](#drainage-outputs).

### Watershed methods

Use `GPURasterWatershedSegmentation` for a direct GPU contributor.
`CPURasterWatershedSegmentationOperation` and `GPURasterWatershedSegmentationOperation`
expose the same methods through named graph values and report whether the segmented result converged.

For marked tile cores, use
[`GPURasterWatershedSeamEvidence`](./raster-patches.md#gpurasterwatershedseamevidence) to attach
caller-supplied global marker identities for seam reconciliation.

The default `method: 'fifo'` and opt-in `method: 'scikit-image'` order pending cells by the
maximum elevation along their flood path, then by discovery age. Both seed the heap in raster
row-major order. FIFO gives successive ages to the seeds. The scikit-image method gives all
seeds age zero and uses strict binary heap comparisons. Marker values are basin IDs. With
eight-connectivity, the scikit-image method visits orthogonal neighbors first and diagonals
second, in row-major order within each group.

On a flat four-cell row with markers `[90, 3, 0, 70]`, FIFO gives `[90, 3, 3, 70]` and the
scikit-image method gives `[90, 3, 70, 70]`. See the pinned
[flood](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/segmentation/_watershed_cy.pyx),
[heap comparator](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/segmentation/heap_watershed.pxi),
and [neighbor order](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/morphology/_util.py).

`method: 'scikit-image'` matches completed `skimage.segmentation.watershed` results in
scikit-image 0.26.0 with explicit markers, standard four- or eight-neighbor connectivity,
`compactness=0`, and `watershed_line=False`. Use the same valid domain and identical
post-calibration elevations in the normal float32 range or zero. Use marker IDs from `1`
through `0xfffffffd` and `0` for unmarked pixels. Mask invalid pixels and reserved marker words
in the reference input. The CPU twin rounds the scikit-image route's calibration multiply and
add separately to nearest-even float32. WGSL can round differently or fuse those operations,
which can change ties. GPU comparisons can flush subnormals to zero. The CPU FIFO and forest
routes retain float64 arithmetic. See [WGSL floating-point evaluation](https://www.w3.org/TR/WGSL/#floating-point-evaluation).

The direct contributor accepts buffer and sampled-texture bands. Buffer bands require exactly
one value and, when supplied, one validity flag per grid cell. The CPU and GPU graph operation
forms use buffer bands, and labels follow the input raster order.

Both GPU priority floods accept up to 16,384 cells. Each runs in one invocation with
O(N log N) heap work and O(N) queue storage. `maximumSteps` is a positive integer that bounds
queue pops and defaults to the grid cell count. The GPU caps pops at that count. A drained
queue sets `status.converged = 1` and `status.iterationLimitReached = 0`, including domains with
no seeds. Exhaustion with pending work sets `status.converged = 0` and
`status.iterationLimitReached = 1`, preserves marker IDs, and assigns `0xfffffffe` to usable
non-marker cells. Invalid cells, reserved marker barriers and unseeded components in completed
floods have label zero.

For larger domains, select `method: 'minimum-spanning-forest'`. Grid edges are ordered by
maximum endpoint elevation, then by canonical edge ID: four times the row-major source cell plus
the direction index (right, down-left, down, down-right). Four-connectivity omits diagonal edges.
Signed zero elevations compare equally. Parallel contraction keeps each marker fixed and excludes
invalid pixels and reserved marker words. Unseeded connected components retain label zero.
The static edge order can give plateaus different basin assignments from either priority flood.

The forest method accepts `maximumIterations` from 1 through 32 on the GPU, defaulting to
`ceil(log2(width * height)) + 1`. It requires fewer than 2^30 cells and scratch buffers that fit
the device's storage binding limits. `maximumSteps` applies only to the priority floods.
`maximumIterations` applies only to the forest. Independent tiles produce independent basin
ownership.

The CPU function and CPU/GPU operation forms honor explicit queue-pop and contraction budgets.
A forest run with contractions pending publishes the same exhaustion flags and unresolved
labels as a priority flood with work pending. For elevations `[5, 0, 0]` and markers `[7, 0, 0]`,
one forest round joins cells 1 and 2 and leaves their component unseeded. Two rounds finish
with labels `[7, 7, 7]`. Without an explicit CPU forest budget, the complete Kruskal solution
retains its existing tie order. The direct and graph operation forms accept `converged` and
optional `iterationLimitReached` as the writable status fields.

CPU and GPU watershed operations capture these budgets at construction; changing the original
props object later does not change the operation's budget.
They also capture each band's raw nodata, calibration and logical port names, and every output
name, including inherited and non-enumerable properties. A raw nodata barrier therefore remains
a barrier through either operation form; later nested metadata or output-name edits do not change
the declared operation. Direct GPU contributors capture their budgets, band metadata, storage
and output descriptors too. Both operation forms and the direct contributor copy grid dimensions
and affine coordinates before validation; later caller edits cannot resize a validated raster.
GPU views retain their identities and their contents can still change between runs.
The direct watershed and walking constructors require `output.status.converged` and validate
all captured status views, including inherited properties: each must hold a `uint32` word and
must not overlap raster outputs or inputs. Missing or malformed convergence ports are rejected
at construction, before command nodes are generated.
Both CPU and GPU operation forms require non-empty logical output names. Every raster and
status output must have its own name, distinct from all inputs; optional status names may be
omitted but cannot be empty. Validation precedes keyed declarations so a convergence word cannot
silently replace a raster vector with the same name.
CPU forest relabeling compresses shared parent paths, so a long flat row resolves roots once
instead of repeatedly walking the full chain for each cell.

### Drainage outputs

`GPUTerrainFlowDistance` returns dense `distance`, `validity`, and `terminalCells`.
`0xffffffff` is invalid; `0xfffffffe` is unresolved. `maximumSteps` defaults to the cell count.
A resolved stream cell has distance zero. If no streams are supplied, outlets/pits stop the path.
Distances use the full affine's planar lengths; geographic and Mercator physical corrections are
not implicit.

`GPUTerrainStreamNetwork` takes `flowDirections`, `streams` and the same grid. Allocate
`sourceCells`, `targetCells`, `lengths` to a reach capacity, `vertexOffsets` to capacity plus one,
and `positions` to a separate vertex capacity. It returns scalar reach/vertex counts, `status.overflow` and
unresolved-cell count. Junction cells appear in every incident polyline. Isolated stream cells have
no line reach. Cycles and paths crossing unknown directions or stream status are omitted with
unresolved evidence. Cross-tile drainage and branching D-infinity/MFD are not implied.

## Morphology and surface preparation

See [preparing continuous surfaces](#preparing-continuous-surfaces) for a fill example.

### `GPURasterSuperpixels`

Add `new GPURasterSuperpixels({grid, bands, seedSpacing, parameters, output})` to a GPU command
graph. Supply one to four packed float32 feature bands on a single grid of at most 4,194,304
cells, subject to device storage and dispatch limits. Use identity band calibration and supply
features in their intended distance units. The contributor consumes the features as supplied,
without resampling, normalization or RGB-to-Lab conversion. A cell participates when every band
has a usable value. Optional uint32 band validity, raw nodata, nonfinite values and magnitudes
above 2^50 can exclude cells. Outputs use row-major source order, and the source affine places
the result. Spatial distance uses column and row indices in pixel units.

Allocate a float32 `GPUParameterBuffer` with `GPU_RASTER_SUPERPIXELS_PARAMETER_LENGTH` words.
Write `getGPURasterSuperpixelsParameterValues({compactness, noDataValues})` and pass the imported
view as `parameters`. The nine words hold compactness followed by four `[hasNoData, noDataValue]`
pairs in band order. Use the packed sentinels and leave `bands[].noDataValue` unset. An undefined
or NaN sentinel disables that band's raw comparison. Compactness accepts zero or a positive
float32 in [2^-58, 2^50]. The squared distance adds squared Euclidean feature distance to
`(compactness / seedSpacing)^2` times squared pixel-index distance. Feature, validity and parameter
contents can change on replay. Grid and view layouts, spacing, connectivity and budgets are fixed
at construction.

`seedSpacing` is an integer from 1 to 32. Seeds start at offset `floor(seedSpacing / 2)` on both
axes in tiles anchored at row and column zero. Ragged tiles clamp the offset to their last cell.
The seed feature vector comes from that cell and starts at zero when the cell is missing. Each
cell searches its home tile and adjacent tiles. Equal distances select the lowest row-major seed
ID. Centroids take the arithmetic mean of assigned positions and features. The feature reduction
uses fixed-order float32 sums of deviations from the first assigned cell to preserve constant
bands. Near ties can differ across backends or from a float64 reference. Empty clusters keep their
previous centroids. Clustering stabilizes when an assignment round leaves every label unchanged.

With `connectivity: 4` (default), each four-connected equal-seed group receives its minimum
row-major cell index. With `connectivity: 'none'`, valid cells retain their zero-based seed IDs,
which can span disconnected groups. Missing cells have label `0xffffffff` and validity zero.
Label zero is valid when validity is one. `maximumIterations` defaults to 10, and
`maximumConnectivityIterations` defaults to 32 and applies only with `connectivity: 4`. Each
budget accepts integers from 1 to 64.

Allocate distinct source-sized uint32 views in `output.labels` and `output.validity` and one-row
uint32 views for each `output.status` field. Co-bound outputs require disjoint aligned bindings.
Output buffers must be disjoint from input buffers.

- `iterationCount` totals the executed clustering and connectivity rounds.
- `converged` and `complete` are one when every selected stage stabilizes.
- `iterationLimitReached` is one if either selected stage exhausts its budget before stabilizing.
  Clustering publishes the last assignments. Connectivity publishes the four-connected groups
  joined so far. Each join uses a real edge between roots from an immutable parent snapshot.
  Pointer doubling resolves the minimum-cell labels after the last join.
- `approximation` is one for the bounded seed-tile search. Invalid runtime compactness skips both
  stages, marks all cells missing and clears all five status words.

The comparison fixture pairs a 6 × 6 grayscale raster in [0, 1] with step 3, zero initial seed
features and connectivity postprocessing disabled. The specs use a versioned scikit-image 0.26.0
fixture and an independent implementation. The hand-derived boundaries are column 1 at compactness
0.25 and column 3 at compactness 2.0. The fixture generator is
`modules/analysis/test/gpu-raster/superpixels/generate-scikit-image-superpixels.py`.

#### Seeded class refinement

Supply both `refinement` and `output.refinement` with `connectivity: 4` (the default).
The views follow the source affine and row-major cell order. Set `refinement.classCount`
to an integer from 1 through 8 and `refinement.maximumIterations` to an integer from 0
through 64 (default 32). Class count, round budget, connectivity and view layouts are
fixed at construction. The contributor reads seed and affinity contents on each submission.

`refinement.seeds` is a source-sized packed `uint32` view. Use zero-based class IDs
less than `classCount` and `0xffffffff` for unseeded cells. Any valid cell in a region
can seed it. A region with a consistent seed class is clamped to that class for the
whole run. Conflicting or out-of-range seeds leave their region unresolved and block
propagation. The contributor ignores seeds in missing cells.

`refinement.weights` is a source-sized packed `float32x2` view. Each cell supplies its
right and down face affinities in that order. A face between valid cells in different
regions has the same affinity in both directions. Both signed zeros disable the face.
Negative and nonfinite affinities on these faces are rejected and counted by the
owning cell. Faces off the grid, within one region or touching missing cells are ignored.

An unseeded region takes the class with the unique strongest path from a clamped seed.
A path starts in a consistently seeded region, and every subsequent region must be
unseeded. Path strength is the smallest affinity along the path. For each class the
contributor keeps the maximum strength across paths, so parallel faces combine by
maximum. Each round offers the minimum of the last committed source strength and
the face affinity, retaining the maximum of all offers and the previous strength.
An unseeded tied region can relay all its class strengths. Comparing the accepted
float32 encodings as unsigned integers preserves exact ties.

Provide three caller-owned, source-sized packed `uint32` views in `output.refinement`.
`classLabels` holds the assigned class or `0xffffffff`, and `validity` is one wherever
a class was assigned, including provisional winners at exhaustion. `diagnostics` uses
`GPU_RASTER_SUPERPIXEL_CLASS_DIAGNOSTICS`, exported from
`@luma-contributors/analysis/raster-analysis`.

| Code | Meaning |
|---|---|
| `missing` (0) | Missing source cell. |
| `classified` (1) | Assigned class. |
| `noSeedPath` (2) | No path from a seed has been found within the executed rounds. |
| `tied` (3) | Multiple classes share the highest positive strength. |
| `conflictingSeeds` (4) | The region has multiple in-range seed classes. |
| `invalidSeed` (5) | The region has an out-of-range seed class. |

Each `output.refinement.status` field uses a one-row packed `uint32` view.

| Field | Meaning |
|---|---|
| `iterationCount` | Propagation rounds executed, including the confirming round when one runs. |
| `converged` | One when a round makes no changes on the current partition. |
| `iterationLimitReached` | One when a usable source reaches the budget without a confirming round. A zero budget publishes seed classifications and reports exhaustion. |
| `complete` | One when the SLIC partition is complete, propagation has converged, and both counts below are zero. |
| `unresolvedCount` | Number of valid regions without an assigned class. |
| `invalidCount` | Number of valid cells with an out-of-range seed or at least one rejected owned face. Each such cell counts once. |

At exhaustion the class outputs describe the last committed round. Refinement can
use a partial connected SLIC partition, with `complete` set to zero. Invalid runtime
compactness yields missing class labels, zero class validity, `missing` diagnostics
and zero refinement status words. The SLIC labels, validity and status are published
in their original views.

The 4,194,304-cell cap and device limits apply. Refinement adds two cell-by-class
`uint32` scratch planes and two two-word-per-cell `uint32` planes. Both diagnostic
reductions reuse one cell-sized flag plane. Use disjoint writable views with disjoint
aligned bindings within each group of co-bound outputs.

{/* lens:GPURasterSuperpixels */}

{/* parameters: GPURasterSuperpixels generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPURasterSuperpixels` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterSuperpixels`.

- Packer: `getGPURasterSuperpixelsParameterValues(parameters)`, writes `GPU_RASTER_SUPERPIXELS_PARAMETER_LENGTH` `float32` values.

Parameter-buffer settings packed by `getGPURasterSuperpixelsParameterValues`:

| Field | Type | Description |
|---|---|---|
| `compactness` | `number` | Spatial weight is (compactness / seedSpacing)^2. Accepts zero or [2^-58, 2^50]. |
| `noDataValues` (optional) | `readonly (number)[]` | Raw nodata sentinels in band order. Missing entries and NaN disable sentinel comparison. |

{/* /parameters */}

### Preparing continuous surfaces

```typescript
import {GPURasterFillNoData} from '@luma-contributors/analysis/raster-analysis';
declare const grid: NonNullable<ConstructorParameters<typeof GPURasterFillNoData>[0]['grid']>;
declare const elevationBand: NonNullable<ConstructorParameters<typeof GPURasterFillNoData>[0]['input']>;
declare const preparedValues: NonNullable<NonNullable<ConstructorParameters<typeof GPURasterFillNoData>[0]['output']>['values']>;
declare const preparedValidity: NonNullable<NonNullable<ConstructorParameters<typeof GPURasterFillNoData>[0]['output']>['validity']>;
declare const filled: NonNullable<NonNullable<ConstructorParameters<typeof GPURasterFillNoData>[0]['output']>['filled']>;
declare const invalidCount: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPURasterFillNoData>[0]['output']>['status']>['invalidCount']>;
const preparation = new GPURasterFillNoData({
  grid,
  input: elevationBand,
  maximumDistance: 8,
  method: 'nearest',
  output: {values: preparedValues, validity: preparedValidity, filled, status: {invalidCount}}
});
graph.add(preparation);
```

### Choose a neighborhood statistic

| Task | Public import entry and class | Radius in source pixels | Missing center and physical edge |
| --- | --- | --- | --- |
| Moving mean, sum, extrema, population standard deviation | `GPUFocalStatistics` from `@luma-contributors/analysis/gpu-spatial-analysis` | Compiled `maximumRadius` (0–64); per-frame `radius` in `getGPUFocalStatisticsParameterValues`, clamped to that cap | Clips the window and skips invalid neighbors; fills a missing center unless per-frame `propagateCenterNoData` is true. |
| Covariance, correlation, regression | `GPURasterFocalPairs` from `@luma-contributors/analysis/raster-analysis` | Compiled `radius` (0–8) | Default clipped jointly valid pairs; compiled `propagateCenterNoData` defaults to false. See [paired focal statistics](./focal-pairs.md#missing-pairs-and-borders). |
| Rank or median | `GPURasterRankFilter` from `@luma-contributors/analysis/raster-analysis` | Compiled `radius` (0–8) | Default clamp at physical edges; a missing center stays invalid even with `noDataPolicy: 'ignore'`. |

For `[1, NaN, 3]` at radius 1, the ordinary moving mean at the center is `(1 + 3) / 2 = 2`
when center propagation is disabled. With response `[2, NaN, 6]`, paired statistics use the two
surviving positions: center sample covariance `4`, slope `2`, paired count `2`. Rank filtering
keeps that center invalid (NaN and validity 0). These policies differ even on the same footprint.

At internal tile boundaries, expand the source by each contributor's advertised `requiredHalo`
(`maximumRadius` for ordinary moving statistics, `radius` for paired statistics and rank).
Execute on the expanded grid and crop back to the core before stitching outputs or accumulating
counts. Physical-edge border policies do not replace the halo at an internal boundary.

Rank filtering accepts `'propagate'` or `'ignore'`. Reprojection accepts `'propagate'` or
`'renormalize'`. Propagation makes a result nodata when a participating sample is missing.
Renormalization redistributes the remaining interpolation weights. Reprojection methods are
`'nearest'` and `'bilinear'`; fill methods are `'nearest'`, `'inverse-distance'` and
`'gdal-four-quadrant'`. Unknown option strings must be rejected rather than selecting a
default; consult the installed method type before copying settings between these operations.

All-donor interpolation never uses a newly filled cell as a donor. A tile requires a halo at least
`maximumDistance` wide to match the full-domain result on its core. Rank filtering requires its
radius as a halo. These contributors do not assemble tiles or suppress halo counts automatically.
Filling nodata and hydrological depression filling remain different operations. The surface
preparation recipe exposes provenance through both stages.

### Exact medial disk containment

`GPURasterMedialAxis` composes the exact banded distance transform with one candidate check per
pixel. Given a nearest background pixel, any disk containing the current pixel's disk must lie on
the ray directly away from that background pixel. The first lattice point along that ray suffices
to decide containment using integer squared distances. This removes both dense all-pairs searches.

Containment follows the mathematical Euclidean-disk definition, correcting previous float32
comparisons at tangent disks. Output radii are correctly rounded float32 values. The grid affine
does not rescale pixel-unit distances. This operation does not perform thinning and does not
promise a one-pixel-wide or topology-preserving skeleton. Storage is linear in cell count, but the
distance-transform scratch still needs to fit device limits; the dimension bound alone is not a
memory or throughput guarantee.

### `GPURasterSkeletonNetwork`

Import from `@luma-contributors/analysis/raster-analysis`. A buffer-backed `uint32` raster band
provides one value per cell. A nonzero sample is foreground when it passes the optional validity
and nodata filters.

Pack the ten float32 words with
`getGPURasterSkeletonNetworkParameterValues({grid, cellSizeMode, spatialContext, localOrigin, minimumSpurLength})`.
Create a `GPUParameterBuffer<'float32'>` from them and pass its imported view as `parameters`.
The raster affine maps area-pixel centres at `column + 0.5, row + 0.5` and point-pixel centres
at `column, row`. Row order follows the affine. The packer subtracts `localOrigin` in float64
before packing the placement. Choose a nearby origin if the float32 placement fails the
quarter-cell precision check. Both node positions and vertices are relative to this origin
in the declared affine frame. Add it back in float64 for coordinates in that frame. If the
frame itself uses relative storage, also add its storage origin for absolute CRS coordinates.

For nodata filtering, use a one-word `GPUParameterBuffer<'uint32'>` initialized with
`getGPURasterSkeletonNetworkUint32ParameterValues(input.noDataValue)` and pass its imported
view as `uint32Parameters`. With this view present, its word is the authoritative sentinel.
The exact `input.noDataValue` metadata, when declared, requires the view and supplies the
initial value for the caller to pack. Zero disables nodata filtering. Repack either parameter
buffer on replay with the same grid dimensions, pixel interpretation, cell size mode, spatial
context, output origin, and port shapes. Call `graph.add(new GPURasterSkeletonNetwork(props))`
before compiling and submitting the graph. Destroy the compiled graph before destroying
application-owned buffers.

`GPURasterSkeleton` performs Zhang–Suen thinning. Its diagonal, border and small-stroke
behaviour carries through to the network. In the result, all eight immediate foreground
neighbours contribute to a cell's degree, including diagonal contacts at right-angle corners.
An endpoint has one neighbour. A junction has at least three. The contributor merges connected
junction cells into one node at their minimum row-major index. A cycle made only of degree-two
cells gets a node at its minimum cell and one closed self-edge. The result retains isolated nodes
and orders nodes by representative index. The smaller attachment arc determines each edge's
orientation and order, using row-major cell and clockwise direction starting north as the key.
Parallel edges and self-edges can occur.

Each edge follows the original cell centres between its attachment cells. A junction's
attachment and representative can be distinct. Edge lengths are attachment-to-attachment
costs for the contracted graph, which assigns zero travel cost inside a junction cluster.
The `uniform` mode sums affine step lengths, including shear and rotation. The `web-mercator`
(EPSG:3857) and `geographic` (WGS84 longitude/latitude degrees) modes use WGS84 scale at each
step midpoint. Geographic cell centres must be within latitude ±90°. These two modes require an
axis-aligned affine, publish approximate ground metres and set `output.status.approximation`.
Any supplied ground-mode CRS declarations must identify EPSG:3857 for Web Mercator or
EPSG:4326/OGC:CRS84 for geographic longitude/latitude. WKT and PROJJSON declarations need
a compatible top-level authority identifier. An east/north EPSG:3857 frame may declare
an origin-relative northing. The packer restores that origin for metric scaling and keeps
an independent northing parameter so local output placement has no effect on lengths.

A pruning round discards every edge strictly shorter than `minimumSpurLength` with one
degree-one end and another end of degree greater than one. The threshold uses the same units
as the edge lengths. Degree counts self-edges twice. A standalone edge with two degree-one
endpoints stays even below the threshold. Pruning removes nodes that lose their final edge and
retains nodes that were isolated before pruning. Surviving junction nodes keep their identities
even if their degree falls to two. The threshold defaults to zero.
`maximumIterations` defaults to 8 and can be 0 through 64. The final probe reports
whether another removal round would change the result. `maximumThinningIterations`
defaults to 64 and can be 1 through 1,024.

| Output | Format and layout |
| --- | --- |
| `nodes.positions` | `float32x2`, one row per node capacity |
| `edges.endpoints` | `uint32x2`, indices into the published node prefix |
| `edges.polylineOffsets` | `uint32`, edge capacity plus one, starting at zero and ending at the published vertex count |
| `edges.vertices` | `float32x2`, packed polyline vertices, including both attachments |
| `edges.lengths` | `float32`, one attachment-to-attachment cost per edge capacity |
| `edges.sourceFeatureRows` | `uint32`, input row-major cell of the canonical start attachment per edge |
| `edges.endAttachmentCells` | `uint32`, input row-major cell of the canonical end attachment per edge |
| `nodes.status`, `edges.status` | Scalar `uint32` views for `count`, `requiredCount` and `overflow`. Edges also publish `vertexCount` and `requiredVertexCount` |
| `status` | Scalar `uint32` views for `complete`, `converged`, `iterationCount`, `iterationLimitReached` and `approximation` |

The live edge prefix ends before the first edge that would reference an omitted node,
overflow edge capacity or split a polyline at vertex capacity. Required counts describe
the current post-pruning result before truncation. Read the published prefixes and the
terminal offset. If thinning exhausts its budget, the graph describes the current skeleton.
If component labels fail to stabilize, the result is empty. If pruning exhausts its budget,
the current edges are published. Every such case clears `converged` and sets
`iterationLimitReached`. `iterationCount` counts executed pruning rounds, excluding the final
probe. `complete` requires convergence and capacity for the full result.

#### Routing and accessibility

Check `output.status.complete` before building a full-network topology. Read the live
node and edge prefixes. Skip routing when the live node count is zero. For routing on the
contracted graph, group the two directed copies of each undirected edge by source node.
Emit `offsets` with exactly `nodeCount + 1` uint32 rows, `neighbors` with one uint32
target per directed slot, and `weights` with the aligned float32 attachment costs. Each
row's slots occupy `[offsets[node], offsets[node + 1])`. Keep both copies of a self-edge
for undirected degree semantics, or omit it for shortest-path routing with nonnegative
costs. Parallel edges can stay in network CSR. Set optional `nodePositions` from the live
node prefix in the same coordinate frame as downstream queries. Pass the resulting
`GPUNetworkTopology` to `GPUNetworkCostMatrix`. Feed its costs and convergence certificate
to `GPUNetworkAccessibility` as `costs` and `costsComplete`.

For travel measured along the skeleton, preserve each directed edge's entry and exit cells
from `sourceFeatureRows` and `endAttachmentCells`, swapping them for the reverse copy. Recover
junction cells from the same thinned mask (same input filters and thinning budget) and retain
their eight-neighbour links as connector arcs between the attachments. Use the expanded
junction graph for routing when connector costs can change the chosen path. For a fixed
route, insert the connector path between consecutive attachment cells before measuring its
distance. On the unit-grid plus fixture the contracted west-to-east cost is 6. The junction
path `39 → 40 → 41` contributes two more units, so the reconstructed route measures 8.

#### Known limits

The grid is limited to 262,144 cells. Junction and foreground component labelling each have a
64-round budget. Zhang–Suen thinning can erase isolated 2 × 2 blocks and some two-pixel-wide
strokes. The parameter packer and constructor refuse an affine whose conservative upper bound
on a single ground-step component exceeds 2^126. This keeps large divisors within WGSL's float32
division accuracy range. Repacking a per-frame affine applies the same check.

{/* lens:GPURasterSkeletonNetwork */}

{/* parameters: GPURasterSkeletonNetwork generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPURasterSkeletonNetwork` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterSkeletonNetwork`.

- Packer: `getGPURasterSkeletonNetworkParameterValues(options)`, writes the `float32` parameter view.
- Packer: `getGPURasterSkeletonNetworkUint32ParameterValues(noDataValue?)`, writes the `uint32` parameter view.
  - `noDataValue` (`unknown`)

Parameter-buffer settings packed by `getGPURasterSkeletonNetworkParameterValues`:

| Field | Type | Description |
|---|---|---|
| `grid` | `GPURasterMetadata` | - |
| `cellSizeMode` (optional) | `GPURasterCellSizeMode` | - |
| `spatialContext` (optional) | `GPUSpatialContext` | - |
| `localOrigin` (optional) | `readonly [number, number]` | Additional float64 origin subtracted from the affine in its declared frame. Defaults to [0, 0]. |
| `minimumSpurLength` (optional) | `number` | Remove terminal branches shorter than this value. Zero disables pruning. |

{/* /parameters */}

## Prepare and stitch road tiles

### `GPURoadTilePreparation`

Add `GPURoadTilePreparation` from `@luma-contributors/analysis/raster-analysis` to the graph.
Supply resident probability tile cores with half-open `pixelBounds` in a shared overview-level
pixel lattice. Cores at one `grade` must be disjoint. Different grades may overlap and are
prepared independently. The default grade is zero. Each core supplies a packed float32 band with
optional validity, no-data, scale and offset. Supplied calibration values must be finite.
Invalid, missing, nonfinite and out-of-range calibrated samples are missing observations.

Hysteresis propagates strong seeds through valid weak cells with eight-neighbour connectivity.
Within a grade it follows paths across side and corner seams for up to `maximumIterations`
rounds, including chains longer than the morphology halo. Nearby same-grade cores share a
dense window when within the closing dependency distance. Square closing uses a two-pass halo
of twice `closingRadius`, clipped at the dataset edges. Unowned cells are missing, invalid
neighbours are skipped, and missing centres remain missing. Radius zero bypasses closing.

Supply `output.tiles` in input order. Allocate three exact core-sized packed uint32 views per
tile. `hysteresis` is the pre-closing mask, `values` is the closed mask, and `validity` is
their shared observation validity. Keep each tile's validity in a separate physical buffer
from its masks. Use one graph import handle for distinct writable views of a shared buffer.

Allocate one packed uint32 word per `output.status` field. `validity` certifies the threshold
pair, `converged` reports stabilization across all windows, and `complete` certifies the masks.
`iterationCount` is the maximum executed round count across the windows, including a fixed-point
verification round when needed. On exhaustion, `iterationLimitReached` is set and `complete` is
cleared. Closing uses all seeds and weak cells reached so far. An invalid threshold pair clears
both masks and the validity, completion, convergence and limit flags. Observation validity is
still available. Probability, source validity and threshold contents may change on replay.

| Setting | Accepted range or required capacity |
| --- | --- |
| Cores | 1 to 64, counting grades separately. |
| Dense window area | At most 262,144 cells summed across all padded windows, including holes and separate grades. |
| Overview grid cell count | 1 to 4,294,967,295. |
| `grade` | 0 to 4,294,967,294, default 0. |
| `thresholds` | Two float32 words with `0 <= lowThreshold <= highThreshold <= 1`, both inclusive. |
| `closingRadius` | 0 to 8 pixels, default 1. |
| `maximumIterations` | 1 to 1,024 propagation rounds per window, default 64. |

WebGPU requires at least seven storage buffers per shader stage and 8 × 8 workgroup support.
Aggregate graph command, device dispatch and binding limits apply. Larger dense windows need
a different tile reconciliation strategy.

### `GPURoadEndpointStitching`

Import from `@luma-contributors/analysis/raster-analysis`. Give each halo-free tile half-open
global pixel bounds and the `outputs` from `addRoadExtractionRecipe` as its `network`. Use
one affine lattice, pixel interpretation, spatial context, local origin and distance mode across
all tiles. The tile-wide `grade` defaults to zero and accepts integers through 4,294,967,294.
Tile bounds within one grade must be disjoint. Bounds on different grades can overlap at the
same global cells. Supply separate extractions for different grades.

A touching same-grade component is retraced when every tile supplies `stitchingMask` and the
component has no explicit attachment maps. Cells retain their global indices. The joined mask
is thinned and its edges and junctions traced again, including branches into the interiors of
local edges and across corner seams. The retrace contracts junction cells and excludes travel
inside those junctions from edge lengths. Zhang–Suen thinning can erase isolated 2 × 2 blocks
and some two-pixel strokes. A single-tile invocation preserves the original CSR words.

For direct links, supply a packed `uint32` `attachmentNodes` view with one value per tile cell.
At the border, each value is a live tile-local node row or `0xffffffff` for no attachment.
Interior values are ignored. An explicit map selects direct linking throughout its touching
same-grade component. Direct linking retains the local edges and adds one affine step per
linked eight-neighbour border-cell pair. If either side of a direct seam lacks a map, the
stitcher uses the available local skeleton attachment IDs and sets `complete = 0`.

Call `getGPURoadEndpointStitchingCapacity(grid, tiles)` before allocating the output views.
Use `nodeCapacity` rows for `topology.nodePositions`, `nodeCapacity + 1` for
`topology.offsets`, and `2 * edgeCapacity` for both `topology.neighbors` and `topology.weights`.
Supply one-row `uint32` views for `nodes.status.count`, `pieces.status.count` and all
`status` fields. Pack the global affine and spur length into `parameters`. Add the contributor
with `graph.add(stitching)`. Its `outputTopology` can feed `addRoadExtractionCostMatrix`
with the live node count and build status.

The node count and `status.count` delimit the live CSR prefixes. The directed CSR stores both
directions for ordinary edges and one slot for a self-edge. `pieces.status.count` counts live
undirected edges. `complete` accounts for source evidence, capacity and retrace convergence.
`overflow` reports capacity loss. `inputIncomplete` reports incomplete extraction, missing
seam evidence or malformed live input. `converged` and `iterationLimitReached` report the
retrace outcome. `uncertainCount` is zero. Uniform weights use affine units. Geographic and
Web Mercator modes use approximate latitude-scaled ground metres and set `approximation`.
Those modes require axis-aligned affines and ground-step components bounded by 2^126.

| Setting | Accepted range or required capacity |
| --- | --- |
| Tile count | 1 to 64. |
| Total tile cells | Up to 1,048,576, counting each grade's tiles separately. |
| Planned undirected edges | Up to 1,048,576 local, retraced and candidate seam edges. |
| Retracing window | Up to 262,144 cells per component, including gaps in its bounding rectangle. |
| Global grid cell count | 1 to 4,294,967,295. |
| `maximumThinningIterations` | 1 to 1,024 per retraced component, default 64. |
| `maximumIterations` | 0 to 64 spur-pruning rounds per retraced component, default 8. |

WebGPU with at least eight storage bindings per shader stage is required. Shared device
binding, command budget and affine precision limits apply. Tile order determines dense node
order, with a retraced component placed at its earliest input tile. View contents can change
on replay. For bounded cross-tile hysteresis and closing, use
[`GPURoadTilePreparation`](#gpuroadtilepreparation) then
[`addPreparedRoadExtractionRecipe`](./expansion-lenses.md#addpreparedroadextractionrecipe), and pass the latter's
`outputs` as the tile's `network`. Grade inference and travel restrictions require
application work.

## Geometry and coverage

Use a common local frame for coverage geometry and its raster. The versioned parameter packet
retains the absolute Y placement for ground-area calculations:

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {getGPURasterFractionalCoverageParameterValues} from '@luma-contributors/analysis/raster-analysis';
const absoluteGrid: GPURasterMetadata = {
  width: 1, height: 1, affine: [1, 0, 0, 0, 1, 4_600_000], pixelInterpretation: 'area'
};
const localOrigin = [0, 4_600_000] as const;
const originalVertices = new Float64Array([
  0, 4_600_000.25, 1, 4_600_000.25, 1, 4_600_000.75, 0, 4_600_000.75
]);
const localVertices = Float32Array.from(originalVertices, (value, index) => value - localOrigin[index % 2]);
const sharedParameters = getGPURasterFractionalCoverageParameterValues(absoluteGrid, {localOrigin});
const sharedStorage = new GPUParameterBuffer(device, {
  id: 'shared-coverage-area-parameters', format: 'float32', length: 10, values: sharedParameters
});
const sharedView = sharedStorage.importToGraph(graph);
// Upload localVertices as part of the four-level polygon geometry; Y remains .25 and .75.
// Both coverage and area consumers: grid: absoluteGrid, parameters: sharedView.
// Ground-area statistics: cellSizeMode: 'web-mercator' for this meter-coordinate example.
// Destroy sharedStorage after its compiled graph is destroyed.
```


See also [group outlines and recipes](#group-outlines-and-recipes).

### Fractional quantities

`GPURasterFractionalCoverage` accepts `grid` and `zones` using the shared four-level polygon
layout. Allocate `zoneIds`, `cellIds`, and `fractions` with a common tuple capacity, plus scalar
`status.count`, `status.requiredCount`, `status.overflow`, optional `status.candidateOverflow`, and
per-feature `zoneValidity`. A failed polygon triangulation invalidates its feature; that feature
contributes no tuples. On final tuple-capacity overflow, `requiredCount` counts positive tuples:
increase the tuple capacity to that count and rerun. On indexed candidate exhaustion,
`candidateOverflow = 1`, `requiredCount = 0xffffffff`, and `overflow` may remain zero. Increase
the candidate budget and rerun **before interpreting requiredCount as a tuple allocation size**.
The sentinel is not a request for a 0xffffffff-row tuple buffer. Keep the two overflow flags separate.
A vertex whose pixel coordinate is
within `min(1e-5, 4 * 2^-23 * max(|k|, 1))` pixels of a cell boundary is placed on that boundary:
integers for area grids, half-integers for point grids. This removes boundary slivers only when
the inverse-affine error is within that cap. Decimal cells can exceed the cap even with zero
origin: at width 0.3, `[39.3, 39.6]` can leave about 1.53e-5 coverage in column 130 beside the
intended column 131. Every positive sliver occupies a tuple and can exhaust an otherwise exact
tuple capacity; allocate spare tuple capacity, checking candidateOverflow before requiredCount/overflow. Device division can
change these tiny supports. The exact identity
affine `[1, 0, 0, 0, 1, 0]` bypasses snapping, preserving all representable subpixel coordinates.
For other affines, snapping compares displacement from the nearest lattice point and moves a
vertex by at most 1e-5 pixel per axis, independently of pixel index. Clipping uses cell-local
coordinates. The snap cannot
absorb rounding already lost at upload. Subtract a common origin from original binary64 polygon
vertices **before** constructing a Float32Array, and use the same relative origin in coverage
parameters. At northing 4,600,000, absolute `.25`/`.75` offsets round to 0/1 in float32;
subtracting first preserves the half-cell strip. Pack with
`getGPURasterFractionalCoverageParameterValues(absoluteGrid, {localOrigin})` and give the same
ten-word view to clipping and area consumers. Words 0–6 hold
`[relativeOriginX, relativeOriginY, a, b, d, e, determinant]`; word 7 remains ignored legacy
padding, word 8 is the layout discriminator `2`, and word 9 restores absolute Y. Clipping
inverts the actual packed axes, using integer significand products where cancellation would erase
the determinant or a numerator. Normal significands and separate binary exponents keep division
finite when the determinant is subnormal and its reciprocal would overflow. Word 6 remains the separately consumed original-grid area metadata.
The no-options packer returns eight words when it allocates the destination. In a caller-provided
destination it also zeros any present extension words at indices 8 and 9 to clear version-2
metadata. Words at index 10 and above retain their previous values. Repacking either layout moves
the georeference without recompiling when dimensions and pixel interpretation stay fixed.
Public coverage and patch-metrics packets retain the signed physical determinant of the original
affine in word 6. Clipping inverts the packed axes independently. The analysis-core resolver's
coordinate packet instead carries its packed-axes determinant and exposes `affineDeterminant`
separately.
The website coverage runs distinguish pending readback, incomplete polygon coverage and a valid
empty intersection. Pending/incomplete readouts show that state and clear the highlighted support;
only complete coverage may display zero cells and zero area.

`GPURasterFractionalZonalStatistics` consumes those views, a calibrated band, `zoneCount`, and
`quantity`. It returns `totals`, coverage-weighted raw-value `mean`, `coveredArea`, `validArea`,
and `validity`. Extensive cell totals use `value * fraction`; density and intensive integrals use
`value * fraction * cellArea`. Missing values reduce observed area and remain unknown.
Means divide the value/fraction sum by observed fractions. Empty or wholly unobserved zones have
invalid totals/means; covered/observed areas remain available. Incomplete coverage invalidates all
aggregates. The default `cellSizeMode: 'uniform'` uses source-coordinate units squared.
The scalar input can be a packed buffer band or supported sampled-texture band. Raw nodata
and mask are tested before calibration; scale/offset are applied exactly once to continuous
float32 results. Native integer labels require nearest reprojection with identity calibration and
matching `output.labels` (see the checked [reprojection example](#gpurasterreprojection));
bilinear interpolation is continuous and cannot preserve arbitrary uint32 identities.
Scalar, categorical and distribution consumers require `count <= tuple capacity`,
`requiredCount == count`, zero `overflow`, zero optional `candidateOverflow`, and nonzero
zone validity. Prepared-coverage operation ports preserve optional candidateOverflow. Missing
candidate evidence is accepted only when that optional input is not supplied. A clean subsequent
submission restores usable results. Means divide by the actual positive fraction sum, including
normal float32 sums below 1e-30; only zero support uses a safe denominator.
`'geographic'` (longitude/latitude degrees) and `'web-mercator'` (EPSG:3857 meters) use WGS84
ground square meters at each row center, with the same approximation as the fractional categorical
and distribution contributors. Geographic cell area is `abs(a*e-b*d)` times WGS84
longitude and latitude meters-per-degree at the row center. Whole-cell zonal statistics instead
uses an authalic latitude strip with `R = 6371007.180918475 m`; a `.001°` square has
fractional/whole-cell ratios `.995530` at 0° and `1.008584` at 80°. Counts, area sums and
value-times-area totals are distinct measures. Both modes require an axis-aligned grid. Alternatively, supply
positive finite `cellAreas`, exactly one per raster cell, in caller-declared area units; this requires
uniform mode. An invalid explicit area suppresses the affected zone's result (NaN areas and
totals/means, validity zero). `coveredArea` and `validArea` use the selected area units; density
and intensive `totals` have input units times area, while extensive totals retain input units.
Means remain coverage-fraction weighted in input units for every area model.
The default planar determinant is that of `grid.affine`, fixed at compile time, unless
an optional `parameters` view supplies the per-frame georeference. Prefer the shared version-2
view shown above for rebased geometry: geographic/Web Mercator consumers restore absolute Y
from word 9 only when word 8 is `2`; word 7 is always ignored. Update that shared packet when
cell size or absolute latitude changes. Separate local coverage and absolute area views remain
a valid alternative for legacy packets, which carry no absolute-Y extension. For a 1 m² EPSG:3857
cell centered at Y `4,600,000.5`, WGS84 ground area is about `.617505 m²`; using a legacy packet
with rebased Y center `.5` instead gives `.993306 m²`.
Ground-mode row centers follow the origin y, signed row step and versioned absolute Y offset
in `parameters`.
Explicit `cellAreas` override the affine area and must be updated by the caller when needed.
With explicit areas the unused affine determinant need not fit float32. Ground modes also check
the per-frame cross-axis words: a repacked non-axis-aligned affine suppresses all scalar results
(NaN aggregates and validity zero). Each zone's published areas and, when observed, total/mean
must fit finite float32; an unrepresentable aggregate suppresses that zone, preserving usable
zones. Empty or wholly missing zones retain their finite area outputs and validity zero.

{/* parameters: GPURasterFractionalCoverage generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPURasterFractionalCoverage` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterFractionalCoverage`.

- Packer: `getGPURasterFractionalCoverageParameterValues(grid)`, writes `GPU_RASTER_FRACTIONAL_COVERAGE_PARAMETER_LENGTH` (8) `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges
- Packer: `getGPURasterFractionalCoverageParameterValues(grid, options)`, writes `GPU_RASTER_FRACTIONAL_COVERAGE_LOCAL_PARAMETER_LENGTH` (10) `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges

Parameter-buffer settings packed by `getGPURasterFractionalCoverageParameterValues(grid, options)` for `GPURasterFractionalCoverageParameterOptions`:

| Field | Type | Description |
|---|---|---|
| `localOrigin` (optional) | `readonly [number, number]` | Subtract this binary64 world origin from vertices before converting them to float32. |

{/* /parameters */}

### Group outlines and recipes

`GPUGroupConcaveHull` uses one group-aware Delaunay build and preserves original point rows without
readback. Its default fixed layout reserves `T = max(0, 2*pointCount-5)` triangle slots and `3*T`
boundary slots per group. With `layout: 'packed'`, those reservations cover all groups together;
retained triangles and boundary edges form separate compact group-major lists. The four views in
`output.groups` (`triangleOffsets`, `triangleCounts`, `edgeOffsets`, `edgeCounts`) each have one row
per group. Packed `status.count` and `requiredCount` count boundary edges and `overflow` is zero
with the required full reservation. `status.converged` has one row per group; incomplete groups
emit no geometry. Validity marks the used compact prefix, with zero padding. The triangle
reservation is bounded by 715,827,882 rows for uint32 addressing and by device binding sizes.

`addClusterAndOutlineRecipe` accepts `outline: {kind: 'alpha', maximumCircumradius}`. The result's
`outlineType` identifies the selected mode. Alpha geometry lives in `concaveHull`; `areas`,
`perimeters`, and `centroids` describe its retained area. In alpha mode the legacy single-ring
`hullOffsets` and `hullCounts` are empty, because one ring cannot represent holes and disconnected
components. Default convex behavior is unchanged. Empty area has zero area/perimeter and undefined
centroid. Nonconverged groups report invalid measures.

## Costs and travel

### `GPURasterWalkingCost` georeference

Walking cost reads the grid's linear affine terms, its row edges, `frictionWeight` and the GRASS
coefficients from `parameters`, a `GPUParameterBuffer` view written with
`getGPURasterWalkingCostParameterValues(settings, grid)`. Rewriting it between encodings moves the
same compiled graph to a new georeference, cell size or friction weight without recompiling. Only
`model.kind` (Tobler or GRASS) and `cellSizeMode` change the kernels. `cellSizeMode: 'uniform'` (the
default) treats affine units as meters; `'geographic'` (degrees) and `'web-mercator'` (EPSG:3857
meters) scale each step on the WGS84 ellipsoid at the latitude between the two cell centres, so
slopes divide meters of rise by meters of run.

`GPURasterWalkingCost`, `GPURasterWalkingCostOperation`, `CPURasterWalkingCostOperation` and
`computeRasterWalkingCostOnCPU` require perpendicular pixel axes. The absolute normalized dot
product of the axes must be at most `1e-6`. Uniform mode accepts rotated perpendicular grids.
Geographic and Web Mercator modes require columns to run along world x and rows along world y,
with finite packed row edges.

`getGPURasterWalkingCostParameterValues` snapshots the affine and checks it before and after
component-wise float32 packing. Each packed axis must have a finite float32 length and at least
one component with magnitude at least `2^-126`, the smallest normal float32. The packer writes
the same 16 words in every mode. The compiled `cellSizeMode` determines which alignment and
row-edge checks apply to the live words. In uniform mode, the CPU and GPU both compare the
packed angle against the `1e-6` tolerance using exact integer arithmetic.

Against the retained 35-cell fixture from the old kernel, the live parameters gave bit-identical
Tobler costs on the measured Metal adapter. Eight GRASS cells differed by one ULP. The portable
comparison allows four ULPs.

Pack `parameters` for the compiled `model.kind`. Slots 8 to 12 identify the model with all zeros
for Tobler or a negative threshold and finite coefficients for GRASS. Both executors check the
live model and affine on each execution. Invalid words block relaxation and set the optional
`status.invalidCount` to 1. Passable source cells retain zero cost, other passable cells retain
`+Infinity`, and `validity` continues to describe passability. The first unchanged round sets
`converged` to 1 and leaves `iterationLimitReached` at 0. A later execution with valid parameters
clears `invalidCount` and computes costs from the new words.

The GPU preparation pass uses seven storage bindings. One single-invocation dispatch checks the
parameters, caches the result in an extra float32x2 surface row and writes `status.invalidCount`
when supplied. The GPU command-node budget includes this dispatch and allows `maximumIterations`
up to 26,207 with or without the optional diagnostic. The loop can run up to
`maximumIterations + 1` rounds, including the verification round.

The packer requires each GRASS coefficient to remain finite and the threshold to remain finite
and strictly negative after rounding to float32. A rejected setting leaves the destination array
untouched.

{/* parameters: GPURasterWalkingCost generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPURasterWalkingCost` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterWalkingCost`.

- Packer: `getGPURasterWalkingCostParameterValues(settings, grid)`, writes `GPU_RASTER_WALKING_COST_PARAMETER_LENGTH` (16) `float32` values.
  - `grid` (`GPURasterMetadata`): Grid whose georeference is packed. Its width and height must match the compiled one.

Parameter-buffer settings packed by `getGPURasterWalkingCostParameterValues`:

| Field | Type | Description |
|---|---|---|
| `frictionWeight` (optional) | `number` | Coefficient multiplying additive average-friction * ground-distance cost. Default 1. |
| `model` (optional) | `GPURasterWalkingCostModel` | Movement model; only the GRASS coefficients and threshold are packed. Default Tobler. |

{/* /parameters */}

## Reproject rasters

### `GPURasterReprojection`

Nearest interpolation alone does not preserve native integer identity in `output.values`.
Request matching `output.labels` and read it with `output.validity`. This uint32 example
uses identity calibration; sint32 input similarly requires a sint32 labels view:

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPURasterReprojection, makeGPURasterBand, makeGPURasterMetadata} from '@luma-contributors/analysis/raster-analysis';
const grid = makeGPURasterMetadata({width: 2, height: 1});
const inputStorage = new GPUParameterBuffer(device, {
  id: 'warp-input', format: 'uint32', length: 2, values: Uint32Array.of(33554432, 33554433)
});
const labelStorage = new GPUParameterBuffer(device, {id: 'warp-labels', format: 'uint32', length: 2});
const valueStorage = new GPUParameterBuffer(device, {id: 'warp-values', format: 'float32', length: 2});
const validityStorage = new GPUParameterBuffer(device, {id: 'warp-validity', format: 'uint32', length: 2});
const reprojection = new GPURasterReprojection({
  sourceGrid: grid, destinationGrid: grid, method: 'nearest',
  input: makeGPURasterBand(inputStorage.importToGraph(graph), grid, {scale: 1, offset: 0}),
  output: {
    labels: labelStorage.importToGraph(graph), values: valueStorage.importToGraph(graph),
    validity: validityStorage.importToGraph(graph)
  }
});
graph.add(reprojection);
const compiled = await graph.compileAsync();
const encoder = device.createCommandEncoder();
compiled.encode(encoder, {parameters: undefined});
device.submit(encoder.finish());
const labelBytes = await labelStorage.buffer.readAsync();
const validityBytes = await validityStorage.buffer.readAsync();
const valueBytes = await valueStorage.buffer.readAsync();
const labels = new Uint32Array(labelBytes.buffer, labelBytes.byteOffset, 2);
const validity = new Uint32Array(validityBytes.buffer, validityBytes.byteOffset, 2);
const values = new Float32Array(valueBytes.buffer, valueBytes.byteOffset, 2);
for (let row = 0; row < 2; row++) {
  if (validity[row] !== 0) console.log(labels[row], values[row]);
}
// Native labels: [33554432,33554433]; continuous values: [33554432,33554432].
// Invalid rows have unspecified labels; always check validity before using them.
compiled.destroy();
reprojection.destroy();
inputStorage.destroy(); labelStorage.destroy(); valueStorage.destroy(); validityStorage.destroy();
```

The sampling transform is read from a float32 parameter view packed by
`getGPURasterReprojectionParameterValues({sourceGrid, destinationGrid, inverseProjection})`.
Write new words into a `GPUParameterBuffer` between encodings to change origins, rotation, shear
or resolution. Shapes, CRS, pixel interpretation and the inverse projection stay fixed. Affines
whose packed float32 axes are singular are rejected before encoding. The packer
composes the entire destination-to-source transform in float64 for same-CRS sampling, including
origin differences and area/point sample shifts. Evaluation is centered on a destination pixel
near source support before packing, preserving cancellation between large scales and translations.
Identical grids therefore
preserve sample coordinates on wide sheared strips within float32 sampling-index precision.
With an explicit projection, the source inverse linear affine is computed in float64 before packing;
the packer rejects a source inverse whose packed coefficients form a singular matrix.
Double-single outputs subtract a split
source origin. Projection inputs should still use a local frame; ill-conditioned source affines can
amplify float32 projection error, so choose a source lattice that resolves the required cells.
Without `parameters` the contributor owns a buffer containing the initial affines. Call `destroy()`
after destroying its compiled graph, including for same-CRS sampling. Tile reprojection forwards
this same parameter view to its sampler; source tile bounds stay fixed in source pixel coordinates.

`GPURasterReprojection.destroy()` attempts to release both owned parameter buffers and retries
cleanup of a buffer left live by a failed parameter upload. Registration preserves the upload
error and blocks replacement allocation while cleanup is pending. After a failed allocation,
call `destroy()` to finish cleanup before retrying registration. If the buffer from that failed
allocation is still live, or if both owned buffers are still live, `destroy()` throws an
`AggregateError` that counts all pending buffers for the contributor. When the only cleanup
failure is a single owned buffer that remains live, `destroy()` propagates its error. If the
backend throws after luma.gl has marked a buffer destroyed, cleanup is terminal. Later `destroy()`
calls retain the error in `AggregateError.errors`, and further registration is blocked.

An explicit `inverseProjection` also makes the contributor allocate a projection parameter
buffer. If the projection upload fails before the parameter buffers are imported and rollback
releases them, `graph.add(reprojection)` throws the original upload error and you can retry with
the same graph and contributor. After a successful run, destroy the compiled graph, then the
contributor, then the caller-owned source and output buffers.

The 20-word packed layout is now **version 3**, exposed as
`GPU_RASTER_REPROJECTION_PARAMETER_VERSION`, with the version stored in word 17. Repack manual
parameter buffers using the current packer. A different version produces NaN values and validity
zero. Versions 1 (separate axes/determinant) and 2 (unanchored composition) must be repacked.

| Words | Same CRS (no inverse projection) | Explicit inverse projection |
|---|---|---|
| 0–3 | Composed sample matrix `[a, b, d, e]` | Destination world matrix `[a, b, d, e]` |
| 4–5 | Source sample position at the destination anchor, including pixel shifts | Destination world origin |
| 6–9 | Reserved zeros | Source inverse matrix `[a, b, d, e]` |
| 10 | Reserved zero | Reserved zero |
| 11–12 | Zeros | Local-f32 projection-origin minus source-origin shift; zeros for double-single |
| 13–16 | Zeros | Source origin `[xHigh, xLow, yHigh, yLow]` for double-single; zeros for local-f32 |
| 17 | Version 3 | Version 3 |
| 18–19 | Destination pixel anchor `[column, row]` | Reserved zeros |

Without an inverse projection, subtract words 18–19 from integer destination column/row,
multiply by words 0–3, and add words 4–5 to obtain source sample column/row directly.
Area centers and the source half-cell shift
are already included. With a projection, generate destination centers as before, project, subtract
the source origin, apply words 6–9, and subtract 0.5 for an area-interpreted source grid.

Nearest sampling compares the coordinate's fractional part to 0.5 before incrementing its floor,
on both axes. Exact ties select the higher index. This avoids rounding a coordinate just below
the half-cell boundary up when adding 0.5 in float32.

#### Interpolation and nodata

`method` accepts `'nearest'`, `'bilinear'` (default), `'cubic'` and `'lanczos-3'` in both
reprojection contributors. Cubic uses the separable four-tap Keys kernel with `a = -0.5`.
Lanczos-3 uses six taps per axis with kernel `sinc(d) sinc(d / 3)` for `|d| < 3`, where
`sinc(d) = sin(πd) / (πd)` and `sinc(0) = 1`. Both signed filters can overshoot the input range.
On either axis, an exact integer sample coordinate uses only the center tap. The supplied
affines and pixel interpretations govern both axes.

The default `'propagate'` requires all nonzero-weight taps, including negative weights, to be
valid. `'renormalize'` divides by the signed sum of valid weights, which can be negative. The
signed filters return NaN with validity zero when the sum's magnitude is at most `1e-6` times
the sum of absolute valid weights. Source edges and uncovered tile cells count as missing support.

Cubic and Lanczos-3 limit each source axis to `2^24` cells. Under either policy, a valid tap
with nonzero weight and calibrated magnitude above `2^122` (about `5.32e36`) invalidates the
destination. A nonfinite normalized result also yields NaN and validity zero. For tiled sources,
see [automatic source windows](./tile-reprojection.md#automatic-source-windows).

{/* parameters: GPURasterReprojection generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPURasterReprojection` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterReprojection`.

- Packer: `getGPURasterReprojectionParameterValues(settings)`, writes `GPU_RASTER_REPROJECTION_PARAMETER_LENGTH` (20) `float32` values.

Parameter-buffer settings packed by `getGPURasterReprojectionParameterValues`:

| Field | Type | Description |
|---|---|---|
| `sourceGrid` | `GPURasterMetadata` | Input grid whose affine maps source pixel coordinates into its CRS. |
| `destinationGrid` | `GPURasterMetadata` | Output grid whose affine maps destination pixel coordinates into its CRS. |
| `inverseProjection` (optional) | `CompiledProjection` | Same compiled inverse projection used by the contributor. |

{/* /parameters */}

### Projection ownership and incomplete iteration

`GPURasterReprojection` accepts an inverse projection already compiled for destination-to-source
coordinates. Without one, CRS metadata must match. Source pixels outside the provided support and
invalid projection domains remain nodata. The interpolation and nodata rules above also apply to
projected samples. A projection-bearing contributor registers once and owns its projection
parameter buffer. Destroy the contributor after destroying its compiled graph.
Bilinear renormalization divides by the actual positive weight, so a lone value of 7 remains 7
even at normal float32 weight 1e-32. Zero support remains invalid.

Reconstruction, fill holes, thinning and walking perform an additional check round to establish the
final fixed point. The rounds run as GPU-gated iterations: once a round changes nothing, later rounds
dispatch no work, so a generous `maximumIterations` costs only command nodes (see the contributor's
`estimatedCommandNodeCount`, checked against the 32,768-node budget). The largest accepted
`maximumIterations` is 26,207 for walking cost and fill holes and 10,920 for skeletonization.
For reconstruction, the limit is 26,209 with two raw views, 26,208 with one raw view and one band,
and 26,207 with two bands. Each band conversion uses one node. Construction rejects a budget
one round above the applicable limit. The current values are
**always published**, whether or not the run converged. `output.status.converged` is 1 only when a
round changed nothing before the limit. Optional `output.status.iterationLimitReached` (1 when the
limit stopped an unconverged run) and `output.status.iterationCount` (rounds that ran, including the
verifying round; thinning counts full two-phase iterations) are written when supplied. An unconverged
walking cost holds `+Infinity` for cells the front has not reached and upper bounds elsewhere, an
unconverged reconstruction holds the partially spread marker, and an unconverged thinning holds a
partially thinned mask. Earlier releases published all-NaN or `0xfffffffe` output instead; callers
that relied on that must now test `converged`. Watershed segmentation leaves original
markers identifiable but publishes unresolved non-marker pixels when its step budget is exhausted.

The CPU walking-cost function and operation honor an explicit `maximumIterations` with the same
`maximumIterations + 1` round limit as the GPU contributor and operation. A flat six-cell unit-cost
line seeded at cell 0 with a budget of one publishes `[0, 1, 2, Infinity, Infinity, Infinity]`,
`iterationCount=2`, `converged=0` and `iterationLimitReached=1`. A complete solve needs five
advances and one unchanged pass. Without an explicit CPU budget the existing complete solve is
retained. `invalidCount` is independently 1 for a parameter block packed for the other model,
and 0 for a matching block; that diagnostic does not count unreachable cells.
Both walking-cost operation forms capture `maximumIterations` at construction.
The direct GPU walking contributor captures it too. Band metadata and declared output/status
names are captured by property access, including inherited names; later nested caller edits do
not rename the graph's outputs. All walking forms also capture grid dimensions/affine. Operation
constructors default only an omitted model to Tobler; supplied models must have kind `'tobler'`
or `'grass'`, checked before capturing model-specific options. Changing the caller's model from
GRASS to Tobler cannot invalidate an already constructed GRASS operation. GPU-resident values,
masks and parameter contents remain dynamic. Both CPU and GPU walking and watershed operation
forms require nonempty selected input and output graph names. Optional validity is selected
whenever it is not `undefined`, so `''` is rejected. Repeated reads of one input are allowed;
outputs must be distinct and cannot overwrite an input. These name checks add no GPU capacities
to CPU admission.

For reconstruction and fill holes, `maximumIterations` bounds the published propagation distance
in neighbor steps. The extra verification pass only checks whether the budgeted result is a fixed
point; it never advances that result. `iterationCount` includes this check and can therefore be
`maximumIterations + 1`. With marker `[1, 0, 0, 0]`, mask `[1, 1, 1, 1]` and a one-round dilation
budget, reconstruction publishes `[1, 1, 0, 0]`, count 2, `converged=0` and
`iterationLimitReached=1`. The CPU reconstruction and hole-fill twins obey the same budget and
default of 64 rounds; they drop only the GPU command-node cap. For an unfinished hole fill,
background farther than the budget from the boundary is still marked as a hole.
CPU reconstruction band calibration follows GPU float32 conversion order: convert the raw
sample, scale and offset to float32 before multiplication/addition, then determine usable
marker/mask pairs. Native integer nodata is compared before conversion. Thus marker 33554433
with offset -33554432 and mask 0 yields usable value 0, because the integer rounds to 33554432
first. Both reconstruction forms read only the grid prefix of padded values/validity arrays.
The CPU hole-fill queue stops at that frontier and only inspects immediate neighbors there to
verify completeness; it does not traverse the remaining connected component. Construction captures
the grid, iteration budget and nested port names in both operation forms and contributors.
Reconstruction and fill-hole operation forms capture documented band/storage and convergence
names by property access, including inherited getters, and retain those names through lowering.
Reconstruction selects marker and mask validity whenever the name is not `undefined`; an
explicitly empty name is rejected rather than dropping the validity input.
The website's fill-hole and reconstruction previews return convergence, label unfinished propagation,
and withhold final fill/cut counts and their derived overlays until convergence.
The showcase's missing-observations scene likewise omits the reconstruction bar from its selected-cell
chart until convergence, matching its map and readout even when the partial value is finite.

Reconstruction band inputs in both operation forms use the first `grid.width * grid.height` samples
and validity flags. Each supplied values/validity view must contain at least that many entries; spare
capacity is ignored. CPU calibration borrows that logical prefix at the supplied typed-array offset,
so a nonzero offset in either values or validity remains meaningful. Undersized bands are rejected.

### `GPURPC00BForward`

Evaluate a caller-decoded RPC00B camera on packed `float32x3` ground positions in normalized
longitude, latitude, height order. Supply four arrays of 20 finite coefficients in RPC00B order.
Each denominator needs a nonzero coefficient, and all scales must be finite and positive.
Ground coordinates before normalization use the camera's geographic datum, degrees for longitude
and latitude, and ellipsoidal meters for height. `normalizeRPC00BGround(model, ground)` normalizes
in binary64 before upload and applies the GDAL-style single longitude wrap for differences beyond
±270°. For orthometric DEM heights, apply the geoid correction first. A forward vertical
[`GPUDatumGridTransform`](../geospatial.md) with meter input adds the supplied target-minus-source
undulation. Carry geoid-invalid rows through the orthorectification pipeline.

Pack the camera with `getGPURPC00BParameterValues(model, options)`. The full-image safe-integer
`imageOrigin` is `[line, sample]` and defaults to `[0, 0]`. The default `point` convention puts
zero at the first pixel center. The `area` convention adds half a pixel to both axes and agrees
with GDAL's transformer convention. A fused resampler uses `[sample, line]` as column and row,
subtracting half a pixel from each axis first when using `area` coordinates.

For each axis the packer forms `scale * numerator + (offset - origin + pixelShift) * denominator`
in binary64, with a common power-of-two divisor for both polynomials. The shader separately
sums the rounded local numerator and its stored rounding residuals, combines those sums, then
divides by the denominator. This keeps the calculation local even near image pixel 40,000.
Input rounding, term accumulation and ill-conditioned coefficients still affect GPU accuracy.

The parameter view holds exactly 121 `float32` words. Blocks starting at 0, 20, 40 and 60 hold the
line numerator, line denominator, sample numerator and sample denominator. Word 80 holds
`denominatorTolerance`. Words 81–100 and 101–120 hold the line and sample numerator residuals.
Repack earlier 81-word payloads. The layout, ID and spatial context are fixed at construction.
The optional `spatialContext` accepts longitude/latitude with `metric: 'none'` and defaults to that
context. Supply distinct input and output storage ranges.
Write the complete packed view and matching normalized positions to change cameras at submission.

Each output view has exactly one row per input. `output.lineSample` is `float32x2` in
`[line, sample]` order relative to the tile origin. `output.validity` is `uint32`, with zero and
both coordinates set to NaN for a failed evaluation. For each axis the GPU requires the absolute
denominator to exceed the sum of absolute denominator contributions times the larger of the
requested tolerance and the float32 roundoff allowance `(nonzeroTermCount + 4) * 2^-24`.
`denominatorTolerance` defaults to `1e-6`, accepts zero, and otherwise must round to a float32 in
`(0, 1)`. Exact poles, nonfinite inputs and nonfinite evaluations are invalid. Validity only
certifies the numerical evaluation. The caller checks image support and the calibration envelope.

The row limit is `GPU_RPC00B_MAXIMUM_POSITION_COUNT` (11,184,789), subject to the device's binding
limits. Nonempty views use one dispatch with one invocation per row, four storage bindings, and
zero scratch or readback. Empty views require graph ownership and declare zero dispatches.

For a fused shader, include `RPC00B_LOCAL_WGSL` and supply `isFiniteValue`, `getNaN` and
`readRPC00BParameter(word: u32) -> f32`. `evaluateRPC00BLocal(vec3f)` returns `lineSample` and
`validity`. Check validity before sampling the image.

`createRPC00BReference(model, options)` snapshots the camera and evaluates absolute ground
coordinates in binary64. It subtracts the tile origin from the image offset before adding the
scaled coordinate. Numerator sums and sums of absolute denominator contributions must stay
finite. If they overflow, the reference returns zero validity and two NaNs even when the
mathematical ratio would be finite. The separate float32 numerator-residual sum targets cases
such as the synthetic `1/2048`-pixel displacement after cancellation near line 40,000.

The synthetic pinhole fixture records three `[line, sample]` points from GDAL 3.12.4 via
Rasterio 1.5.1 `RPCTransformer(camera).rowcol(longitude, latitude, zs=height, op=float)` and
includes independent closed-form ground-to-image displacements. See the
[RPC metadata convention](https://gdal.org/en/stable/development/rfc/rfc22_rpc.html),
[GDAL transformer implementation](https://github.com/OSGeo/gdal/blob/v3.12.4/alg/gdal_rpc.cpp)
and [fixture](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/rpc-model/rpc-model-oracle.ts).

{/* parameters: GPURPC00BForward generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPURPC00BForward` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURPC00BForward`.

- Packer: `getGPURPC00BParameterValues(model, options?)`, writes `GPU_RPC00B_PARAMETER_LENGTH` `float32` values.
  - Input port: `parameters`.
  - `options` (`RPC00BForwardOptions`)

Parameter-buffer settings packed by `getGPURPC00BParameterValues`:

| Field | Type | Description |
|---|---|---|
| `groundOffset` | `RPC00BGround` | - |
| `groundScale` | `RPC00BGround` | - |
| `imageOffset` | `RPC00BLineSample` | Pixel-center offsets as stored in LINE_OFF and SAMP_OFF. |
| `imageScale` | `RPC00BLineSample` | - |
| `lineNumerator` | `ArrayLike<number>` | - |
| `lineDenominator` | `ArrayLike<number>` | - |
| `sampleNumerator` | `ArrayLike<number>` | - |
| `sampleDenominator` | `ArrayLike<number>` | - |

{/* /parameters */}

### `GPURasterGCPWarp`

Import `GPURasterGCPWarp` and `fitRasterGroundControlPoints` from
`@luma-contributors/analysis/raster-analysis`. Supply a resident raster band, source dimensions
and pixel interpretation, paired control points, destination grid metadata and caller-owned
output views. Image coordinates are fractional `[column, row]` in the source affine convention.
The top-left pixel center is `[0.5, 0.5]` for an area grid and `[0, 0]` for a point grid.
Ground coordinates `[x, y]` use the destination grid's planar coordinate system, axis order and
units. The controls determine the source affine.

The constructor fits unweighted least squares in float64 by centering and scaling the offsets and
orthogonalizing the two image axes. The host fit uses work and memory linear in the control count.
`fitRasterGroundControlPoints(controlPoints)` exposes the same fit separately. The host result
`warp.fit` includes `affine` in raster metadata order
`[a, b, c, d, e, f]`, one signed fitted-minus-observed ground vector in `residuals` per control,
and `rootMeanSquareError` in ground units. RMS measures Euclidean residuals across the supplied
controls, including absolute origin rounding. Use a withheld control to assess extrapolation.

Supply at least three finite controls. The centered image design must have rank 3 and the fitted
ground linear transform must have rank 2. Both checks use a scale-normalized relative tolerance
of `1e-12`. The ground transform also has a float64 solve-error floor. Each nonzero image
axis span, measured as the largest absolute offset from the first control, must be at least
`2^-1022`. Rounding of the absolute ground origin must move the fitted position by less than
half a source pixel along each image axis.

Add the contributor with `graph.add(warp)`. It inverts the fitted source affine and samples
destination centers with [the reprojection sampler](#gpurasterreprojection). The default is bilinear
with `noDataPolicy: 'propagate'`. Nearest, Keys cubic, Lanczos-3 and `'renormalize'` follow
the same sampler rules. Bilinear support includes both adjacent taps along each fractional axis
and one tap along each exact axis, so even a tiny contributing tap counts under `'propagate'`.
Keep the interpolation support resident. Supply destination-sized
`float32` values and `uint32` validity views. Invalid cells receive NaN and validity zero.
Optional native labels require explicit nearest sampling, an integer band with identity
calibration and a matching integer labels view. Read validity before accessing a native label.

Each destination axis is limited to `2^24 + 1` cells to preserve exact pre-anchor float32
indices. Grid and device limits also apply. Cubic and Lanczos-3 limit each source axis to
`2^24` cells and invalidate output if a participating calibrated value has magnitude above
`2^122`. Signed-filter renormalization also rejects a valid weight sum whose magnitude is at
most `1e-6` times the sum of absolute valid weights. The composed destination-to-source linear
matrix must be invertible after it is packed in float32.

Control points, grid shapes, coordinate system, pixel interpretations, sampler options and
bound views are fixed at construction. Buffer and validity contents can change between
submissions. For destination-affine replay, bind a caller-owned packed float32 `parameters` view
with at least `GPU_RASTER_GCP_WARP_PARAMETER_LENGTH` (20) words. Upload
`warp.getParameterValues()` before the first submission and
`warp.getParameterValues(nextAffine)` before sampling a new affine. The fit remains fixed
and the same invertibility check applies when repacking. Destroy the compiled graph before
calling `warp.destroy()`.

{/* lens:GPURasterGCPWarp */}

{/* parameters: GPURasterGCPWarp generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPURasterGCPWarp` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterGCPWarp`.

- Packer: `instance.getParameterValues(destinationAffine?)`, writes the `float32` parameter view.
  - `destinationAffine` (`GPURasterMetadata['affine']`)

{/* /parameters */}

## Reference evidence

[`raster-terrain-expansion.py`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/oracles/raster-terrain-expansion.py)
records exact package versions and produces committed fixtures using SciPy median/hole filling,
scikit-image reconstruction/watershed, NetworkX path lengths, Shapely intersections/CDT, and a
SciPy-Delaunay/Shapely alpha-complex composition. The matching browser tests execute actual GPU
kernels. Other cases test boundary masks, directed costs, capacities, provenance, cyclic receivers
and forced nonconvergence. The maximal-disk medial axis has a direct SciPy radius reference and
structural center tests; it does not claim direct scikit-image medial-axis parity.

Performance gates remain open: measure compilation, upload, execution, readback and repeated runs
on representative large domains. Bounded priority queues, disk searches, grouped tessellation and
per-path walks are useful complete reference implementations; their existence is not a performance
claim. No hidden CPU analysis, GPU readback or implicit command submission occurs in these APIs.

For explicitly supplied tiles on one shared source lattice, [GPURasterTileReprojection](./tile-reprojection.md) assembles a bounded mosaic on GPU before sampling. [Nodata filling](./fill-nodata.md) documents the optional original-donor four-quadrant method.
