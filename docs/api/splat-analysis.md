# Gaussian splat analysis

`@luma-contributors/analysis/splat-analysis` measures surfaces, visibility and geometry from
decoded 3D Gaussian splats in a caller-owned WebGPU command graph. Published
`@luma.gl/engine/splats` prepares GPU batches and handles rendering, picking and
level-of-detail management. Analysis consumes the decoded columns and writes data products
to GPU buffers.

## Scene and graph setup

| `GPUSplatScene` column | Format | Meaning |
| --- | --- | --- |
| `positions` | `float32x3` | Gaussian centres in local Cartesian coordinates. |
| `scales` | `float32x3` | Positive linear one-sigma lengths along the three local axes. |
| `rotations` | `float32x4` | Local-to-scene quaternion in `[w, x, y, z]` order, normalized by the kernels. |
| `opacities` | `float32` | Linear opacity in [0, 1]. |
| `colors` | Optional `float32x4` or `unorm8x4` | RGBA per splat. The colour products can also accept separate value columns where documented. |
| `semanticIds` | Optional `uint32` | Class ID, with `0xffffffff` reserved for no class. |
| `mask` | Optional `uint32` | Nonzero keeps the row. |

Every column is a single packed view with the same row count. With the normalized
rotation matrix `R`, a row's covariance is `Σ = R diag(scales)² Rᵀ`. The exported host helpers
`getSplatRotationMatrixValues`, `getSplatCovarianceValues` and `isSplatRowValid` inspect numeric
rows without a device. `validateSplatScene` checks column layout at construction.

Use one linear unit on every axis. For geospatial work use metres with local east, north and
up axes. Subtract a common survey origin from the scene, grids, camera poses and query locations
before storing them as float32. For example, float32 coordinate spacing reaches 0.0625 m at
524,288 m. Keep the offset in host metadata for reporting in the survey coordinate system.
Project geographic degrees into a linear frame first.

Load the file in your application or a loader. For an already-decoded glTF primitive,
use `makeGPUSplatDataFromGLTF`. For an SPZ-compressed glTF primitive, pass your decoder as
`decodeCompressedPrimitive` to `loadGPUSplatDataFromGLTF`.

Import the decoded columns of a prepared `GPUSplatData` batch as graph views. The graph borrows
the existing buffers. Keep the owning data alive through submission.

```ts
import type {GPUSplatData} from '@luma.gl/engine/splats';
import type {GPUCommandGraph} from '@luma.gl/graph/api';
import type {GPUSplatScene} from '@luma-contributors/analysis/splat-analysis';

declare const graph: GPUCommandGraph;
declare const data: GPUSplatData;
const scene: GPUSplatScene = {
  positions: graph.importGPUVector('splat-positions', data.positions).data[0],
  scales: graph.importGPUVector('splat-scales', data.scales).data[0],
  rotations: graph.importGPUVector('splat-rotations', data.rotations).data[0],
  opacities: graph.importGPUVector('splat-opacities', data.opacities).data[0],
  colors: graph.importGPUVector('splat-colors', data.colors).data[0],
  semanticIds: data.semanticIds
    ? graph.importGPUVector('splat-classes', data.semanticIds).data[0]
    : undefined
};
```

Allocate disjoint writable buffers for the requested outputs and status scalars. Add contributors
in dependency order, compile and submit. Use each named packer to initialize or rewrite its
`GPUParameterBuffer` before encoding a submission. Buffer contents can change between submissions.
Changes to view shapes, optional bindings or loop capacities require a new graph. See the shared
lifecycle for allocation, readback and cleanup. [API quick
start](./README.md#shared-first-run-lifecycle)

## Shared cameras, frames and candidates

Camera axes are x right, y down and z forward. The column-major `viewMatrix` is a rigid
scene-to-camera transform. Raster rows start at the top, and pixel `(column, row)` is sampled
at `(column + 0.5, row + 0.5)`. Pack the camera's numeric settings with
`getGPUSplatCameraParameterValues` (24 float32 words). Keep the projection kind and image
dimensions fixed for a compiled frame.

| Camera | Mapping and host helpers |
| --- | --- |
| `perspective` | `u = fx x / z + cx`, `v = fy y / z + cy`. `getSplatLookAtCamera` builds a centred pinhole camera from an eye, target, field of view and clip range. |
| `orthographic` | `u = x / sx + cx`, `v = y / sy + cy`. `getSplatNadirCamera(grid, {topElevation, bottomElevation})` looks down on square cells with row 0 at the north edge. Elevation is `topElevation - depth`. `getRasterGridAffineFromSplatGrid` preserves the west and north edges and the negative row step. |
| `slice` | Uses the orthographic pixel mapping and evaluates the Gaussian on the plane `z = 0`. Recorded depth is the signed distance of its centre from that plane. `getSplatSliceCamera` takes an origin and two in-plane axes. `getSplatVerticalSectionCamera` returns a slice camera and the raster dimensions from transect endpoints and an elevation interval. |

One [`GPUSplatFrame`](#gpusplatframe) serves all products of a camera. Its record carries
the mean `(u, v)`, camera z, inverse pixel covariance `(A, B, C)`, amplitude and support
radius. At a pixel offset `(dx, dy)`, evaluate `Q = A dx² + 2 B dx dy + C dy²` and
`alpha = min(0.99, amplitude × exp(-Q/2))`. The frame projects the 3D covariance into
pixel units and adds the low-pass variance for perspective or orthographic cameras. A slice
uses the covariance restricted to its plane and attenuates amplitude with centre distance
from the plane. Tile offsets and scene row indices give a conservative list in centre-depth
order with ties by scene row.

For ordered products, begin with transmittance `T = 1`. Each accepted splat contributes
weight `w = T × alpha`, then updates `T ← T × (1 - alpha)`. The default alpha cutoff is
`1 / 255`. The image walk stops below `T = 1e-4`. Slice products can visit the entire bounded
list. Opacity is `1 - T`. Where an image product takes `minimumOpacity`, its default is `1 / 255`.

Image and ray walks use decimal 0.99 for a capped alpha and decimal 0.01 for its complement.
They use that pair for both weight and attenuation. A packed threshold that encodes 0.99
means decimal 0.99, so one centred unit-opacity splat reaches `firstSurfaceOpacity: 0.99`
at equality. A finite walk cannot reach an opacity threshold of 1, even if its published
opacity rounds to 1.

### Choosing a depth

| Choice | Meaning |
| --- | --- |
| Expected | Weighted mean `sum(w × d) / sum(w)`. |
| Median | First positive-weight sample where remaining transmittance reaches 0.5 or less. |
| Maximum contribution | Depth of the greatest blending weight. Alpha alone can favour a rear splat that is mostly hidden. |
| First surface | First positive-weight sample where accumulated opacity reaches `firstSurfaceOpacity`, default 0.5. A smaller threshold can pick a shallower return. |
| Ray maximum | A way to place each individual sample for any of the selectors above. With inverse covariance `P`, centre `μ`, ray origin `o` and direction `d`, the peak parameter is `dᵀP(μ - o) / (dᵀPd)`. Centre sampling instead uses the Gaussian's centre depth. |

Three splats at 3 m, 6 m and 10 m, with alpha 0.30, 0.75 and 0.50 at the pixel,
have weights 0.30, 0.525 and 0.0875. They give **5.40 m expected depth**, **6 m median**,
**91.3% accumulated opacity** and **2.03 m weighted standard deviation**. The maximum
contribution and the default first surface are both at 6 m. The example treats the given
opacities as the alphas at the sampled pixel. A typed depth port names the output coordinate
(`depthKind: 'z'` or perspective `'range'`) and the `statistic`. Depth descriptors and raycast
share `GPUSplatDepthStatistic`, whose values are `'expected'`, `'median'`, `'first-surface'`, and
`'maximum-weight'`. DSM also accepts `'last-surface'`. The depth output and port members are
`expected`, `median`, `firstSurface`, and `maximumWeight`.

### Neighbour lists

Run `GPUPointCloudNeighborhoods` on `scene.positions` with `queryRows` omitted and pass
`producer.outputNeighbors` as `neighbors`. Splat consumers reject producer results with an explicit
query map, even if its GPU contents happen to be the identity sequence. For externally prepared lists,
supply the fixed-stride views and capacity in scene order and include producer status when available.
Each list stores the nearest rows first. Geometric counts may exceed the retained capacity or include rows that
the Gaussian consumer later excludes. The consumers use the scene mask and validate the
Gaussian columns separately. See the [neighbourhood composition](#neighbourhoods-shape-and-cleanup).

### Arbitrary rays

Build one [`GPUSplatRayGrid`](#gpusplatraygrid) for ray batches, LiDAR, sky view and solar
exposure. It lists the support boxes per 3D cell. An axis-aligned box extends
`supportSigma × sqrt(Σkk)` from the centre along each axis. For a unit-direction ray
`r(t) = o + t d`, set `a = dᵀPd`, `b = dᵀP(μ - o)` and
`c = (μ - o)ᵀP(μ - o)`. The response is at `t* = b/a` with
`m² = c - b²/a` and `alpha = min(0.99, opacity × exp(-m²/2))`.
A response qualifies if its peak lies within the segment and support and its alpha reaches
the cutoff. The walk considers the peak in its containing cell. Ordered ray returns use
peak-distance order with ties by scene row. Segment transmittance multiplies the alpha
complements. The density integral integrates Gaussian tails over the segment in scene
length units. It uses the separate density traversal described under Raycast, without
alpha clamping or a minimum-alpha cutoff. At zero low pass an orthographic image and ray
evaluate the same alpha
for commonly eligible rows. The frame clips by centre depth, uses tile candidates and orders
by centre depth. The ray walk clips by peak distance and tests support per response.

## Choose a contributor

| Question | Start with |
| --- | --- |
| Which Gaussians can affect each image tile? | [`GPUSplatFrame`](#gpusplatframe) |
| What color does each Gaussian emit toward this camera? | [`GPUSplatViewColor`](#gpusplatviewcolor) |
| How can I fit projected Gaussians to a reference image? | [`GPUSplatTrainingStep`](#gpusplattrainingstep) |
| How can I project 3D Gaussians for image fitting and differentiate through the camera? | [`GPUSplatTrainingProjection`](#gpusplattrainingprojection) and [`GPUSplatTrainingProjectionAdjoint`](#gpusplattrainingprojectionadjoint) |
| How does a new sun and sky change each Gaussian's color? | [`GPUSplatRelight`](#gpusplatrelight) |
| How much of each pixel is covered or transmitted? | [`GPUSplatCoverage`](#gpusplatcoverage) |
| What depth represents the visible surface? | [`GPUSplatDepth`](#gpusplatdepth) |
| Which way does the surface face? | [`GPUSplatNormals`](#gpusplatnormals) |
| How dispersed or ambiguous are the depths? | [`GPUSplatDepthVariance`](#gpusplatdepthvariance) |
| What attribute or semantic class is visible? | [`GPUSplatAttributeRaster`](#gpusplatattributeraster) |
| Which splats contribute enough to keep? | [`GPUSplatContribution`](#gpusplatcontribution) |
| Which Gaussians match features or foreground masks across camera views? | [`GPUSplatFeatureLifting`](#gpusplatfeaturelifting) |
| How can I store a code for each Gaussian feature and score a new query? | [`GPUSplatCodebookEncode`](#gpusplatcodebookencode) and [`GPUSplatCodebookQuery`](#gpusplatcodebookquery) |
| Which neighboring Gaussians form semantic components? | [`GPUSplatSemanticComponents`](#gpusplatsemanticcomponents) |
| What colour is visible from above? | [`GPUSplatOrthomosaic`](#gpusplatorthomosaic) |
| What elevation is visible from above? | [`GPUSplatToDSM`](#gpusplattodsm) |
| Is each target visible from an observer or sun direction? | [`GPUSplatViewshed`](#gpusplatviewshed) |
| How does elevation vary along a transect? | [`GPUSplatElevationProfile`](#gpusplatelevationprofile) |
| What intersects a section plane? | [`GPUSplatCrossSection`](#gpusplatcrosssection) |
| Where are the points observed in a depth raster? | [`GPUSplatDepthToPointCloud`](#gpusplatdepthtopointcloud) |
| How do I calibrate monocular depth against terrain and lift foreground into splats? | [`GPUDepthTerrainAnchor`](#gpudepthterrainanchor) |
| How can I sample points from the Gaussians? | [`GPUSplatToPointCloud`](#gpusplattopointcloud) |
| What is the sampled density or occupancy in 3D cells? | [`GPUSplatToVoxelGrid`](#gpusplattovoxelgrid) |
| Which Gaussian splats approximate a scalar voxel field? | [`GPUVolumeSplatFit`](#gpuvolumesplatfit) |
| How can I carry Gaussian slots through an ordered series of voxel fields? | [`GPUVolumeSplatFitSequence`](#gpuvolumesplatfitsequence) |
| Which floor cells are walkable and how do they connect? | [`GPUSplatWalkableSurface`](#gpusplatwalkablesurface) |
| How far along a supplied path can I certify clearance? | [`GPUSplatClearanceCorridor`](#gpusplatclearancecorridor) |
| How do several depth views constrain a surface? | [`GPUSplatTSDFFusion`](#gpusplattsdffusion) |
| Where does a voxel field cross an isovalue? | [`GPUSplatToMesh`](#gpusplattomesh) |
| How can I share vertices across triangles emitted by splat meshing? | [`GPUMeshWeld`](#gpumeshweld) |
| How do I gather indexed faces into consecutive triangle corners? | [`GPUMeshExpansion`](#gpumeshexpansion) |
| How much area does the sampled splat surface cover, and how far away is it? | [`GPUSplatMeasurement`](#gpusplatmeasurement) |
| Can I merge splats into one Gaussian per voxel? | [`GPUSplatVoxelMerge`](#gpusplatvoxelmerge) |
| Where does survey change exceed the detection limit? | [`GPUSplatChangeDetection`](#gpusplatchangedetection) |
| How do I move a capture into a survey frame? | [`GPUSplatTransform`](#gpusplattransform) |
| How do I expose flat Gaussian axes to a point deformation? | [`GPUSplatToTriplet`](#gpusplattotriplet) |
| How do I recover flat Gaussian moments after deformation? | [`GPUSplatFromTriplet`](#gpusplatfromtriplet) |
| How do I rotate the color lobes with the capture? | [`GPUSplatSHRotation`](#gpusplatshrotation) |
| Which rows meet a box, sphere or attribute filter? | [`GPUSplatSelection`](#gpusplatselection) |
| Which Gaussians are flat, elongated or spherical? | [`GPUSplatShapeStatistics`](#gpusplatshapestatistics) |
| What are the covariance and axes of each Gaussian? | [`GPUSplatPrincipalAxes`](#gpusplatprincipalaxes) |
| How similar are nearby Gaussian supports? | [`GPUSplatOverlap`](#gpusplatoverlap) |
| Which ellipsoid poses contact Gaussian confidence ellipsoids? | [`GPUSplatCollisionQuery`](#gpusplatcollisionquery) |
| How much field density surrounds each centre? | [`GPUSplatDensity`](#gpusplatdensity) |
| Which Gaussians are isolated, oversized or nearly transparent? | [`GPUSplatOutlierDetection`](#gpusplatoutlierdetection) |
| Which Gaussians form connected groups? | [`GPUSplatClustering`](#gpusplatclustering) |
| Can I merge Gaussians by cluster or voxel and attributes? | [`GPUSplatSimplify`](#gpusplatsimplify) |
| How do I interpolate between two small Gaussian splat scenes? | [`GPUSplatTransportMorph`](#gpusplattransportmorph) |
| How do I interpolate only between compatible groups of splats? | [`GPUSplatBlockedTransportMorph`](#gpusplatblockedtransportmorph) |
| Which Gaussians can affect each 3D cell? | [`GPUSplatRayGrid`](#gpusplatraygrid) |
| What does a segment hit or transmit? | [`GPUSplatRaycast`](#gpusplatraycast) |
| What range and incidence would a virtual camera measure from splat ray hits? | [`GPUSplatDepthCamera`](#gpusplatdepthcamera) |
| What ranges would a simulated scanner return? | [`GPUSplatSimulateLiDAR`](#gpusplatsimulatelidar) |
| What fraction of the sky is visible? | [`GPUSplatSkyViewFactor`](#gpusplatskyviewfactor) |
| How much scheduled direct sun reaches a location? | [`GPUSplatSolarExposure`](#gpusplatsolarexposure) |

## Camera and tile lists

### `GPUSplatFrame`

Which Gaussians can contribute to each image tile, where do they project, and which is in
front? The frame projects a local Cartesian scene through a perspective or parallel camera,
or restricts the Gaussians to a slice plane. Each projected Gaussian supplies a mean, signed
camera depth, inverse pixel covariance, amplitude and support radius in float32. Pixel
consumers use the resulting tile lists in ascending depth order.

Perspective and generic orthographic frames clip by camera depth. Cameras from
`getSplatNadirCamera` clip by inclusive scene elevations and still store camera depth
as `topElevation - sceneZ`. Slices have no depth clipping.

The shared camera transform preserves small residuals when rotated scene coordinates cancel
camera translation. Perspective projection forms the scaled numerator before dividing by depth
to preserve exact pixel edges. Rotation about a circular Gaussian's symmetry axis leaves its
projected covariance and support unchanged.

| Prop | Timing | Meaning |
| --- | --- | --- |
| `scene` | Per-frame contents, compile-time shape | Packed positions, linear scales, `[w,x,y,z]` rotations, opacities and optional nonzero keep mask. A derived mask must keep undecided rows. |
| `cameraKind` | Compile-time | `perspective`, `orthographic` or `slice`. |
| `cameraParameters` | Per-frame contents | 24 float32 words from `getGPUSplatCameraParameterValues`. |
| `width`, `height`, `tileSize` | Compile-time | Image dimensions and square tile edge. The tile edge defaults to 16 pixels. |
| `parameters` | Per-frame contents | Float32 settings view from `getGPUSplatFrameParameterValues`, in low-pass variance and support sigma order. |
| `lowPassVariance`, `supportSigma` | Literal fallback uploaded through the runtime binding | Used when `parameters` is omitted. Default variance is 0.3 square pixels and default support is 3 standard deviations. A slice uses its conditional covariance without added variance. |
| `spatialContext` | Compile-time | Native planar coordinates by default. Use a local Cartesian frame. |
| `output` | Compile-time shape | Caller-owned packed result views with distinct buffers. |
| `id` | Compile-time | Optional prefix for command IDs. |

| Output | Meaning |
| --- | --- |
| `port.records` | Eight float32 words per scene row. The words are mean x, mean y, camera depth, conic A, B and C, amplitude, and integer-valued support radius. A zero radius means the row was culled. Negative zero identifies unresolved projection support or precision and can be read with `Object.is(radius, -0)`. |
| `port.tileOffsets` | One uint32 offset per row-major tile plus a terminator. |
| `port.sceneRows` | Packed `uint32`, one value per candidate slot, indexing scene rows. Within each tile, depth sorts ascending and equal depths sort by scene row. The readable prefix ends at `status.count`. |
| `status.count` | Pairs written, clamped to `sceneRows.length`. |
| `status.requiredCount` | Pairs needed for representable projections, saturated at 4,294,967,295. |
| `status.overflow` | One when pair capacity drops pairs. The retained pairs are selected in ascending scene row and row-major tile order before sorting. |
| `status.precisionCullCount` | Number of unmasked rows marked with a negative-zero radius for projection precision. Supply an optional one-row uint32 destination. The frame port always exposes the count and uses graph-owned storage when the destination is omitted. |
| `status.invalidCount` | Optional number of unmasked rows with nonfinite scene values, a nonpositive scale, zero-length quaternion, or opacity outside `[0, 1]`. |

Call `getGPUSplatFrameCapacityPlan({rowCount, width, height, tileSize})` before allocating the
frame outputs. Allocate `layout.tileCount + 1` offsets and use `capacity` as the starting length
of `sceneRows`. It budgets up to 16 tiles per row, capped by the grid's tile count and the frame's
pair limit. For enough slots to retain every representable pair, use `worstCasePairCapacity` when
numeric. It is `null` when `estimatedRequiredCount` (`rowCount * layout.tileCount`) exceeds the pair
limit. Pass `pairCapacity` to size a chosen allocation and `invalidCount: true` when allocating the
optional status word. The returned byte lengths cover the logical output views and the frame's pair
and rectangle scratch bindings. `estimatedPeakTransientBytes` includes graph-owned precision
status storage, even for an empty frame. Pass `precisionCullCount: true` when allocating that
destination yourself. The estimate also includes the literal settings buffer for a nonempty
frame unless you pass `callerParameters: true`. Device alignment, the literal settings upload
source, and primitive scan, reduction and sort scratch require additional space. After
submission, compare `status.requiredCount` with `sceneRows.length` to size more pair slots.
`status.overflow` reports pair capacity loss and `status.precisionCullCount` counts
projections culled for precision.

`GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS` (8192) and `GPU_SPLAT_MAXIMUM_TILE_SIZE` (64) bound the
pixel grid and tile edge. `GPU_SPLAT_FRAME_MAXIMUM_TILE_COUNT` (33,554,431),
`GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT` (4,194,304) and
`GPU_SPLAT_FRAME_MAXIMUM_PAIR_COUNT` (33,554,432) size the offset, record and pair bindings for
128 MiB. Actual aligned bindings and scratch must fit the target device. Empty scenes and zero
pair capacities produce all-zero offsets.

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSplatFrame,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  getGPUSplatCameraParameterValues
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/api';
import type {Device} from '@luma.gl/core';
import type {GPUSplatCamera, GPUSplatScene} from '@luma-contributors/analysis/splat-analysis';

type Output = import('@luma-contributors/analysis/splat-analysis').GPUSplatFrameProps['output'];
declare const graph: GPUCommandGraph;
declare let device: Device;
declare const camera: GPUSplatCamera;
declare const scene: GPUSplatScene;
declare const output: Output;

// camera is a GPUSplatCamera, scene and output contain views created on graph.
const cameraBuffer = new GPUParameterBuffer(device, {
  id: 'camera',
  format: 'float32',
  length: GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  values: getGPUSplatCameraParameterValues(camera)
});
const frame = new GPUSplatFrame({
  scene,
  cameraKind: camera.kind,
  cameraParameters: cameraBuffer.importToGraph(graph),
  width: 64,
  height: 64,
  output
});
graph.add(frame);
```

Pass `frame.port` to coverage, depth, normals, depth variance, attribute raster, contribution,
orthomosaic, DSM, viewshed, elevation profile, or cross-section contributors. A nadir frame feeds
DSM and orthomosaic products, whose georeferenced raster outputs can feed raster and terrain
contributors. A slice feeds cross-section products.

{/* parameters: GPUSplatFrame generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatFrame` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatFrame`.

- Packer: `getGPUSplatFrameParameterValues(settings?, id?)`, writes `GPU_SPLAT_FRAME_PARAMETER_LENGTH` (2) `float32` values.
  - `id` (`string`)

Parameter-buffer settings packed by `getGPUSplatFrameParameterValues`:

| Field | Type | Description |
|---|---|---|
| `lowPassVariance` (optional) | `number` | Nonnegative variance in square pixels, added for orthographic and perspective frames. Default 0.3. |
| `supportSigma` (optional) | `number` | Positive radius multiplier in major-axis standard deviations. Default 3. |

{/* /parameters */}

## View-dependent color

### `GPUSplatViewColor`

Evaluate the real 3D Gaussian splatting spherical-harmonic (SH) basis once per Gaussian,
using the normalized direction from the camera to its center. Supply packed XYZ centers
and a packed `float32x3` coefficient view with `(degree + 1)²` consecutive RGB triplets per
Gaussian for degree 0 through 3. The raw DC term comes first. Within band `l`, terms run
from order `-l` through `+l` at basis index `l² + l + m`. Negative orders use sine, positive
orders use cosine, and the basis includes the Condon–Shortley phase. The degree-1 terms
are proportional to `[-direction.y, direction.z, -direction.x]`. For a Graphdeco PLY,
take the three `f_dc_*` fields first and interleave the color-major `f_rest_*` fields by
basis before upload. See the [3DGS forward evaluation](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/main/cuda_rasterizer/forward.cu),
[PLY serialization](https://github.com/graphdeco-inria/gaussian-splatting/blob/main/scene/gaussian_model.py), and
[NIST spherical harmonics](https://dlmf.nist.gov/14.30).

Pack the camera position with `getGPUSplatViewColorParameterValues({cameraPosition})`
and write the three words to a `GPUParameterBuffer`. Use the same native local Cartesian
frame for the positions and camera. Recenter large coordinates before encoding to
preserve displacement in float32. Positional coincidence invalidates evaluations at
degrees 1–3. Degree 0 at the center still evaluates the DC term.

`output.colors` contains one packed RGBA row per center, with RGB in the coefficients’ training color space. Each RGB channel is
`max(0, 0.5 + Σ coefficient × basis)`. RGB values above one is retained up to the maximum
finite float32 value. A positive result above that range invalidates the row. Alpha is
one on valid rows. Keep Gaussian opacity in its own column. Masked or invalid rows have
NaN RGB, zero alpha, and zero `output.validity`. The one-word `output.status.invalidCount`
counts unmasked invalid rows. Degree and view identities are fixed at construction.
Buffer contents can change on each submission.

Before compositing in linear light, decode the evaluated RGB using the known source encoding.
For sRGB in [0, 1], decode each channel c as c / 12.92 when c ≤ 0.04045, and
((c + 0.055) / 1.055)^2.4 otherwise. Apply the transfer function to RGB only.

{/* parameters: GPUSplatViewColor generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatViewColor` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatViewColor`.

- Packer: `getGPUSplatViewColorParameterValues(settings)`, writes `GPU_SPLAT_VIEW_COLOR_PARAMETER_LENGTH` (3) `float32` values.

Parameter-buffer settings packed by `getGPUSplatViewColorParameterValues`:

| Field | Type | Description |
|---|---|---|
| `cameraPosition` | `readonly [number, number, number]` | - |

{/* /parameters */}


### `GPUSplatRelight`

Add `GPUSplatRelight` to a command graph to write one linear RGBA color per Gaussian.
Supply oriented scene-space `normals` in Gaussian row order with local Cartesian coordinates
and +z up. `GPUSplatShapeStatistics` can supply per-Gaussian normals. For `GPUSplatNormals`,
map scene-space pixel normals and validity onto Gaussian rows and pass its batch status as
`normalStatus`. Use `mask` for invalid normal or color rows. Combine multiple masks before binding.

- **Material mode** takes linear RGBA `albedo`, Gaussian-center `positions`, and optional
  `roughness` and `metallic` fractions. Roughness defaults to 0.5 with a floor of 1/16.
  The metallic fraction defaults to zero. Direct light uses Lambert diffuse reflectance and
  isotropic GGX with Schlick Fresnel and height-correlated Smith visibility. The perspective
  eye gives each Gaussian its own view direction. Back-facing normals shade to black. The sky
  contributes diffuse light to the nonmetallic fraction.
- **Ratio mode** takes captured linear RGBA `colors`. Divide the captured RGB by the diffuse
  factor of the assumed unoccluded original light and multiply by the new factor. Each factor
  combines the projected direct beam divided by π with the projected diffuse sky. Rows whose
  original factor is below 1/1024 are missing. Baked highlights and indirect light can persist
  in the estimate, which has no view-dependent specular term.
- **Visibility** uses the same row order, normal orientation and sun direction as relighting.
  Get a geographic direction from `getSplatSunDirection` with observer location and UTC time.
  Rotate east, north, up to the scene axes as needed, retaining +z up. Pass one direction of
  positive elevation and weight 1 to `GPUSplatSolarExposure` with `incidence: 'none'`.
  Pass its output as `solarExposure`. Pass the output of `GPUSplatSkyViewFactor` with
  `weighting: 'cosine'` as `skyView`. Use offsets that avoid self-occlusion. Omitted direct
  visibility defaults to 1, and omitted sky visibility uses `(1 + normal.z) / 2` for the
  unit normal. The sun horizon test uses the uploaded float32 z word before normalization.
  Very small components can still round to zero in the incidence cosine.

The live `parameters` view stores 13 float32 words in order, with the current sun XYZ,
`sunIrradiance`, `skyRadiance`, eye XYZ, original sun XYZ, original `sunIrradiance` and original
`skyRadiance`. Rewrite it between submissions with `getGPUSplatRelightParameterValues`.
Lighting strengths and captured RGB are bounded by 65,536. The portable limit is 8,388,608
rows at 16 bytes each, subject to the device's actual aligned storage-binding limit.
The largest shader stage binds eight storage buffers.

`output.colors` preserves source alpha and may contain RGB above 1. Masked and invalid rows
have NaN RGB, zero alpha and zero `output.validity`. A zero visibility validity word invalidates
its row. All four status views are one-row `uint32` buffers and are rewritten on empty batches.

| Status view | Meaning |
| --- | --- |
| `invalidCount` | Invalid rows, excluding masked rows. |
| `candidateOverflow` | Inherited candidate capacity loss. |
| `inputIncomplete` | A supplied upstream completeness certificate other than one. |
| `approximation` | Ratio estimation, sampled sky or an upstream approximation. |

Usable rows can retain validity when a batch-wide loss flag is set. Status views written by
different dispatches may share a buffer at disjoint logical offsets. The co-bound
`candidateOverflow` and `inputIncomplete` destinations also require disjoint aligned ranges.
The operation does no readback. Its illumination model uses one achromatic directional sun
and a diffuse upper sky. See [glTF 2.0 Appendix B](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#appendix-b-brdf-implementation)
and [Heitz's masking-shadowing derivation](https://jcgt.org/published/0003/02/03/).

{/* lens:GPUSplatRelight */}

Inspect four locally rebased samples from the synthetic summit mast. The material route uses
Lambert and GGX with one directional sun and diffuse sky. The three usable rows receive a
clear, half-transmitted or fully shaded direct beam and keep their source alpha. The fourth
row has unusable visibility, so its RGB is missing and its alpha is zero. The batch reports
the supplied candidate loss and incomplete visibility certificate.

::lens{scenario=splat-analysis.splat-relight rung=result caption="Material colors under clear, partial and zero direct sun, with an unavailable fourth row."}
::lens{scenario=splat-analysis.splat-relight rung=formula datum=1 caption="Head-on Lambert and GGX with diffuse sky. The pinned second row transmits half the direct beam."}
::lens{scenario=splat-analysis.splat-relight rung=kernel caption="Prepare visibility and material, then shade one row per Gaussian."}
::lens{scenario=splat-analysis.splat-relight rung=graph caption="Relighting passes, invalid-row reduction and one observation tap."}

{/* parameters: GPUSplatRelight generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatRelight` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatRelight`.

- Packer: `getGPUSplatRelightParameterValues(settings?)`, writes `GPU_SPLAT_RELIGHT_PARAMETER_LENGTH` (13) `float32` values.

Parameter-buffer settings packed by `getGPUSplatRelightParameterValues`:

| Field | Type | Description |
|---|---|---|
| `sunDirection` (optional) | `Vector3` | Direction toward the sun. Defaults to +z. Use getSplatSunDirection for a geographic location. |
| `sunIrradiance` (optional) | `number` | Beam irradiance on a plane normal to the sun, in [0, 65536]. Default 1. |
| `skyRadiance` (optional) | `number` | Uniform upper-hemisphere radiance in [0, 65536]. Default 0.2. |
| `cameraPosition` (optional) | `Vector3` | Perspective eye in scene space, used in material mode. Default [0, 0, 1]. |
| `originalLighting` (optional) | `GPUSplatRelightLighting` | Assumed unoccluded capture lighting for ratio mode. Defaults to overhead sun and uniform sky. |

{/* /parameters */}

### `GPUSplatSHRotation`

Rotate the coefficients with the active, right-handed matrix `R` that maps directions
from the source frame to the destination frame. Pack nine column-major float32 values
with `getGPUSplatSHRotationParameterValues({rotation})`. The GPU requires finite entries,
column dot products within `1e-5` of the identity, and a determinant within `1e-5`
of +1. It orthonormalizes the first two accepted columns and derives the third by cross
product. The DC term passes through. Band 1 uses a signed permutation of the rotation.
Bands 2 and 3 use four Gauss–Legendre latitudes and eight evenly spaced azimuths to
integrate the products of the rotated and original basis functions. The integration rule
is exact in real arithmetic, and the GPU evaluates and applies the matrices in float32.
[NIST Gauss quadrature](https://dlmf.nist.gov/3.5#v).

For a similarity `position′ = scale × R × position + translation`, pass the same `R` to
`GPUSplatSHRotation` and move the camera with the same similarity. The host helper
`getSplatRotationMatrixValues(quaternion)` returns row-major values. Pass its elements in
order `[0, 3, 6, 1, 4, 7, 2, 5, 8]` to the rotation packer. Run
[`GPUSplatSelection`](#gpusplatselection) on the source scene with `criteria: {}` and
the matching parameter block. Use its `output.mask` as the rotation's input mask.
Pair the transformed positions and rotated coefficients in `GPUSplatViewColor`, and pass
the rotation's `output.validity` as the color stage's mask. Keep all three invalid counts
to diagnose rejected geometry, coefficients, or evaluation. `GPUSplatTransform` copies
rejected geometry unchanged. When composing without a scene-eligibility mask, pass the
transform's input mask to rotation and reject the composed result if the transform's
`invalidCount` is nonzero.

Rotation writes coefficients in the original packed layout and one validity word per
Gaussian. Masked or invalid rows receive NaN coefficients and zero validity. A rotated
coefficient outside the finite float32 range invalidates its row. If the matrix is
rejected, `output.status.invalidCount` counts every unmasked row.

Both contributors clear the invalid count for empty batches. They use compensated
float32 sums and power-of-two scaling for large coefficients. Individual products retain
float32 precision, and very small terms can underflow. Each aligned storage binding must
fit the device. The packed coefficient column is capped at 128 MiB, allowing up to
11,184,810, 2,796,202, 1,242,756, or 699,050 Gaussians at degrees 0, 1, 2, or 3 respectively.
Allocate all writable views in separate buffers disjoint from the inputs.

Computation lens coverage is pending for both contributors.

{/* parameters: GPUSplatSHRotation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatSHRotation` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatSHRotation`.

- Packer: `getGPUSplatSHRotationParameterValues(settings)`, writes `GPU_SPLAT_SH_ROTATION_PARAMETER_LENGTH` (9) `float32` values.

Parameter-buffer settings packed by `getGPUSplatSHRotationParameterValues`:

| Field | Type | Description |
|---|---|---|
| `rotation` | `ArrayLike<number>` | Nine column-major matrix elements, with no padding. |

{/* /parameters */}

## Image products

### `GPUSplatCoverage`

Measures how much a Gaussian splat scene covers each pixel centre in a perspective, orthographic
or slice frame. Let `alpha = min(0.99, amplitude * exp(-Q / 2))` for the record's conic quadratic
`Q`. For listed rows at or above `minimumAlpha`, the product of `1 - alpha` gives transmittance
and one minus that product gives opacity. The perspective and orthographic walk stops below a
transmittance of `1e-4`. A slice walk includes every qualifying row in the bounded list.

| Prop | Meaning |
| --- | --- |
| `frame` | `GPUSplatFramePort`, such as `frameProducer.port`. Packed record, tile CSR and status contents may change each frame. The camera kind, dimensions, tile size, row count and bound views are fixed when the contributor is constructed. |
| `parameters` | Optional packed two-word float32 view from `getGPUSplatCoverageParameterValues`. Write new thresholds before encoding again. |
| `minimumAlpha` | Fixed fallback for the alpha cutoff when `parameters` is omitted. In `[0, 1]`, default `1 / 255`. |
| `minimumOpacity` | Fixed fallback for validity when `parameters` is omitted. In `[0, 1]`, default `1 / 255`. |
| `maximumTileSplats` | Fixed maximum listed rows per tile visited per pixel. Integer in `[1, 65536]`, default 4096. |
| `output` | Caller-owned packed views with one row per pixel, except for the scalar status. Each output uses a distinct buffer, disjoint from input buffers. |
| `id` | Optional graph node ID prefix. |

All raster views have exactly `width * height` rows in row-major order, with the northern row
first in a nadir grid. The walk uses float32. Invalid, masked and culled splats are already
excluded by the frame.

| Output | Meaning |
| --- | --- |
| `opacity` | Required float32, `1 - transmittance`. Zero for an empty walk. |
| `transmittance` | Optional float32, the product of the alpha complements. One for an empty walk. |
| `alphaSum` | Optional float32 sum of capped contributing alphas. Values can exceed one. For uncapped Gaussian field density on a slice, use `GPUSplatCrossSection`. A centred unit-opacity splat gives `alphaSum = 0.99` and uncapped field density `1`. |
| `count` | Optional uint32 count of contributing rows before termination. |
| `validity` | Optional uint32, one when a positive weight contributed and accumulated opacity reaches `minimumOpacity` before rounding the output raster. An empty walk or a walk with only zero-weight visits is invalid. |
| `status.candidateOverflow` | Required single uint32. One when the frame dropped pairs for capacity or a tile exceeded the walk cap. The contributor writes the bounded raster and rewrites the status every submission. |
| `status.precisionCullCount` | Optional one-row uint32 destination for the frame's precision cull count. The contributor's readable `status` always exposes it and uses graph-owned storage when omitted. |

Each image axis is limited to 8192 pixels and the tile edge to 64 pixels. The walk cap is at most
65536 rows. Bound views must also fit the device's storage binding limit.

```ts
import {
  GPUSplatCoverage,
  GPU_SPLAT_COVERAGE_PARAMETER_LENGTH,
  getGPUSplatCoverageParameterValues
} from '@luma-contributors/analysis/splat-analysis';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPURasterZonalStatistics, makeGPURasterBand, type GPURasterZonalStatisticsProps
} from '@luma-contributors/analysis/raster-analysis';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUSplatFrame} from '@luma-contributors/analysis/splat-analysis';

declare const graph: GPUCommandGraph;
declare const frameProducer: GPUSplatFrame;
declare const opacity: GraphDataView<'float32'>;
declare const validity: GraphDataView<'uint32'>;
declare const candidateOverflow: GraphDataView<'uint32'>;
declare const grid: GPURasterZonalStatisticsProps['grid']; // Original north-up nadir grid.
declare const zones: GraphDataView<'uint32'>; // Zone IDs in the same row order.
declare const zoneCapacity: number;
declare const opacityMeans: GraphDataView<'float32'>;
declare const incomplete: GraphDataView<'uint32'>;

// frameProducer and the caller-owned opacity, validity and status views belong to graph.
const coverageParameters = new GPUParameterBuffer(graph.device, {
  id: 'coverage-parameters',
  format: 'float32',
  length: GPU_SPLAT_COVERAGE_PARAMETER_LENGTH,
  values: getGPUSplatCoverageParameterValues({minimumOpacity: 0.2})
});
graph.add(frameProducer);
const coverage = new GPUSplatCoverage({
  frame: frameProducer.port,
  parameters: coverageParameters.importToGraph(graph),
  output: {opacity, validity, status: {candidateOverflow}}
});
graph.add(coverage);
graph.add(new GPURasterZonalStatistics({
  grid, zones, zoneCapacity,
  values: makeGPURasterBand(opacity, grid, {validity}),
  incompleteSources: [coverage.status.candidateOverflow, coverage.status.precisionCullCount],
  output: {mean: opacityMeans, status: {incomplete}}
}));
```

A pixel can stay valid after a splat was dropped. Zonal statistics uses the two readable loss
views to mark the submission incomplete and suppress partial summaries. Coverage and depth or
elevation products can consume the same frame. Pass the opacity band to `GPURasterProfile` for
transect samples and check Coverage's readable status alongside the samples. To use `alphaSum`
as a raster band, label it as capped alpha sum and carry its validity. Terrain contributors that
need elevations should use the DSM derived from the same frame.

{/* parameters: GPUSplatCoverage generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatCoverage` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatCoverage`.

- Packer: `getGPUSplatCoverageParameterValues(settings?)`, writes `GPU_SPLAT_COVERAGE_PARAMETER_LENGTH` (2) `float32` values.

Parameter-buffer settings packed by `getGPUSplatCoverageParameterValues`:

| Field | Type | Description |
|---|---|---|
| `minimumAlpha` (optional) | `number` | Smallest contributing alpha, in [0, 1]. Defaults to 1 / 255. |
| `minimumOpacity` (optional) | `number` | Smallest valid accumulated opacity, in [0, 1]. One never passes. Defaults to 1 / 255. |

{/* /parameters */}

### `GPUSplatDepth`

Which depth represents the visible material through each image pixel? Request a smooth blending-weight
mean, the median opacity crossing, a configurable first-surface crossing, or the depth of the dominant
contributor. The contributor evaluates pixel centres, using `weight = T * alpha` with `T` the
transmittance before each splat. All depths use float32 scene length units. See
[`GPUSplatDepthVariance`](#gpusplatdepthvariance) for layer counts and ambiguity.

| Prop | Meaning |
| --- | --- |
| `frame` | `GPUSplatFrame.port` from a perspective or orthographic frame. Frame loss is conveyed by `frame.status.overflow` and `frame.status.precisionCullCount`. Depth rejects unsupported status fields such as `complete`, `candidateOverflow`, and `unresolvedCount` at construction. |
| `splatDepth` | Compile-time sample definition. `'center'` uses centre camera z and is the default. `'ray-maximum'` uses the position of peak density along the pixel ray and falls back to centre depth when the float32 quotient is unusable. |
| `scene` | Required with `'ray-maximum'`. Pass the original packed scene in the same row order as the frame. |
| `depthKind` | Compile-time `'z'` camera depth, the default, or perspective-only `'range'` for signed distance along the pixel ray. Forward peaks have positive range. |
| `parameters` | Optional per-frame float32 view packed by `getGPUSplatDepthParameterValues`. The view takes precedence over literal thresholds and has three words. |
| `minimumAlpha` | Smallest listed alpha to composite, from 0 to 1. Default 1/255. |
| `minimumOpacity` | Final opacity threshold for all four depth products, in [0, 1]. Default 1/255. |
| `firstSurfaceOpacity` | Accumulated opacity threshold for the first surface, from 0 to 1. Default 0.5. |
| `maximumTileSplats` | Compile-time cap on the tile's list prefix, default 4,096. |
| `id`, `spatialContext` | Optional graph ID and local linear Cartesian context, defaulting to native planar. Keep scene coordinates near the origin for precision. |
| `output` | Caller-owned destinations. Supply at least one depth product and the required status map. Use a different buffer for every output. |

| Output | Meaning |
| --- | --- |
| `expected` | `sum(weight * depth) / sum(weight)` with a usable divisor. |
| `median` | Depth of the first contributing row where transmittance after that row is at most 0.5. |
| `firstSurface` | Depth of the first contributing row where accumulated opacity reaches `firstSurfaceOpacity`. |
| `maximumWeight` | Depth of the largest positive blending weight. A two-word tie keeps the earlier row in frame order. |
| Each product's `depth` and `validity` | Packed float32 depth and uint32 validity, each with `width * height` rows, row zero at the top. An invalid pixel has depth and validity zero. A valid pixel has validity one. |
| `port.<product>` | Typed descriptor for each requested product. Carries the same views, the product's `statistic` of type `GPUSplatDepthStatistic`, `depthKind`, `splatDepth`, `cameraKind`, `cameraParameters`, `width`, `height`, and the shared `status`. |
| `status.candidateOverflow` | Required uint32 scalar. One when the frame dropped pairs for capacity or a tile exceeded the walk cap, zero otherwise. |
| `status.precisionCullCount` | Optional one-row uint32 destination for the frame's precision cull count. Depth ports always expose the count and use graph-owned storage when omitted. |
| `status.invalidCount` | Optional uint32 scalar. Copies the frame's count of invalid unmasked splats. Requires `frame.status.invalidCount`. |

A depth product known to be present in `output` has a required descriptor on `port`. For example,
when the constructor receives an `expected` raster, pass `depth.port.expected` directly to
`GPUSplatNormals` with `method: 'depth'`. A product that may be absent from a dynamic selection
remains optional on the port.

Each image axis accepts 1–8,192 pixels. The tile edge accepts 1–64 pixels and the per-tile walk
cap accepts 1–65,536 rows. Masked, invalid and culled rows contribute nothing. All four products
require a positive-weight visit and final accumulated opacity at least `minimumOpacity`.
Candidate loss is
reported even where a product could terminate early. The scratch binding needs
`4 * width * height * requestedProductCount` bytes. Aligned ranges used by a dispatch must fit the device
storage binding limit.

For example, a single centred splat of alpha 0.625 crosses the 0.5 median and first-surface
thresholds but yields four invalid depth samples at `minimumOpacity: 0.75`.

```ts
import {GPUSplatDepth} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUSplatFrame} from '@luma-contributors/analysis/splat-analysis';

declare const graph: GPUCommandGraph;
declare const frame: GPUSplatFrame;
declare const medianDepth: GraphDataView<'float32'>;
declare const medianValidity: GraphDataView<'uint32'>;
declare const candidateOverflow: GraphDataView<'uint32'>;

graph.add(frame);
graph.add(new GPUSplatDepth({
  frame: frame.port,
  output: {
    median: {depth: medianDepth, validity: medianValidity},
    status: {candidateOverflow}
  }
}));
```

Use the descriptor to identify the units before connecting to `GPUSplatDepthToPointCloud`,
`GPUSplatTSDFFusion`, or the depth-raster mode of `GPUSplatNormals`. Perspective reconstruction
requires positive camera z, so convert range explicitly where supported and exclude mathematically
valid nonpositive peaks from observation products. Signed orthographic z is usable.

For a nadir frame, `GPUSplatToDSM` and `GPUSplatElevationProfile` share the first-surface threshold
0.5 and minimum opacity 1/255. Their default sampling is ray maximum. Select `splatDepth: 'ray-maximum'`,
`depthKind: 'z'` and pass the same scene to match their sampling in Depth. The terrain products convert
camera z to elevation with `topElevation - depth`. Match the alpha, opacity and tile-walk
settings when comparing validity.

With orthographic zero-low-pass projection, individual alphas agree with `GPUSplatRaycast` for
rows eligible in both walks. The frame bounds centre z and evaluates listed splats throughout
conservative tiles. Raycast instead tests peak distance and the response's Mahalanobis support.
Depth uses frame centre order. Raycast uses peak-distance order. Match both eligibility and order
before comparing composed depths.

{/* parameters: GPUSplatDepth generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatDepth` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatDepth`.

- Packer: `getGPUSplatDepthParameterValues(settings?, id?)`, writes `GPU_SPLAT_DEPTH_PARAMETER_LENGTH` (3) `float32` values.
  - `id` (`unknown`)

Parameter-buffer settings packed by `getGPUSplatDepthParameterValues`:

| Field | Type | Description |
|---|---|---|
| `minimumAlpha` (optional) | `number` | Smallest contributing alpha, in [0, 1]. Defaults to 1 / 255. |
| `minimumOpacity` (optional) | `number` | Smallest final accumulated opacity for any valid depth, in [0, 1]. Defaults to 1 / 255. |
| `firstSurfaceOpacity` (optional) | `number` | Accumulated opacity at the first surface, in [0, 1]. Defaults to 0.5. |

{/* /parameters */}

### `GPUSplatNormals`

Which direction does the visible surface face? The covariance method orients each splat's shortest
axis toward the camera, then normalizes its front-to-back weighted sum, `normalize(sum(T_i *
alpha_i * axis_i))`. The depth method unprojects adjacent depth samples and normalizes their
rightward and downward cross product, with the sign facing the camera. Both return float32
vectors.

| Prop | Meaning |
| --- | --- |
| `method` | Fixed `'covariance'` or `'depth'`. |
| `space` | Fixed `'camera'` or `'scene'`. Camera axes are x right, y down and z forward. Scene space uses the transpose of the view rotation. |
| `frame`, `scene` | Covariance inputs. Pass `frameProducer.port` and the same packed scene used to create it. Perspective and orthographic projection kinds are accepted. Frame loss is conveyed by `frame.status.overflow` and `frame.status.precisionCullCount`. The constructor rejects unsupported status fields, including inherited ones. |
| `maximumTileSplats` | Fixed covariance walk cap, integer in [1, 65536]. Defaults to 4096. |
| `minimumAlpha`, `minimumOpacity` | Literal covariance cutoffs in [0, 1]. Both default to 1 / 255. Opacity validity compares the unrounded accumulation and requires a positive-weight visit. |
| `maximumSphericity` | Literal covariance eligibility cutoff for the ratio of shortest to longest scale, in [0, 1]. Defaults to 1. More spherical splats still affect opacity. |
| `depthRaster` | Depth-method input. Pass a `GPUSplatDepthRasterPort` such as `depthProducer.port.expected` after requesting that product. The port supplies z/range units, the live camera, dimensions and validity. Its status must include `candidateOverflow` and `precisionCullCount`. A z port requires an output `status.candidateOverflow` view. Range is rejected. |
| `depth`, `validity`, `depthKind` | Raw alternative to `depthRaster`. Supply packed float32 camera z, a uint32 sample mask and explicit `depthKind: 'z'`. A nonzero mask marks a candidate sample. Perspective observations require positive z. Signed orthographic z is accepted. |
| `width`, `height`, `cameraKind`, `cameraParameters` | Raw depth metadata. Fixed raster dimensions and projection kind, with per-frame packed camera numbers from `getGPUSplatCameraParameterValues`. |
| `discontinuityThreshold` | Literal depth cutoff on absolute depth change divided by absolute centre depth. A finite nonnegative value enables the test. Omission disables it. |
| `depthStatus` | Optional upstream status map for raw depth. Nonzero `overflow`, `candidateOverflow` or `precisionCullCount`, or zero `complete`, signals loss. Supply an output `status.candidateOverflow` view when passing a loss view. The constructor rejects a separate `depthStatus` alongside a typed `depthRaster`. Put loss views in `depthRaster.status` on that route. |
| `parameters` | Optional packed four-word float32 view from `getGPUSplatNormalsParameterValues`. Write new settings before encoding again. Its values take precedence over literal settings. |
| `output` | Caller-owned raster and status views. Give each output a separate buffer disjoint from all input buffers. |
| `id`, `spatialContext` | Optional node prefix and local planar spatial context. |

| Output | Meaning |
| --- | --- |
| `normals` | Packed float32x3, one row per pixel, row 0 on top. Invalid entries contain (0, 0, 0). |
| `validity` | Packed uint32, one per valid normal and zero elsewhere. Covariance requires positive contributed weight, sufficient opacity and a non-cancelling blend. Depth needs a usable centre and at least one usable neighbour on each axis. |
| `status.candidateOverflow` | One uint32 row, rewritten every run. Covariance reports frame capacity, projection precision or tile-cap loss. The depth route checks nonzero `overflow`, `candidateOverflow` or `precisionCullCount`, and zero `complete` on the descriptor's status or the raw `depthStatus`. A requested output flag is zero when no supplied evidence indicates loss. |

Limits are 8192 pixels on each axis, 64 pixels on each tile edge and 65536 listed rows per
covariance walk. Packed inputs, outputs and the temporary oriented-normal column must fit the
device's storage-binding limits. Use local scene coordinates for float32 precision.

```ts
import {GPUSplatNormals} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUSplatFrame, GPUSplatScene} from '@luma-contributors/analysis/splat-analysis';

declare const graph: GPUCommandGraph;
declare const frameProducer: GPUSplatFrame;
declare const scene: GPUSplatScene;
declare const normals: GraphDataView<'float32x3'>;
declare const validity: GraphDataView<'uint32'>;
declare const candidateOverflow: GraphDataView<'uint32'>;

graph.add(frameProducer);
graph.add(new GPUSplatNormals({
  method: 'covariance',
  space: 'scene',
  frame: frameProducer.port,
  scene,
  output: {normals, validity, status: {candidateOverflow}}
}));
```

The covariance method can share a frame with `GPUSplatDepth`, `GPUSplatCoverage` and other image
products. Pass a requested z product descriptor from `GPUSplatDepth.port` directly to the depth
method. The normal raster, its validity raster and its candidate-loss status are exposed
separately for downstream point extraction. The terrain slope and aspect contributors can use the
matching `GPUSplatToDSM` elevation and validity rasters on the same nadir grid.

{/* parameters: GPUSplatNormals generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatNormals` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatNormals`.

- Packer: `getGPUSplatNormalsParameterValues(settings?, id?)`, writes `GPU_SPLAT_NORMALS_PARAMETER_LENGTH` (4) `float32` values.
  - `id` (`string`)

Parameter-buffer settings packed by `getGPUSplatNormalsParameterValues`:

| Field | Type | Description |
|---|---|---|
| `minimumAlpha` (optional) | `number` | Covariance: smallest contributing alpha in [0, 1]. Default 1 / 255. |
| `minimumOpacity` (optional) | `number` | Covariance: smallest valid accumulated opacity in [0, 1]. Default 1 / 255. |
| `maximumSphericity` (optional) | `number` | Covariance: largest eligible shortest-to-longest scale ratio in [0, 1]. Default 1. |
| `discontinuityThreshold` (optional) | `number` | Depth: maximum absolute depth change divided by the centre's absolute depth. Omit to disable. |

{/* /parameters */}

### `GPUSplatDepthVariance`

Where along the camera's rays do splats agree on depth? A narrow interval and small dispersion
indicate that most opacity is concentrated in a shallow depth band. Multiple substantial layers or
a thin front layer are reported in the ambiguity raster.

Splats are composited in ascending centre depth. For blending weights `w` and depths `d`, the
weighted population variance is `sum(w * (d - mean)^2) / sum(w)` with `mean = sum(w * d) /
sum(w)`. The central interval uses discrete thresholds at 16% and 84% of the opacity reached by
the bounded walk. The comparisons retain both transparency words. Ray-maximum depths can reverse
the order of corrected samples, so the signed interval can be negative. Float32 online moments use
depth offsets from the first contributing row. At depth 1000 the record spacing is about 0.000061
scene units.

Layers group consecutive eligible visits in walk order, which sorts by centre depth with
ties by scene row. An absolute gap strictly above `layerGap` separates layers. Reversing
two eligible samples preserves the count. With three or more non-monotonic ray-maximum
samples, reordering visits can change the count and the layer-based ambiguity flags.

| Prop | Meaning |
| --- | --- |
| `frame` | Required `GPUSplatFrame.port` from a perspective or orthographic camera in a local Cartesian scene. Its shape and views are fixed and their contents may change. Frame loss is conveyed by `frame.status.overflow` and `frame.status.precisionCullCount`. Construction rejects unsupported status fields, including `complete`, `candidateOverflow` and `unresolvedCount`. |
| `splatDepth` | Compile-time `'center'` (default) or `'ray-maximum'`. Ray maximum uses the Gaussian peak along the pixel ray. An unresolved positive-weight sample makes the pixel invalid and sets `NUMERICAL_FAILURE`. |
| `scene` | Original packed scene in frame row order. Required for ray maximum and omitted for centre sampling. |
| `depthKind` | Compile-time `'z'` (default) or perspective-only `'range'`. Range scales each signed z sample by the length of the z-normalized pixel ray. |
| `spatialContext` | Local planar coordinates and native linear metric. |
| `output` | Required fixed caller-owned views. Request at least one of variance, standard deviation, interval, layer count or ambiguity, plus validity and both statuses. Use distinct buffers. |
| `parameters` | Optional eight-word packed float32 threshold view. Use `getGPUSplatDepthVarianceParameterValues` and update its contents between submissions. When present it determines all thresholds. |
| `minimumAlpha` | Smallest contributing alpha. Default `1 / 255`, range `[0, 1]`. |
| `minimumOpacity` | Smallest valid final opacity. Default `1 / 255`, range `[0, 1]`. |
| `layerGap` | An absolute gap strictly above this size starts a layer. Default 0.25 scene units, nonnegative. |
| `layerMinimumWeight` | Smallest blending weight that can define or contribute to a layer, inclusive. The comparison uses both weight words. Default `1 / 255`, range `[0, 1]`. |
| `floaterMaximumWeight` | First-layer fraction must be strictly below this value to flag a floater. Default 0.1, range `[0, 1]`. |
| `surfaceMinimumWeight` | Two layer fractions must strictly exceed this value to flag multiple surfaces. Default 0.2, range `[0, 1]`. |
| `maximumStandardDeviation` | Absolute dispersion threshold. Default 2 scene units, nonnegative. |
| `maximumRelativeStandardDeviation` | Dispersion threshold as a fraction of absolute mean depth. Default 0.5, nonnegative. At zero mean any positive deviation meets the strict test. |
| `maximumTileSplats` | Compile-time cap on listed rows inspected per pixel per pass. Default 4096, range `[1, 65536]`. |
| `id` | Optional contributor and graph node ID prefix. |

Use the threshold fields as arguments to the parameter packer for per-frame updates. Literal
thresholds on the constructor supply fixed defaults when the parameter view is omitted. The frame
excludes masked, invalid and culled rows. Slice frames are rejected.

| Output | Format | Meaning |
| --- | --- | --- |
| `variance` | `float32` | Population variance in squared scene units. |
| `standardDeviation` | `float32` | Square root of the variance, in scene units. |
| `interval` | `float32` | `d84 - d16` in scene units. Each quantile takes the first positive-weight sample where accumulated opacity meets its share of final opacity. The walk retains centre-depth ordering. |
| `layerCount` | `uint32` | Number of layers in the walk. |
| `ambiguity` | `uint32` | `LOW_OPACITY` (1), `FLOATER` (2), `MULTIPLE_SURFACES` (4), `HIGH_DISPERSION` (8), `TRUNCATED` (16) and `NUMERICAL_FAILURE` (32), combined as a bit set. Both dispersion comparisons are strict, and either can set the bit. |
| `validity` | `uint32` | Required. One for positive weight and usable statistics at or above minimum opacity. Invalid samples write zero to statistics and layer count while ambiguity reports the flags. |
| `status.ambiguousCount` | One `uint32` | Number of pixels with any ambiguity flag besides `LOW_OPACITY`. |
| `status.candidateOverflow` | One `uint32` | One if the frame reports pair capacity loss or precision culls, or if a tile exceeded the walk cap. A pixel gets `TRUNCATED` if its walk would have continued beyond the cap. |
| `port` | Frozen descriptor | Carries the raster views, validity, status, `depthKind`, `splatDepth`, `cameraKind`, `cameraParameters`, `width` and `height`. With `output.variance`, the type is `GPUSplatDepthVariancePort` and `variance` is a float32 view. Otherwise the descriptor has `variance: null`. |

Rasters are single packed `width * height` views in row-major order, with row 0 at the top. The
image axes are capped at 8192 pixels and tile edges at 64 pixels. Each caller-owned view and each
per-pixel scratch binding must fit the device. Results from truncated prefixes retain their value
and loss diagnostics.

```ts
import {GPUSplatDepthVariance, GPU_SPLAT_DEPTH_VARIANCE_PARAMETER_LENGTH, getGPUSplatDepthVarianceParameterValues} from '@luma-contributors/analysis/splat-analysis';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUSplatFrame} from '@luma-contributors/analysis/splat-analysis';

declare const graph: GPUCommandGraph;
declare const frame: GPUSplatFrame;
declare const variance: GraphDataView<'float32'>;
declare const validity: GraphDataView<'uint32'>;
declare const ambiguousCount: GraphDataView<'uint32'>;
declare const candidateOverflow: GraphDataView<'uint32'>;

const thresholds = new GPUParameterBuffer(graph.device, {
  id: 'depth-confidence-settings',
  format: 'float32',
  length: GPU_SPLAT_DEPTH_VARIANCE_PARAMETER_LENGTH,
  values: getGPUSplatDepthVarianceParameterValues({layerGap: 0.5})
});
const dispersion = new GPUSplatDepthVariance({
  frame: frame.port,
  parameters: thresholds.importToGraph(graph),
  output: {variance, validity, status: {ambiguousCount, candidateOverflow}}
});
graph.add(dispersion);
const varianceRaster: import('@luma-contributors/analysis/splat-analysis').GPUSplatDepthVariancePort =
  dispersion.port;
```

Use the same frame, sampling mode, units and compositing settings for a surface raster and its
dispersion. The default matches centre-z `GPUSplatDepth`. To match the default nadir
`GPUSplatToDSM`, set `splatDepth: 'ray-maximum'` and use the original scene with `depthKind: 'z'`.
`varianceRaster` exposes the selected semantics and original views so callers can compare them before
passing each epoch's variance, validity and loss evidence to `GPUSplatChangeDetection`. A nadir
grid also lets raster zonal statistics or profile analysis summarize dispersion using the grid
affine and validity band.

{/* parameters: GPUSplatDepthVariance generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatDepthVariance` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatDepthVariance`.

- Packer: `getGPUSplatDepthVarianceParameterValues(settings?)`, writes `GPU_SPLAT_DEPTH_VARIANCE_PARAMETER_LENGTH` (8) `float32` values.

Parameter-buffer settings packed by `getGPUSplatDepthVarianceParameterValues`:

| Field | Type | Description |
|---|---|---|
| `minimumAlpha` (optional) | `number` | Smallest contributing alpha in [0, 1]. Default 1 / 255. |
| `minimumOpacity` (optional) | `number` | Smallest valid opacity in [0, 1]. Default 1 / 255. |
| `layerGap` (optional) | `number` | An absolute gap strictly above this value starts a new layer. Default 0.25 scene units. |
| `layerMinimumWeight` (optional) | `number` | Smallest blending weight eligible for layering, in [0, 1]. Default 1 / 255. |
| `floaterMaximumWeight` (optional) | `number` | A first layer below this fraction of total blending weight is a floater, in [0, 1]. Default 0.1. |
| `surfaceMinimumWeight` (optional) | `number` | Each of two layers must exceed this fraction of total blending weight, in [0, 1]. Default 0.2. |
| `maximumStandardDeviation` (optional) | `number` | Absolute standard deviation above which depth is flagged. Default 2 scene units. |
| `maximumRelativeStandardDeviation` (optional) | `number` | Standard deviation above this fraction of absolute mean depth is flagged. Default 0.5, nonnegative. |

{/* /parameters */}

### `GPUSplatAttributeRaster`


Answers which splat contributes the most to each pixel and what attribute value is visible there.
Perspective and orthographic frames use front-to-back weights `w = T * alpha`, with initial
transmittance `T = 1` and an early stop below `1e-4`. Slice frames use `w = alpha` and visit the
entire bounded tile list. All alphas are capped at `0.99`. Validity requires a positive-weight
visit and compares accumulated opacity with `minimumOpacity` using two-word transparency.
Semantic confidence is the fraction of all weight contributed by the dominant row's class.

Each component accumulates `sum(w * attribute)` over finite tuples in tile visit order. Ordinary
components retain the existing product expression and native division. A source magnitude above
`2^111` switches that component to the [cross-section accumulator's extreme path](#gpusplatcrosssection)
while keeping the ordinary prefix. This path rounds each product before addition and uses a second
correction word to retain rounding lost by the primary correction. Opacity normalization divides by
the sum of the contributing finite tuples' weights before restoring scale. Extreme mixed-sign
components use integer nearest-even rounding when the quotient operands and result are normal
float32 values.

For example, the ordered weighted terms `[2^111, 1, 2^25, -2^111, -2^25]` have a premultiplied
sum of `1` and, with total contributing weight `31/32`, a normalized result of `fround(32/31)`.
Product rounding and the finite precision of the correction words can still lose smaller
residuals. An out-of-range premultiplied result writes a zero tuple and sets validity bit 2.

For slice density, `GPUSplatCoverage.output.alphaSum` sums capped alphas.
`GPUSplatCrossSection.output.fieldDensity` sums uncapped Gaussian values and its
`dominantFieldRows` and `dominantFieldSemanticIds` follow the uncapped field. AttributeRaster's
`dominantRows` and `dominantSemanticIds` follow capped alpha and may select a different splat.

| Prop | Meaning |
| --- | --- |
| `frame` | `GPUSplatFramePort`. The camera kind, image dimensions, tile edge, row count and view identities are compile-time. Frame contents are per-frame. Frame loss is conveyed by `frame.status.overflow` and `frame.status.precisionCullCount`. Construction rejects unsupported status views such as `complete`, `candidateOverflow` and `unresolvedCount`, including inherited views. |
| `attribute`, `components` | Optional packed attribute with one tuple per scene row, paired with `output.values`. Tuple width is one to four, default one, and is compile-time. Contents are per-frame. |
| `normalization` | Fixed mode. `'opacity'` gives a weighted mean and `'none'` gives a premultiplied sum. Default `'opacity'`. |
| `scene` | Required when writing `dominantSemanticIds`. Only the packed per-row uint32 `semanticIds` column is read. Its contents are per-frame. |
| `parameters` | Optional packed two-word float32 view from `getGPUSplatAttributeRasterParameterValues`. Rewrite before encoding to change the thresholds without rebuilding. |
| `minimumAlpha`, `minimumOpacity` | Initial settings for graph-owned storage when `parameters` is omitted. Each is in `[0, 1]` and defaults to `1 / 255`. A cutoff of one never admits a pixel because the finite walk uses capped alphas. |
| `maximumTileSplats` | Compile-time traversal cap per pixel and pass. Integer in `[1, 65536]`, default 4096. |
| `output` | Compile-time output selection and view identities. Select at least one of `values`, `dominantRows` or `dominantSemanticIds`. Each output uses a separate buffer disjoint from input buffers. |
| `id` | Optional compile-time graph node ID prefix. |

Rasters contain `width * height` packed rows in row-major order, with row 0 at the top. The frame
excludes invalid, masked and culled scene rows.

| Output | Meaning |
| --- | --- |
| `values` | Same packed float32 format as the input attribute. Zero below minimum opacity, with no usable attribute weight, or when blending is nonfinite. |
| `valueValidity` | Optional binary uint32 mask, requires `values`. One for usable blends, including measured zero and blends that skipped some tuples. Zero for invalid opacity, absent usable weight or nonfinite results. |
| `dominantRows` | Optional uint32 scene row. Largest positive two-word weight wins, with depth (absolute plane distance for slices) and then row index resolving ties. Missing is `0xffffffff`. |
| `dominantSemanticIds` | Optional uint32 class ID of the dominant row. Missing row or class is `0xffffffff`. |
| `semanticWeight` | Optional float32 class confidence. Requires `dominantSemanticIds` and a second bounded traversal. Zero when the dominant class is absent. |
| `validity` | Required uint32. Zero without positive weight or below minimum opacity. Bit 0 marks valid opacity, bit 1 marks skipped nonfinite attribute tuples, bit 2 marks a nonfinite value result, and bit 3 marks a requested attribute with no usable weight. |
| `status.candidateOverflow` | Required single uint32. Rewritten every run. One when the frame signals pair or projection loss or a tile exceeds the walk cap. Bounded results are still written. |

Each image axis is limited to 8192 pixels, each tile edge to 64 pixels and each traversal to 65536
listed rows per tile. Packed attributes contain up to four components. View sizes also depend on
the device's maximum storage binding size.

```ts
import {GPUSplatAttributeRaster} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUSplatFrame} from '@luma-contributors/analysis/splat-analysis';

declare const graph: GPUCommandGraph;
declare const frameProducer: GPUSplatFrame;
declare const changeScoreBySplat: GraphDataView<'float32'>;
declare const changeScoreByPixel: GraphDataView<'float32'>;
declare const validity: GraphDataView<'uint32'>;
declare const candidateOverflow: GraphDataView<'uint32'>;

// frameProducer belongs to graph. The attribute, value, validity and status views are caller-owned.
graph.add(frameProducer);
graph.add(new GPUSplatAttributeRaster({
  frame: frameProducer.port,
  attribute: changeScoreBySplat,
  output: {
    values: changeScoreByPixel,
    validity,
    status: {candidateOverflow}
  }
}));
```

Feed per-splat metrics to `attribute` in frame row order. For a nadir frame, combine the scalar
`values` with the original grid and pass `valueValidity` as the band validity for
`GPURasterProfile` or `GPURasterZonalStatistics`. The mask preserves partially observed blends and
measured zeros while excluding missing-value fills from counts and means. Pass
`status.candidateOverflow` to zonal statistics through `incompleteSources` with its
`status.incomplete` output wired. For semantic classification, use the dominant IDs with the
opacity `validity` and no-class value `0xffffffff`. Run `GPUSplatToDSM` on the same frame for
terrain stages that require elevation.

{/* parameters: GPUSplatAttributeRaster generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatAttributeRaster` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatAttributeRaster`.

- Packer: `getGPUSplatAttributeRasterParameterValues(settings?)`, writes `GPU_SPLAT_ATTRIBUTE_RASTER_PARAMETER_LENGTH` (2) `float32` values.

Parameter-buffer settings packed by `getGPUSplatAttributeRasterParameterValues`:

| Field | Type | Description |
|---|---|---|
| `minimumAlpha` (optional) | `number` | Smallest qualifying alpha, in [0, 1]. Defaults to 1 / 255. |
| `minimumOpacity` (optional) | `number` | Smallest valid accumulated opacity, in [0, 1]. Defaults to 1 / 255. |

{/* /parameters */}

### `GPUSplatContribution`

Which Gaussians matter to this set of camera views? At each pixel centre the contributor follows
the frame's bounded compositing walk. A visited splat carries weight `w = T * alpha`, where `T` is
the transmittance before that splat. Perspective and orthographic walks stop when `T < 1e-4`.
Slice walks use `w = alpha` for every eligible visit within the cap. Each scene row receives the
sum, visit count and maximum of its weights over the submitted pixels. The sum uses deterministic
fixed-point accumulation with float32 publication. If `h` is the bit length of the total submitted
pixel count and `n` is the row's visit count, rounding contributes at most `n * 2^(h - 96)`
absolute error before float32 publication. A single visit publishes the exact float32 weight. A
longer sum is at least the largest visit. Thresholds compare against the published values, so
rounding can affect the mask near a cutoff. Replaying identical inputs on the same device gives
identical bits.

| Prop | Meaning |
| --- | --- |
| `frame` | Required `GPUSplatFramePort` of the scene. View identities, camera kind, image and tile shape, and row count are fixed. View contents may change each submission. Frame loss is conveyed by `frame.status.overflow` and `frame.status.precisionCullCount`. Construction rejects unsupported status fields such as `complete`, `candidateOverflow`, and `unresolvedCount`, including inherited fields. |
| `scene` | Required packed `GPUSplatScene` shared by all frames, in the same row order. Its mask and Gaussian columns determine row eligibility. |
| `spatialContext` | Optional local Cartesian context. Defaults to planar coordinates and native units. |
| `accumulate`, `additionalFrames` | Fixed settings. Enable `accumulate` and supply the additional frame ports for a batch. Dimensions and cameras may vary by frame. |
| `parameters` | Optional packed three-word float32 view from `getGPUSplatContributionParameterValues`. Update its contents before the next submission. It overrides the three threshold props. When omitted, a copy node uploads them to a graph-owned view. |
| `minimumAlpha` | Fixed threshold when `parameters` is absent. In `[0, 1]`, default `1 / 255`. |
| `minimumWeight` | Fixed minimum sum when `parameters` is absent. Finite and nonnegative, default `1 / 255`. |
| `minimumMaximumWeight` | Fixed minimum maximum when `parameters` is absent. In `[0, 1]`, default zero. |
| `maximumTileSplats` | Fixed cap on listed rows inspected at one pixel. Integer in `[1, 65536]`, default 4096. |
| `output` | Required caller-owned views. Use a separate buffer for each output and keep output buffers separate from inputs. |
| `id` | Optional graph node ID prefix. |

| Output | Meaning |
| --- | --- |
| `weights` | Float32 per row, `sum(w)`, in pixel units across the batch. |
| `pixelCounts` | Uint32 per row, counts visits with `alpha >= minimumAlpha` reached before termination. A pixel in each view is a separate observation. |
| `maximumWeights` | Float32 per row, greatest weight of any visit. |
| `mask` | Uint32 per row. With complete candidates, 1 for eligible rows whose sum and maximum both meet their thresholds. With candidate loss, 1 for every eligible row. |
| `status.keptCount` | One uint32, number of ones in `mask`. All columns remain in scene order. |
| `status.candidateOverflow` | One uint32. One if any frame reports pair capacity loss or precision culls, or any tile exceeds the walk cap. Scores describe only the visited candidates. |

The three metrics are zero for rows without a visit. The mask and all metrics are zero for masked
or invalid scene rows. With complete candidates, a valid row with no visits is kept only when both
pruning thresholds are zero. Scratch and all outputs are rewritten on every submission. Zero pair
capacity is supported, including a zero-length view at the end of its buffer.

Each axis is limited to 8192 pixels, the tile edge to 64 pixels and each walk to 65536 listed
splats per tile. A batch takes up to 64 frames, 4294967295 combined pixels and 4194304 scene rows,
subject to device storage limits. `estimatedCommandNodeCount` includes one loss publisher per
frame, one walk per frame with available pair capacity and scene rows, and one tile-loss check per
frame whose tiles may exceed the cap. Nonempty scenes add scratch initialization and row
publication, plus one settings upload when `parameters` is omitted. Every graph also has a
kept-row reduction, or one clear if empty, and batches of multiple frames have a two-node loss
reduction.

```ts
import {GPUSplatContribution} from '@luma-contributors/analysis/splat-analysis';
import {createTransientView} from '@luma.gl/graph/api';
import type {GPUCommandGraph} from '@luma.gl/graph/api';
import type {GPUSplatFrame, GPUSplatScene} from '@luma-contributors/analysis/splat-analysis';

declare const graph: GPUCommandGraph;
declare const frameProducer: GPUSplatFrame;
declare const scene: GPUSplatScene;

// graph already contains frameProducer, built with scene.
const rows = scene.positions.length;
const pruneMask = createTransientView(graph, 'keep-splat', 'uint32', rows);
const score = new GPUSplatContribution({
  frame: frameProducer.port,
  scene,
  minimumWeight: 0.25,
  output: {
    weights: createTransientView(graph, 'splat-weight', 'float32', rows),
    pixelCounts: createTransientView(graph, 'splat-visits', 'uint32', rows),
    maximumWeights: createTransientView(graph, 'splat-max-weight', 'float32', rows),
    mask: pruneMask,
    status: {
      keptCount: createTransientView(graph, 'splat-kept-count', 'uint32', 1),
      candidateOverflow: createTransientView(graph, 'splat-loss', 'uint32', 1)
    }
  }
});
graph.add(score);
```

Use the result's `mask` as `scene.mask` in a downstream `GPUSplatFrame`, `GPUSplatSelection` or
`GPUSplatVoxelMerge`. The mask carries the keep decisions. Read `candidateOverflow` from
Contribution if you need to know whether its scores are partial. Per-splat scores need a
projection or attribute rasterization step before raster or terrain contributors consume them.

{/* parameters: GPUSplatContribution generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatContribution` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatContribution`.

- Packer: `getGPUSplatContributionParameterValues(settings?, id?)`, writes `GPU_SPLAT_CONTRIBUTION_PARAMETER_LENGTH` (3) `float32` values.
  - `id` (`unknown`)

Parameter-buffer settings packed by `getGPUSplatContributionParameterValues`:

| Field | Type | Description |
|---|---|---|
| `minimumAlpha` (optional) | `number` | Smallest contributing alpha, in [0, 1]. Defaults to 1 / 255. |
| `minimumWeight` (optional) | `number` | Smallest summed blending weight in pixel units, finite and nonnegative. Defaults to 1 / 255. |
| `minimumMaximumWeight` (optional) | `number` | Smallest maximum blending weight, in [0, 1]. Defaults to zero. |

{/* /parameters */}


### `GPUSplatFeatureLifting`

Lift image features or foreground masks into a Gaussian scene. Build one [`GPUSplatFrame`](#gpusplatframe)
per calibrated perspective or orthographic camera. Supply each frame port and the corresponding
top-left, row-major image values for that exact image and crop. All frames must retain the same
Gaussian row order. Each usable pixel transfers its value with the front-to-back compositing
weight `transmittance * alpha`, as in [`GPUSplatDepth`](#gpusplatdepth).

| Mode | Pixel input | Scene-row result |
| --- | --- | --- |
| `feature` | A packed float32 vector per pixel, with contiguous channels and the same `featureCount` in every view. The packed `query` uses the same embedding basis. | `mean` stores contiguous channels for each Gaussian. `scores` are cosine similarities. A score at or above `minimumSimilarity` (default 0.5) gives label 1. |
| `mask` | A packed uint32 flag or float32 logit per pixel. Nonzero flags and logits strictly above `maskLogitThreshold` (default 0) vote foreground. | `scores` are the foreground fraction of usable blending weight. A score at or above `minimumMaskVote` (default 0.5) gives label 1. |

In feature mode, use the caller-owned `output.pixelEmbeddings`, optional `pixelValidity` and
producer `status` from [`GPUImageDenseFeatures`](./gpu-raster/image-dense-features.md#gpuimagedensefeatures).
Use its `embeddingWidth` for `featureCount`. In mask mode, a
[`GPUImageSegmentAnything`](./gpu-raster/segment-anything.md#gpuimagesegmentanything)
decoder provides original-grid logit planes. Create a view on `output.maskLogits` with
`length: width * height` and `byteOffset: maskLogits.byteOffset + maskIndex * width * height * 4`.
Pass the decoder's `status` with the selected plane.

```typescript
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  GPUSplatFeatureLifting,
  type GPUSplatFeatureLiftingProps,
  type GPUSplatFramePort
} from '@luma-contributors/analysis/splat-analysis';

declare const graph: GPUCommandGraph;
declare const frame: GPUSplatFramePort;
declare const maskLogits: GraphDataView<'float32'>;
declare const output: Extract<GPUSplatFeatureLiftingProps, {mode: 'mask'}>['output'];

graph.add(new GPUSplatFeatureLifting({
  mode: 'mask',
  views: [{frame, values: maskLogits}],
  minimumMaskVote: 0.6,
  output
}));
```

The caller owns the packed output views. `weightSum` is zero for unobserved Gaussians.
`validity` is 1 where a score and label are available. Undefined scores are NaN with
`validity = 0` and label `0xffffffff`. A valid label is 0 for background or 1 for foreground.
A zero feature mean can have positive weight with undefined cosine. Unobserved means are NaN.

Supply a separate one-word uint32 view for each status field. `complete` certifies the bounded
compositor result for usable pixels. It requires valid settings and, in feature mode, a finite
nonzero query within the magnitude bound. Pixel validity of zero and nonfinite or out-of-range
image values exclude pixels. A supplied image certificate different from one excludes its
whole view and sets `inputIncomplete`. Capacity loss sets `candidateOverflow` and projection
precision culls accumulate in `precisionCullCount`. Nonzero terms that round to zero clear
`complete` and set `approximation` when attached. Available partial results are still published.
Small positive weight sums can amplify absolute accumulator error in the normalized means.
Each submission resets the output and status.

Pass a packed `parameters` view to change thresholds on replay. The packer writes
`[minimumAlpha, minimumSimilarity, minimumMaskVote, maskLogitThreshold]`. The compositor
caps alpha at 0.99 and terminates below a transparency of 1e-4. The `maximumTileSplats`
cap applies to listed depth-ordered candidates before alpha rejection. It defaults to 4,096
and is fixed at construction.

Support is bounded by 64 views, 8,192 pixels per image axis, 64 pixels per tile axis,
65,536 candidates per pixel, 4,194,304 scene rows, and 4,294,967,295 pixels over the batch.
Feature width is at most 1,024 and each feature or query component has magnitude at most 65,536.
Packed word addresses and all bindings must fit their respective uint32 and device limits.
The accumulation binding uses 24 bytes per Gaussian in mask mode or
`12 * (featureCount + 1)` bytes in feature mode, plus four bytes for a nonempty batch.
These limits apply together.

{/* lens:GPUSplatFeatureLifting */}

{/* parameters: GPUSplatFeatureLifting generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatFeatureLifting` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatFeatureLifting`.

- Packer: `getGPUSplatFeatureLiftingParameterValues(settings?, id?)`, writes `GPU_SPLAT_FEATURE_LIFTING_PARAMETER_LENGTH` (4) `float32` values.
  - `id` (`unknown`)

Parameter-buffer settings packed by `getGPUSplatFeatureLiftingParameterValues`:

| Field | Type | Description |
|---|---|---|
| `minimumAlpha` (optional) | `number` | Alpha acceptance cutoff in [0, 1]. Defaults to 1 / 255. |
| `minimumSimilarity` (optional) | `number` | Inclusive cosine cutoff in [-1, 1]. Defaults to 0.5. |
| `minimumMaskVote` (optional) | `number` | Inclusive foreground vote fraction in [0, 1]. Defaults to 0.5. |
| `maskLogitThreshold` (optional) | `number` | A finite mask logit votes foreground strictly above this threshold. Defaults to zero. |

{/* /parameters */}

### `GPUSplatCodebookEncode`

Import `GPUSplatCodebookEncode` from `@luma-contributors/analysis/splat-analysis`. It assigns
each eligible scene row to the codeword of greatest float32 cosine using the published
`GPUSimilaritySearch`. Score ties at float32 precision choose the smallest codebook row.
The encoder reads the input feature words in place and preserves them bit for bit.

To compose with [`GPUSplatFeatureLifting`](#gpusplatfeaturelifting) in feature mode, pass its
`mean`, `validity`, `weightSum` and `status` as `features`, `validity`, `weightSum`
and `inputStatus`. Supply a usable lifting query because lifting's validity follows its
cosine-query contract. Keep the original Gaussian row order and the same embedding basis
through both stages.

#### `GPUSplatCodebookEncode` parameters

| Prop | Contract |
| --- | --- |
| `id` | Optional contributor identifier. |
| `rowCount` | Integer from 0 through 4,194,304, including invisible or masked rows. |
| `featureCount` | Integer from 1 through 1,024 contiguous components per vector. |
| `codebookCount` | Integer from 1 through 256. |
| `features` | Packed `float32`, exactly `rowCount * featureCount` components. |
| `codebook` | Packed row-major `float32`, exactly `codebookCount * featureCount` components in code-index order. |
| `mask`, `validity` | Optional packed `uint32` scene columns. Each supplied word must be nonzero to admit its row. |
| `weightSum` | Optional packed `float32` scene column. A supplied weight must be positive and finite to admit its row. |
| `inputStatus` | Optional lifting certificate. Requires `complete` and accepts `candidateOverflow`, `precisionCullCount`, `inputIncomplete` and `approximation`. Each field is a one-word `uint32` view. |
| `output` | Caller-owned `codes` and `status` views. |

The shape, view layouts and optional ports are fixed at construction. The buffer contents
may change between submissions. Each view uses a single packed binding, including alignment
padding where required. The device's storage-binding limit constrains usable shapes, and
`rowCount * featureCount` must also fit the 4,294,967,232-word address ceiling. The dimension
limits apply together.

Each usable feature or codeword contains finite components and at least one normal float32
component. A zero, entirely subnormal or nonfinite feature gives no data. Smaller components
in otherwise usable vectors may flush to zero in native float32 arithmetic.

Allocate `ceil(rowCount / 2)` `uint32` words in `output.codes`. The low half stores an
even row's code, and the high half stores the following odd row's code. The constant
`GPU_SPLAT_CODEBOOK_MISSING_INDEX` (`0xffff`) marks no data and fills the unused high
half of an odd-length scene. The encoder sets `approximation` to one for lossy assignment.
Invalid codebook rows, unresolved assignments and supplied lifting loss clear `complete`
while usable codes remain available. `inputIncomplete` reports supplied lifting loss,
including a nonzero supplied lifting approximation flag.

{/* lens:GPUSplatCodebookEncode */}

### `GPUSplatCodebookQuery`

Import `GPUSplatCodebookQuery` from `@luma-contributors/analysis/splat-analysis`. It
uses published `GPUSimilaritySearch` to evaluate one cosine per dictionary row in float32
and gathers scores by packed code index. It can consume those resident resources in a
separate graph by importing the buffers there. The resident inputs are the codebook, codes,
query, IDs and optional status. Scores and validity retain scene order, and all source IDs
are copied verbatim, including on rows without scores. Rank available scores externally
with scene-row tie breaks.

#### `GPUSplatCodebookQuery` parameters

| Prop | Contract |
| --- | --- |
| `id` | Optional contributor identifier. |
| `rowCount`, `featureCount`, `codebookCount` | Same dimensions and inclusive maxima as the encoder, subject to packed device-binding limits. |
| `codebook` | Same packed `float32` codebook, in the same row order and basis. |
| `codes` | `ceil(rowCount / 2)` packed `uint32` words in the encoder layout. |
| `query` | One packed `float32` vector of length `featureCount` in the codebook basis. |
| `sourceIds` | One opaque `uint32` identifier per scene row. |
| `inputStatus` | Optional code certificate. Requires one-word `uint32` `complete` and accepts `inputIncomplete` and `approximation` with the same layout. |
| `output` | Caller-owned `scores`, `validity`, `sourceIds` and `status` views. |

The output uses one float32 cosine in `[-1, 1]` and one uint32 validity word per scene
row. Missing codes give NaN and zero validity as ordinary no data. An unusable query,
invalid codebook row or out-of-range index clears `complete`. An affected row gives NaN
and zero validity. A complete stage scored all nonmissing codes with a usable query and
dictionary and received no upstream loss. Without input status, `complete` certifies the
local stage and `approximation` defaults to one. With supplied status, code-stage loss is
reported in `inputIncomplete` and the supplied approximation flag is carried forward.

Both stages require separate one-word uint32 destinations for `complete`,
`inputIncomplete` and `approximation`. Use separate buffers for inputs and writable
ports. In an empty scene, zero-length result columns may share backing storage and status
is still written on every submission. Supply construction-stable input status records.
Each allowed field is captured once. Additions, deletions and replacements during capture
are rejected. Plain records from another realm may supply local graph views. Custom prototypes
are subject to the same status-field allowlist.

Packed indices use `4 * ceil(rowCount / 2)` bytes, approaching two bytes per Gaussian.
The shared dictionary uses `4 * codebookCount * featureCount` bytes. The fixed 11-row,
8-component, 4-codeword fixture uses 24 bytes of indices and 128 bytes of dictionary storage,
or 152 bytes (13.82 bytes per Gaussian) against 352 bytes (32 bytes per Gaussian) for the
original float32 features. This compares feature representations and excludes IDs, outputs
and transient workspace. The fixture's hand-derived decoded ranking agrees with exhaustive
CPU cosine on the original eligible features at the top rank for one of two queries (50%).
The GPU spec compares the scores and ranks to CPU cosine on the decoded vectors. Language
calibration remains open.

#### Semantic scores at selected ray hits

Supply `rayHits` and `output.rayHits` together. The query still writes its scene-order
scores, validity, source IDs and status. The codebook's scene codes and selected hit
rows must use the same Gaussian scene and row order. For same-graph composition, add
[`GPUSplatRaycast`](#gpusplatraycast) first and pass its `output.hitRows`, along with
`output.rowStatus` and `output.status.candidateOverflow` when supplied. Provide the query
embedding in the codebook basis.

```ts
import type {
  GPUSplatCodebookQueryOutput,
  GPUSplatCodebookRayHits,
  GPUSplatCodebookRayOutput
} from '@luma-contributors/analysis/splat-analysis';

declare const selectedHits: GPUSplatCodebookRayHits;
declare const sceneOutput: GPUSplatCodebookQueryOutput;
declare const rayOutput: GPUSplatCodebookRayOutput;

// Include these ports in GPUSplatCodebookQueryProps.
const rayPorts = {rayHits: selectedHits, output: {...sceneOutput, rayHits: rayOutput}};
```

| View | Format and length |
| --- | --- |
| `rayHits.hitRows` | Packed `uint32`, one selected Gaussian row per ray, or `0xffffffff` for a miss. Defines the ray count. |
| `rayHits.rowStatus` | Optional packed `uint32`, one raycast status word per ray. |
| `rayHits.status` | Optional one-word packed `uint32` views for `complete`, `inputIncomplete` and `candidateOverflow`. |
| `output.rayHits.scores`, `validity`, `sourceIds` | Separate packed columns of `float32`, `uint32` and `uint32`, respectively, each with exactly one word per ray. |
| `output.rayHits.status` | Three one-word packed `uint32` destinations for `complete`, `inputIncomplete` and `approximation`. |

A ray row is the position in each ray column. The input hit row indexes the scene columns.
The output ID is the caller's opaque ID for that Gaussian. IDs can repeat and can equal
`0xffffffff`, so use `hitRows` to identify misses. An uncoded hit retains its caller ID and
gets NaN and zero validity. Misses and out-of-range hit rows get NaN, zero validity and
`0xffffffff` as the ID.

Ray `complete` is one only when scene `complete` is one, a supplied `rayHits.status.complete`
equals one, and the batch has no reported or detected loss. The certificate must cover the
selected hits for the whole scene and batch. The raycaster supplies loss diagnostics. A zero
overflow flag alone leaves ray `complete` at zero. Ray `inputIncomplete` is one when the
scene is incomplete, a supplied ray certificate differs from one, either ray loss flag is
nonzero, any row has the raycast `TRUNCATED` bit, or a hit row is outside the scene and differs
from the miss sentinel. With no certificate and no observed loss, ray `complete` and
`inputIncomplete` are both zero. Ordinary misses and absent codes are no-data cases.
Provisional hits can carry valid scores alongside a batch loss flag. Ray `approximation`
carries the scene flag.

The optional gather accepts up to 2,097,152 rays alongside the scene query limits of
4,194,304 Gaussian rows, 256 codewords and 1,024 components, subject to device binding
limits. Use ray destination buffers separate from the input and scene output buffers.
Keep writable ray ranges disjoint and the three ray status bindings disjoint after
alignment. Ray counts, layouts and optional bindings are fixed at construction. The
contents can change between submissions. The gather adds up to six command nodes and one
transient `uint32` word. It rewrites status even for empty ray batches.

Published `GPUUint32Gather` copies the scene columns by Gaussian row. The score views
share storage with `uint32` aliases so each score word is copied exactly and missing
Gaussian rows receive canonical NaN. All work uses resident GPU buffers and reuses the
existing cosine evaluation and selected hits.

{/* lens:GPUSplatCodebookQuery */}

### `GPUSplatSemanticComponents`

Groups Gaussian rows over supplied neighbor links. A single-page call uses fixed-stride
`neighbors` in the same row order as `input`. A paged call also accepts cross-page pairs.
A link listed in either direction connects both endpoints. The kernels ignore self links
and admit isolated rows as singleton components. The scene `mask` and lifted `input.validity`
each admit nonzero rows. Excluded rows cannot bridge components.

| Mode | Input and rule |
| --- | --- |
| `labels` | Link neighbors with equal `input.labels`. Zero is a label and `0xffffffff` is missing. |
| `scores` | Link adjacent rows whose `input.scores` both meet the inclusive `minimumSimilarity` cutoff. The cutoff applies to each row's lifted cosine or foreground vote. |

Pass the caller-owned output of [`GPUSplatFeatureLifting`](#gpusplatfeaturelifting) as `input`.
Score mode also accepts the output of `GPUSplatCodebookQuery`, including its optional read-only
`sourceIds`. All supplied semantic columns and neighbor views are read-only.

```ts
import type {GPUCommandGraph} from '@luma.gl/graph/api';
import {
  GPUSplatSemanticComponents,
  type GPUSplatFeatureLiftingOutput,
  type GPUSplatNeighborsPort,
  type GPUSplatSemanticComponentsOutput
} from '@luma-contributors/analysis/splat-analysis';

declare const graph: GPUCommandGraph;
declare const lifted: GPUSplatFeatureLiftingOutput;
declare const neighbors: GPUSplatNeighborsPort;
declare const output: GPUSplatSemanticComponentsOutput;

graph.add(new GPUSplatSemanticComponents({mode: 'labels', input: lifted, neighbors, output}));
```

Score mode supports normal float32 values in [-1, 1] and both signed zeros. Subnormal scores
are missing. The constructor cutoff defaults to 0.5 and rejects a subnormal encoded value.
A one-word packed `parameters` view takes precedence and can change the cutoff on replay.
An invalid runtime cutoff excludes all rows and clears `complete`.

Supply separate buffers for the two scene-sized outputs and each scalar status word.
For a single page, `componentIds` contains the smallest scene row index in each component
at convergence. For paged input, it uses the smallest supplied global row ID.
`componentSizes` repeats the component's member count. Excluded rows receive `0xffffffff`
and size zero. When the round budget runs out, the operation flattens the provisional forest
and publishes its IDs, sizes and count. Provisional IDs can depend on scheduling. With zero
rounds, every admitted row in a nonempty input is a provisional singleton. An empty input
converges with zero rounds.

| Status | Meaning |
| --- | --- |
| `componentCount` | Distinct IDs in the published partition, excluding missing IDs. |
| `converged`, `iterationCount`, `iterationLimitReached` | Fixed-point flag, rounds taken and round-budget exhaustion. |
| `candidateOverflow` | Count above capacity, neighbor producer loss, or an out-of-range endpoint in a counted slot, including on excluded rows. |
| `inputIncomplete` | Supplied semantic certificate differs from one or a supported semantic loss flag is set. |
| `complete` | Converged, with a valid cutoff in score mode and no reported or detected input loss. |

The supported semantic status views are `complete`, `candidateOverflow`,
`precisionCullCount`, `inputIncomplete` and `approximation`. If a producer supplies a status
port, `complete` is required. Approximation remains producer provenance and can accompany a
complete grouping. Ordinary missing semantic values are exclusions. The consumer rewrites every
status word on replay.

One call accepts up to 524,288 total rows, 1–64 neighbor slots per row and 0–64 relaxation
rounds (default 32). Single-page filtered adjacency uses four bytes per allocated neighbor
slot, up to 128 MiB, plus row-linear scratch. Nonempty inputs require at least 256
invocations per workgroup and an X workgroup size limit of at least 256, including with
a zero round budget. The operation uses the published luma.gl weak-component solver through
the scheduler shared with raster connected components.

#### Cross-page semantic components

Supply `pages` and `seams` in place of the top-level `input`, `neighbors` and `mask`. Pass
`input`, `neighbors`, an optional `mask` and one packed `uint32` `globalRowIds` view per page.
`globalRowIds` has one entry per semantic row, and neighbor indices are local to their page.
Keep IDs unique across all pages and stable across page reordering. A repeated ID excludes
every row carrying it. A row with the reserved ID `0xffffffff` is also excluded. Either
condition sets `output.status.inputIncomplete`.

```ts
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  GPUSplatSemanticComponents,
  type GPUSplatFeatureLiftingOutput,
  type GPUSplatNeighborsPort,
  type GPUSplatSemanticComponentsOutput
} from '@luma-contributors/analysis/splat-analysis';

declare const graph: GPUCommandGraph;
declare const firstLift: GPUSplatFeatureLiftingOutput;
declare const secondLift: GPUSplatFeatureLiftingOutput;
declare const firstNeighbors: GPUSplatNeighborsPort;
declare const secondNeighbors: GPUSplatNeighborsPort;
declare const firstIds: GraphDataView<'uint32'>;
declare const secondIds: GraphDataView<'uint32'>;
declare const leftIds: GraphDataView<'uint32'>;
declare const rightIds: GraphDataView<'uint32'>;
declare const seamCount: GraphDataView<'uint32'>;
declare const seamComplete: GraphDataView<'uint32'>;
declare const output: GPUSplatSemanticComponentsOutput;

graph.add(new GPUSplatSemanticComponents({
  mode: 'labels',
  pages: [
    {input: firstLift, neighbors: firstNeighbors, globalRowIds: firstIds},
    {input: secondLift, neighbors: secondNeighbors, globalRowIds: secondIds}
  ],
  seams: {leftIds, rightIds, status: {count: seamCount, complete: seamComplete}},
  output
}));
```

`seams.leftIds` and `seams.rightIds` are packed `uint32` views of equal capacity. Each live
pair must resolve to two unique IDs on distinct pages. Pairs with absent, repeated, reserved
or same-page endpoints are skipped and set `output.status.candidateOverflow`. A valid pair
uses the same mask, validity and semantic rules as a local link. In score mode both scores
must meet the inclusive cutoff. Pair orientation and repetition have no effect on a
converged partition.

`seams.status` accepts packed one-word `uint32` views. With `count`, the live prefix is
clamped to the allocated capacity. Without `count`, every slot is live. A count above
capacity, a `requiredCount` unequal to the clamped live count, or a nonzero `overflow` or
`candidateOverflow` sets `output.status.candidateOverflow`. A supplied `complete` value
other than one sets `output.status.inputIncomplete`. Either diagnostic clears output
completeness while the solver still uses admitted links from the live prefix. Without a
seam certificate, completeness applies to the supplied topology. The caller supplies all
cross-page pairs.

Allocate both row outputs to the sum of page lengths, in page order and then local row order.
Component sizes count original rows only. At convergence, matching output rows by their
global IDs gives the same component IDs and sizes across reorderings of pages and live pairs.
Construction captures the page list before inspecting the seam port. It reads seam status
accessors once and rejects changes to effective field declarations or directly stored views
during capture. Page order, view layout and capacity are fixed at construction. View contents
can change on each graph submission.

The paged route accepts 1–256 pages, including empty pages, and 0–65,536 seam slots. The
same total row and iteration limits apply. Combined filtered adjacency uses four bytes
per allocated local neighbor slot and eight bytes per allocated seam slot. It must fit
the device's storage binding and buffer limits. Paged inputs also need scratch for sorting
IDs, offsets and the component forest, with one solver slot per allocated seam. Endpoint
resolution on nonempty scenes with allocated seam slots uses seven storage bindings, or
eight when `seams.status.count` is supplied. Other passes have binding requirements that
depend on the supplied views. The graph checks the largest binding count before allocating
scratch.

Computation lens coverage is pending (GN-SPL-02).

{/* lens:GPUSplatSemanticComponents */}

{/* parameters: GPUSplatSemanticComponents generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatSemanticComponents` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatSemanticComponents`.

- Packer: `getGPUSplatSemanticComponentsParameterValues(settings?, id?)`, writes `GPU_SPLAT_SEMANTIC_COMPONENTS_PARAMETER_LENGTH` (1) `float32` values.
  - `id` (`unknown`)

Parameter-buffer settings packed by `getGPUSplatSemanticComponentsParameterValues`:

| Field | Type | Description |
|---|---|---|
| `minimumSimilarity` (optional) | `number` | Inclusive normal float32 cutoff in [-1, 1], or either signed zero. Defaults to 0.5. |

{/* /parameters */}

### `GPUSplatTrainingStep`

`GPUSplatTrainingStep` renders a single image from projected 2D Gaussians. Each encoding
evaluates the mean absolute error across all pixels and RGB channels, differentiates the loss,
and attempts one Adam update of caller-owned state. Construct the producer and add it with
`graph.add(trainingStep)`. The caller owns the views and controls compilation, submission,
readback and cleanup.

| Input | Contract |
| --- | --- |
| `search` | Set to `'exhaustive'` to scan the projected rows for each tile. |
| `width`, `height` | Compile-time pixel dimensions, each in [1, 256]. Pixel centers are `(column + 0.5, row + 0.5)`, with x right and y down. |
| `depths` | One finite packed float32 depth per splat, up to 256. Lower depth composes first. Equal depths, including signed zeros, retain source order. |
| `targetColors` | Packed float32x3 linear RGB in [0, 1], with x-fastest pixel order. |
| `maximumTileSplats` | Candidate capacity in [1, 64]. Defaults to the smaller of the splat count and 64. |
| `maximumIterations` | Adam update budget in [1, 10000] across submissions. |
| `optimizerParameters` | Live float32 view written with `getGPUAdamStepParameterValues` from `@luma-contributors/analysis/analysis-core`. |
| `spatialContext` | Optional native planar context without a frame. Coordinates are image pixels. |

The optimizer requires nine float32 words per source splat in `output.optimizer.weights`.
Use `getGPUSplatTrainingStepWeightValues` to pack linear RGB, opacity in (0, 1), pixel center
and a positive-definite covariance `[xx, xy, yy]` in pixel². The packed layout is
`[R, G, B, opacityLogit, meanX, meanY, logDiagonalX, skew, logDiagonalY]`. The covariance is
`L Lᵀ` for the lower triangular `L` with diagonals `exp(logDiagonalX)` and
`exp(logDiagonalY)` and lower entry `skew`. The magnitude limits are 16 for each RGB channel,
32 for the opacity logit, 16384 for each center coordinate, 3 for each log diagonal and
16 for skew.

The forward pass composites front to back over black. Each 8×8 tile uses a conservative
candidate list. A candidate contributes within four Mahalanobis standard deviations, with
alpha equal to opacity times the unnormalized Gaussian. The RGB sum is compensated and
the L1 residual is evaluated before rounding the public RGB. Products and residuals still use
float32, including its limits for subnormal values. The backward pass uses fixed depth
order and support membership, the interior derivative at the exact support boundary and
zero for an exactly matched L1 channel. It recomputes the color behind each layer and uses
the saved incoming transmission, including for fully opaque layers. Tile partials merge in
a fixed order.

| Output | Contract |
| --- | --- |
| `renderedColors` | Pre-update packed float32x3 RGB with the supervision image's shape. |
| `loss` | One float32 word with pre-update mean RGB L1. |
| `gradients` | Nine float32 words per source row, `[dR, dG, dB, dOpacity, dMeanX, dMeanY, dCovXX, dCovXY, dCovYY]`. The XY term differentiates both symmetric entries together. |
| `optimizerGradients` | The same loss derivative in optimizer coordinates, with the layout of `optimizer.weights`. |
| `status` | One uint32 word per field. `complete` certifies the render, loss and gradients. `invalidCount` totals invalid splat rows and supervision pixels. `candidateOverflow` marks a tile above capacity. `approximation` is one for finite support. |
| `optimizer` | Persistent weights, moments, loss history and the Adam status fields `iterationCount`, `converged`, `iterationLimitReached` and `invalidCount`. |

If `status.complete` is zero, the render is provisional, the loss and both gradients are NaN,
and weights and moments stay at their previous values. Initialize both moments and all Adam
status words to zero for a new fit. Allocate `maximumIterations + 1` history words. Resumed
moments must be finite with a nonnegative second moment. Adam invalidity is sticky. An
accepted update projects the proposed weight into its supported interval and keeps the updated
moments and iteration count. An infinite proposal projects to its signed bound and a NaN
proposal retains the previous coordinate. Submit once more after the final update to score
the projected weights and fill the last history slot.

View contents may change on replay. View identities, shapes, dimensions, tile capacity,
iteration budget and spatial context are fixed at construction. Give each writable port
a disjoint logical byte range. Co-bound writable ranges must also be disjoint after alignment.
Read-only and writable bindings in the same dispatch require distinct physical buffers.

This reference path fits one already-projected 2D image. Its limits exclude densification,
camera optimization, depth derivatives, 3D projection gradients and production-scale sparse
tile indexing. Device limits must also accommodate up to eight storage bindings per shader,
a 32 MiB pixel tape and 12 MiB of gradient partials at the shape caps. The command graph is
bounded by 31 nodes.

{/* lens:GPUSplatTrainingStep */}

Inspect two projected Gaussians over one supervised pixel. The nearer red layer attenuates
the farther blue layer. The pre-update pixel is (0.5, 0, 0.25) and its mean RGB L1 error is
0.25. The lens exposes the starting weights beside the weights after one Adam update. The
one-slot variant resumes with one completed update, nonzero moments and a prior loss of
0.375. Tile overflow withholds loss and gradients and raises the optimizer invalid flag.
The completed count stays at one and the weights, moments and prior loss are retained.

::lens{scenario=splat-analysis.splat-training-step rung=result caption="One pre-update loss and one Adam update."}
::lens{scenario=splat-analysis.splat-training-step rung=graph caption="Depth order, compositing, adjoint and gated Adam update."}
::lens{scenario=splat-analysis.splat-training-step.candidate-overflow rung=result caption="Tile overflow prevents an Adam update."}
::lens{scenario=splat-analysis.splat-training-step.candidate-overflow rung=table caption="Read the partial pixel, missing loss and gradients, and optimizer state before and after refusal."}

{/* parameters: GPUSplatTrainingStep generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatTrainingStep` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatTrainingStep`.

- Packer: `getGPUAdamStepParameterValues(settings?)`, writes `GPU_ADAM_STEP_PARAMETER_LENGTH` (6) `float32` values.
  - Import `getGPUAdamStepParameterValues` from `@luma-contributors/analysis/analysis-core`.
  - Input port: `optimizerParameters`.

Parameter-buffer settings packed by `getGPUAdamStepParameterValues`:

| Field | Type | Description |
|---|---|---|
| `learningRate` (optional) | `number` | Positive multiplier on the bias-corrected weight update, defaulting to 0.001. |
| `beta1` (optional) | `number` | First-moment decay coefficient in [0, 1), defaulting to 0.9. |
| `beta2` (optional) | `number` | Second-moment decay coefficient in [0, 1), defaulting to 0.999. |
| `epsilon` (optional) | `number` | Stabilizer added to the square-root denominator, at least 1e-30 and defaulting to 1e-8. |
| `tolerance` (optional) | `number` | Relative loss plateau threshold; zero disables early convergence. |
| `skipZeroGradient` (optional) | `boolean` | True to skip weight and moment updates for exactly zero gradients, defaulting to false. |

{/* /parameters */}

### `GPUSplatTrainingProjection`

Projects Gaussian means and first-order screen covariances from native Cartesian scene coordinates.
For camera-space mean `q = R m + t`, the pixel center is `[fx qx/qz + cx, fy qy/qz + cy]`
with x right and y down. The covariance is `J R C Rᵀ Jᵀ`, where `J` is the pinhole Jacobian at
`q`. The calculation uses zero low-pass variance. It checks the leading principal minors of the
original packed covariance and contracts it against the screen axes before rounding. A row is
rejected if the bounded dyadic arithmetic cannot certify the sign of a minor or resolve a required
screen contraction.

| Input | Contract |
| --- | --- |
| `positions` | One packed `float32x3` scene position per splat. Accepts 1–256 splats. |
| `covariances` | Six packed `float32` words per splat, `[xx, xy, xz, yy, yz, zz]`, in scene units squared. Each covariance must be symmetric positive definite. |
| `appearance` | One `float32x4` row per splat, `[linearRed, linearGreen, linearBlue, opacityLogit]`. |
| `camera` | One 24-word `float32` view packed by `getGPUSplatCameraParameterValues` for a perspective camera. |
| `spatialContext` | Optional native Cartesian scene context. Supply the camera in the same frame. |

Position and translation components must have magnitude at most 65536, and covariance words
at most 1048576. Each focal length is in (0, 4096] pixels, principal point components are within
±16384 pixels, and camera depth must exceed 1/256 scene units and fall strictly between `near`
and `far`. Use a rigid, proper world-to-camera rotation. Projected centers and the encoded
Cholesky factor must fit the [projected trainer's bounds](#gpusplattrainingstep), including
magnitude limits of 16384 for centers, 3 for log diagonals and 16 for skew. The appearance
component limits are 16 for RGB and 32 for the opacity logit.

| Output | Contract |
| --- | --- |
| `weights` | Nine `float32` words per source row in the projected trainer's weight layout. Bind as `GPUSplatTrainingStep.output.optimizer.weights`. |
| `depths` | One `float32` camera z per source row. Bind as `GPUSplatTrainingStep.depths`. |
| `validity` | One `uint32` per source row, set to 1 for a usable encoding and 0 for a rejected row. |
| `status` | One `uint32` per field. `complete` certifies all rows, `invalidCount` counts rejected rows, and `approximation` is 1 for the first-order covariance. |

Rejected rows preserve source order and publish NaN for every weight and for depth. Passing
these rows through produces an incomplete training result. The four-command producer writes
caller-owned output views. Keep their identities, formats and lengths fixed on replay.

{/* lens:GPUSplatTrainingProjection */}

{/* parameters: GPUSplatTrainingProjection generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatTrainingProjection` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatTrainingProjection`.

- Packer: `getGPUSplatCameraParameterValues(camera, id?)`, writes `GPU_SPLAT_CAMERA_PARAMETER_LENGTH` (24) `float32` values.
  - Input port: `camera`.
  - This consumer reads only `viewMatrix`, `principalPoint`, `focalLength`, `near`, `far`; other settings in the shared layout are ignored.
  - `id` (`string`): Contributor ID for validation messages.

Parameter-buffer settings packed by `getGPUSplatCameraParameterValues(camera, id?)` for `GPUSplatPerspectiveCamera`:

| Field | Type | Description |
|---|---|---|
| `viewMatrix` | `readonly number[]` | Column-major 4x4 rigid transform from the scene frame to camera space (x right, y down, z forward). Sixteen numbers. The upper 3x3 block must be a proper rotation within the validation tolerance. Packing corrects excess Gram error before float32 encoding. |
| `principalPoint` | `readonly [number, number]` | Pixel coordinates `[cx, cy]` of the camera-space origin, with half-integer pixel centers. |
| `focalLength` | `readonly [number, number]` | Focal lengths `[fx, fy]` in pixels. |
| `near` | `number` | Positive near clip plane. Accepted depths are strictly greater. |
| `far` | `number` | Far clip plane greater than `near`. Accepted depths are strictly smaller. |

{/* /parameters */}

### `GPUSplatTrainingProjectionAdjoint`

Applies the transpose of the projection differential to physical screen-space adjoints. Declare
it after the projection and the loss producer. Use the same `positions`, `covariances` and `camera`
views and keep their contents fixed throughout each submission. Bind the forward pass's
`output.validity` to `projectionValidity`, including when supplying adjoints from another loss.
Bind `GPUSplatTrainingStep.output.gradients` to `projectedGradients`. The adjoint reads words 4–8
of each nine-word row in the order `[meanX, meanY, covarianceXX, covarianceXY, covarianceYY]`.
Optional `depthAdjoints` supplies one `float32` cotangent for camera z per source row and defaults
to zero. The image loss has zero direct depth derivative where order is fixed.

| Output | Contract |
| --- | --- |
| `gradients` | Nine `float32` words per splat. World mean xyz followed by covariance `[xx, xy, xz, yy, yz, zz]`. Each cross term differentiates both symmetric entries together. |
| `cameraGradients` | Ten `float32` scalars summed over splats in the order `[rotationX, rotationY, rotationZ, translationX, translationY, translationZ, fx, fy, cx, cy]`. |
| `status` | One `uint32` per field. `complete` certifies all rows, `invalidCount` counts rejected rows, and `approximation` is 1 for the first-order covariance. |

For camera increments use `Rnew = exp([rotationIncrement]×) R` and `tnew = t + translationIncrement`.
The rotation increment is in camera axes with translation held fixed. Intrinsics change additively
in pixels. The camera reduction sums the binary32 row contributions exactly in integer accumulators
before rounding each total to float32. It preserves residuals after cancellation across source orders.

The forward scene and camera bounds apply. A zero forward validity word, invalid geometry, a
nonfinite required adjoint or an out-of-bounds pullback rejects the row. The pullback rejects
before differentiation if its conservative estimate of intermediate magnitude exceeds `2^126`,
even if the final derivative could fit. Each camera term must also be within `±2^118`. A rejected
row writes NaN to its scene gradient and clears `complete`. Other accepted scene gradients are
published, and all ten camera gradients become NaN. An incomplete training step already supplies
nonfinite physical gradients. The adjoint uses two commands and at most 11 KiB in its largest
scratch view at 256 splats.

The derivative is conditional on fixed clipping, validity, depth order and support membership.
Choose perturbations within these branches for gradient checks. Clip planes, sorting-boundary
derivatives, densification, production indexing and orchestration of a 3D optimizer are outside
this interface. Replay projects from the current scene and overwrites the trainer's projected
weights each time. A caller may use the returned derivatives to update its 3D parameters separately.

{/* lens:GPUSplatTrainingProjectionAdjoint */}

{/* parameters: GPUSplatTrainingProjectionAdjoint generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatTrainingProjectionAdjoint` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatTrainingProjectionAdjoint`.

- Packer: `getGPUSplatCameraParameterValues(camera, id?)`, writes `GPU_SPLAT_CAMERA_PARAMETER_LENGTH` (24) `float32` values.
  - Input port: `camera`.
  - This consumer reads only `viewMatrix`, `principalPoint`, `focalLength`, `near`, `far`; other settings in the shared layout are ignored.
  - `id` (`string`): Contributor ID for validation messages.

Parameter-buffer settings packed by `getGPUSplatCameraParameterValues(camera, id?)` for `GPUSplatPerspectiveCamera`:

| Field | Type | Description |
|---|---|---|
| `viewMatrix` | `readonly number[]` | Column-major 4x4 rigid transform from the scene frame to camera space (x right, y down, z forward). Sixteen numbers. The upper 3x3 block must be a proper rotation within the validation tolerance. Packing corrects excess Gram error before float32 encoding. |
| `principalPoint` | `readonly [number, number]` | Pixel coordinates `[cx, cy]` of the camera-space origin, with half-integer pixel centers. |
| `focalLength` | `readonly [number, number]` | Focal lengths `[fx, fy]` in pixels. |
| `near` | `number` | Positive near clip plane. Accepted depths are strictly greater. |
| `far` | `number` | Far clip plane greater than `near`. Accepted depths are strictly smaller. |

{/* /parameters */}

## Geometry extraction

The 3D field producers and mesh share a `GPUSplatVoxelGrid` with minimum-corner origin,
cubic cell size and fixed dimensions. The host helper `getSplatVoxelCellIndex(dimensions, x, y, z)`
computes the x-fastest index. To check a grid before allocating its fields, call
`getGPUSplatToVoxelGridParameterValues({}, grid)`: it runs the full grid validation (origin, cell
size, dimensions and the `GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS` and `GPU_SPLAT_MAXIMUM_VOXEL_CELLS`
per-axis and total limits) and throws on an invalid grid. Then multiply the three dimensions to get
the cell count. The contributor that accepts the grid, such as `GPUSplatToVoxelGrid` or
`GPUSplatToMesh`, validates it again at construction.

### `GPUSplatDepthToPointCloud`

Unproject an orthographic or perspective camera-z observation at pixel centre
`(u, v) = (column + 0.5, row + 0.5)`. Perspective camera coordinates are
`((u - cx) d / fx, (v - cy) d / fy, d)`. Orthographic coordinates are
`((u - cx) sx, (v - cy) sy, d)`. Apply `Rᵀ (cameraXYZ - t)` for the packed
scene-to-camera transform `[R | t]`. Calculations and positions use float32. Keep coordinates
near the scene origin. Camera-space coordinates and inverse transform intermediates must fit
finite float32.

| Prop | Meaning |
| --- | --- |
| `id`, `spatialContext` | Optional graph identifier and local linear Cartesian context. Defaults to native planar coordinates. |
| `depthRaster` | A requested z product from `GPUSplatDepth.port`. Carries the sampling mode, original live camera, dimensions, depth, validity, and loss. Its readable `status` must include `candidateOverflow` and `precisionCullCount` and accepts optional `overflow` and `complete`. |
| `cameraKind`, `cameraParameters`, `width`, `height`, `depth`, `validity`, `depthKind` | Alternative raw route. Supply a perspective or orthographic camera packed by `getGPUSplatCameraParameterValues`, the matching raster dimensions, packed row-major float32 depth and uint32 validity, and explicit `depthKind: 'z'`. Both routes reject range. |
| `depthStatus` | Optional status map for raw depth. Accepts `overflow`, `candidateOverflow`, `precisionCullCount`, and `complete` independently. Nonzero overflow or precision counts and zero completeness signal loss. The constructor rejects a separate map alongside `depthRaster`. |
| `stride` | Compile-time integer subsampling along both axes from pixel zero. Default 1. |
| `normals`, `normalSpace` | Optional float32x3 normal raster. Supply `output.normals`. `normalSpace` defaults to `scene`. `camera` applies `Rᵀ`. |
| `colors` | Optional float32x4 RGBA raster. Supply `output.colors`. |
| `normalValidity`, `colorValidity` | Optional uint32 masks for the attached rasters, where nonzero means available. Supply the corresponding output validity view with an input mask. |
| `normalStatus`, `colorStatus` | Optional upstream status for the attached normal and colour rasters. Same scalar fields as `depthStatus`. |
| `compact`, `output` | Compile-time layout selector and caller-owned destinations. Default layout is fixed. |

| Output | Meaning |
| --- | --- |
| `positions` | Packed scene xyz. Fixed holes and every compact row at or past `count` contain NaN xyz on every replay. |
| `validity` | Fixed layout. One marks a usable position and zero marks a hole. |
| `ids` | Compact layout. Original raster indices, `row * width + column`, for the live prefix in pixel order. |
| `normals`, `colors` | Optional gathered values. Missing rows are zero-filled. |
| `normalValidity`, `colorValidity` | Optional gathered 0/1 flags. A missing attribute does not invalidate its position. With no input attribute mask, flags follow point presence. |
| `status.invalidDepthCount` | Counts nonzero input depth validity with a nonfinite sample or with nonpositive perspective camera z, before striding. Signed orthographic z is allowed. |
| `status.count`, `status.requiredCount`, `status.overflow` | Compact-only. Live prefix length, unclamped number of usable sampled points, and capacity truncation flag. |
| `status.candidateOverflow` | OR of upstream loss from depth and supplied attributes. Required when a source supplies loss evidence. A requested view receives zero if there is no evidence. |

Width, height, and stride are integers from 1 to 8,192. Input rasters have exactly `width * height`
rows. Fixed columns have `ceil(width / stride) * ceil(height / stride)` rows. Compact columns have
equal lengths up to that sampled row count. Each status is one packed uint32 row. Each active view
and scratch allocation must fit the device’s storage binding limit.

```ts
import {GPUSplatDepthToPointCloud} from '@luma-contributors/analysis/splat-analysis';
import type {GPUSplatDepthRasterPort} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';

declare const graph: GPUCommandGraph;
// A camera-z product such as depthProducer.port.firstSurface.
declare const depthRaster: GPUSplatDepthRasterPort;
declare const positions: GraphDataView<'float32x3'>;
declare const pointValidity: GraphDataView<'uint32'>;
declare const invalidDepthCount: GraphDataView<'uint32'>;
declare const candidateOverflow: GraphDataView<'uint32'>;

graph.add(new GPUSplatDepthToPointCloud({
  depthRaster,
  output: {
    positions,
    validity: pointValidity,
    status: {invalidDepthCount, candidateOverflow}
  }
}));
```

Pass `GPUSplatNormals` and `GPUSplatOrthomosaic` attribute views with their corresponding validity
and producer status. Consumers such as `GPUPointCloudNeighborhoods` can read the full position view
directly because they skip NaN positions. Use the fixed validity mask or compact count in consumers
that accept them. Use `GPUSplatToDSM` for a terrain raster.

### `GPUDepthTerrainAnchor`

Calibrate a monocular depth image against a digital elevation model (DEM) and lift retained
foreground into a Gaussian splat scene in local east, north, up (ENU) coordinates. Supply
camera z-depth with `modelValidity` and straight-line `terrainRange` in meters from the same
camera and image grid. For example, pair `GPUImageGeometryEstimate.output.depth` with
`GPUTerrainCameraRangeImage.output.range`. Forward the producers' completeness views when
available. Pixel centers are `(column + 0.5, row + 0.5)` with the top row first.

Pack row-major pinhole intrinsics, the proper camera-to-ENU rotation, the ENU eye in meters,
and numeric settings with `getGPUDepthTerrainAnchorParameterValues`. Use a local origin near
the camera for float32 positions. Write the 34 words to a caller-owned `GPUParameterBuffer`
and bind its view as `parameters`. Declare the contributor with
`graph.add(new GPUDepthTerrainAnchor(props))`. Image size, view layout, `binCount`,
`correctionRadius` and `stride` are fixed at construction. The input contents and packed
settings can change each submission.

The fit converts camera z-depth to ray length and takes empirical quantiles of valid model
log rays within the fit ranges. The optional `skyMask` and `objectMask` exclude their pixels
from the fit. Each bin uses a model median and a DEM median estimated with 256 histogram
counters. A prefix maximum keeps the fitted curve nondecreasing. Duplicate cuts can leave
empty bins. The far tail holds the endpoint scale constant. If the first knot is beyond
15 m and its scale exceeds one, the near branch tapers the scale to one at 15 m.

Gaussian smoothing of terrain log residuals supplies a local multiplicative correction
where enough weighted support exists. Set `maximumCorrectionLogResidual` to exclude large
residuals from smoothing. Foreground that dominates an unmasked bin can bias the calibration,
and the local correction can change the ordering of individual pixels.

| Output view | Rows and format | Contents |
| --- | --- | --- |
| `curve` | `binCount` × `float32x2` | Log model ray and log DEM range. Empty bins contain NaN pairs. |
| `range`, `correction` | `width * height` × `float32` each | Metric ray length and multiplicative correction. Missing range is NaN. Insufficient correction support gives one. |
| `validity`, `pixelClasses` | `width * height` × `uint32` each | Range validity and the exported Sky, Terrain, Object, Far and Unknown codes. |
| `splats` | `floor(width / stride) * floor(height / stride)` rows | Packed `GPUSplatScene` columns with float32 RGBA and semantic IDs. The mask identifies retained rows. |
| `status.complete`, `status.approximation` | One `uint32` row each | A usable fit and derived image, and histogram quantization evidence. |

An explicit sky mask takes precedence. With a usable fit, the explicit foreground mask
forces Object. Other near samples qualify as Object when the DEM ray misses or the corrected
range clears both the relative and absolute foreground gaps. Far samples and valid DEM hits
with missing model depth are Far. A zero-distance DEM hit is valid and stays outside the
logarithmic fit. When no sky mask is supplied, missing model depth together with a DEM miss
defaults to Sky. With insufficient fit support, the output uses the DEM-only split and masks
every splat. An incomplete upstream input or invalid packed settings produce Unknown pixels,
NaN ranges and a fully masked scene. Each submission rewrites all destinations.

The lift uses the center of each full stride block and writes splats only for Object samples.
It writes ENU positions, one-sigma scales, normalized wxyz rotations and linear opacity.
Optional camera normals orient flattened splats. Optional packed RGBA bytes, with red first,
supply block-averaged RGB. The lift uses white in their absence. `edgeRatio` can reject flying
pixels in a 3 × 3 window of lift centers. Image axes are limited to 8,388,608 pixels each so
half-pixel centers remain representable. Packed image data, bin counts and Gaussian taps
also have integer addressing and device storage and dispatch limits.

Computation lens coverage is pending.

{/* parameters: GPUDepthTerrainAnchor generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUDepthTerrainAnchor` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUDepthTerrainAnchor`.

- Packer: `getGPUDepthTerrainAnchorParameterValues(settings)`, writes `GPU_DEPTH_TERRAIN_ANCHOR_PARAMETER_LENGTH` (34) `float32` values.

Parameter-buffer settings packed by `getGPUDepthTerrainAnchorParameterValues`:

| Field | Type | Description |
|---|---|---|
| `intrinsics` | `readonly [number, number, number, number, number, number, number, number, number]` | Row-major pinhole K in pixels on the anchor input grid. For terrain producer stride s, divide focal lengths and skew by s and transform each principal point p to (p - floor(s / 2) - 0.5) / s + 0.5. At stride one, use the original intrinsics. |
| `cameraToEnu` | `readonly [number, number, number, number, number, number, number, number, number]` | Proper row-major rotation from camera right/down/forward to east/north/up. |
| `eye` | `readonly [number, number, number]` | Camera eye in the output ENU frame. |
| `minimumPredictedRange` (optional) | `number` | Inclusive lower model-ray bound used in the fit. Defaults to 0.25. |
| `maximumPredictedRange` (optional) | `number` | Inclusive upper model-ray bound used in the fit. Defaults to 3000. |
| `minimumTerrainRange` (optional) | `number` | Inclusive lower DEM range used in the fit. Defaults to 15. |
| `maximumTerrainRange` (optional) | `number` | Inclusive upper DEM range used in the fit. Defaults to 3000. |
| `nearRadius` (optional) | `number` | Near/far split in meters. Defaults to 150. |
| `objectMargin` (optional) | `number` | Required fractional foreground margin relative to DEM range. Defaults to 0.5. |
| `minimumObjectGap` (optional) | `number` | Required absolute foreground gap in meters. Defaults to 3. |
| `correctionSigma` (optional) | `number` | Gaussian standard deviation in image pixels, at least 0.25. Defaults to 4. |
| `maximumCorrectionLogResidual` (optional) | `number` | Optional maximum absolute log residual admitted to the correction field. |
| `minimumCorrectionWeight` (optional) | `number` | Minimum supported Gaussian mass in [0, 1]. One requires a seed at every tap. Defaults to 0.001. |
| `edgeRatio` (optional) | `number` | Reject flying pixels above this ratio of maximum to minimum anchored model z in a 3 by 3 lift window. Zero disables the check. Defaults to 1.5. |
| `sigmaFraction` (optional) | `number` | Splat sigma as a multiple of the projected strided pixel size. Defaults to 0.6. |
| `flatFraction` (optional) | `number` | Normal-axis sigma fraction in (0, 1]. Defaults to 0.15. |
| `maximumStretch` (optional) | `number` | Maximum view-dependent tangential stretch, at least one. Defaults to 4. |
| `minimumBinSamples` (optional) | `number` | Minimum population of an occupied quantile bin. Defaults to 4. |
| `opacity` (optional) | `number` | Linear splat opacity in [0, 1]. Defaults to 1. |

{/* /parameters */}

### `GPUSplatToPointCloud`

Sample decoded Gaussians as points in a local Cartesian scene. For each kept row it produces `mu +
R diag(s) z`, where `R` is the rotation from the normalized quaternion and `z` is a standard
normal restricted to a Mahalanobis radius. The same seed, row and sample yield the same draw for a
given graph and device.

| Prop | Meaning |
| --- | --- |
| `scene` | Packed positions, scales, `[w, x, y, z]` rotations, opacities and optional mask or colors. Contents may change each run. |
| `spatialContext` | Linear planar context. Defaults to the native planar context. |
| `samplesPerSplat` | Fixed integer from 1 to 4096. |
| `includeCenters` | Use the row centre at sample index zero. Defaults to false. |
| `compact` | Pack valid samples in row and sample order. Defaults to false. |
| `seed` | Unsigned 32-bit seed. Defaults to 0. |
| `maximumSigma` | Support radius in standard deviations, from 0 to 8. Defaults to 3. Zero returns centres. |
| `minimumOpacity` | Inclusive lower opacity threshold from 0 to 1. The sampler defaults to 0 so transparent Gaussians can supply registration geometry. GPUSplatCoverage defaults to 1/255 for image coverage. |
| `parameters` | Optional three-word uint32 view from `getGPUSplatToPointCloudParameterValues`. Update its contents to change seed, maximumSigma, and minimumOpacity on the same graph. |
| `output` | Caller-owned destinations. Allocate exactly `scene.positions.length * samplesPerSplat` slots for fixed layout. For compact layout, allocate up to that many. |
| `id` | Optional graph identifier. |

| Output | Meaning |
| --- | --- |
| `positions` | Packed `float32x3` scene-space xyz. Fixed holes and compact tail slots receive three NaNs on every run. |
| `sourceRows` | `uint32` index of the original splat, or `0xffffffff` for an inactive slot. |
| `validity` | `uint32` one for a usable point and zero for an inactive slot. |
| `colors` | Optional RGBA copied in the scene color format, `float32x4` or `unorm8x4`. Inactive slots receive zero. |
| `weights` | Optional `float32` value equal to the source opacity divided by samplesPerSplat. Inactive slots receive zero. |
| `status.count` | Number of valid points written and live-prefix length in compact layout. |
| `status.requiredCount` | Number of requested points from kept rows before compact clipping. |
| `status.overflow` | One if compact capacity dropped one or more points. |
| `status.invalidCount` | Number of invalid, unmasked input splats. |
| `status.approximation` | One if any written point used the centre after 128 failed proposals, a nonfinite coordinate calculation, or a stored point that fails the support check. |
| `status.complete` | Optional. One when every requested point from kept rows was written without a fallback. |

Each supplied status field takes one `uint32` row and is written on every run. The maximum
requested capacity is 8,388,608 points, subject to active device binding sizes. Computation and
results use float32. Keep geospatial scenes close to their local origin using `GPUSplatTransform`.

```ts
import {GPUSplatToPointCloud} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUSplatScene} from '@luma-contributors/analysis/splat-analysis';

type Output = import('@luma-contributors/analysis/splat-analysis').GPUSplatToPointCloudProps['output'];
declare const graph: GPUCommandGraph;
declare const scene: GPUSplatScene;
declare const positions: GraphDataView<'float32x3'>;
declare const sourceRows: GraphDataView<'uint32'>;
declare const validity: GraphDataView<'uint32'>;
declare const status: Output['status'];

const sampler = new GPUSplatToPointCloud({
  scene,
  samplesPerSplat: 4,
  includeCenters: true,
  seed: 17,
  maximumSigma: 2,
  output: {positions, sourceRows, validity, status}
});
graph.add(sampler);
```

Use `GPUSplatSelection` to prepare a scene mask. Pass `output.positions` directly to
`GPUPointCloudNeighborhoods` and other point-cloud contributors that skip nonfinite coordinates.
The full view works across replays, and a genuine point at the origin remains a candidate. Consult
the sampler's overflow and approximation status when interpreting results. For classified samples,
`GPUPointCloudSurfaces` can create elevation grids for `GPUTerrainDerivatives` or
`GPURasterZonalStatistics`. Convert the matching surface coverage bit into raster validity with
`GPUPointCloudCoverageValidity`.

{/* parameters: GPUSplatToPointCloud generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatToPointCloud` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatToPointCloud`.

- Packer: `getGPUSplatToPointCloudParameterValues(settings?)`, writes `GPU_SPLAT_TO_POINT_CLOUD_PARAMETER_LENGTH` (3) `uint32` values.

Parameter-buffer settings packed by `getGPUSplatToPointCloudParameterValues`:

| Field | Type | Description |
|---|---|---|
| `seed` (optional) | `number` | Unsigned 32-bit Philox key word. Defaults to zero. |
| `maximumSigma` (optional) | `number` | Mahalanobis cutoff in [0, 8]. Defaults to 3. Zero draws every point at the centre. |
| `minimumOpacity` (optional) | `number` | Keep opacities greater than or equal to this value in [0, 1]. Defaults to zero. |

{/* /parameters */}

### `GPUSplatToVoxelGrid`

Measures how much Gaussian material overlaps each voxel centre in a local Cartesian scene. If `a =
opacity * exp(-0.5 * (centre - mean)^T * inverse(covariance) * (centre - mean))`, density sums
`a`, occupancy is `1 - product(1 - min(0.99, a))`, and count includes terms at least
`minimumAlpha`. Splat terms are supported within `supportSigma` Mahalanobis standard deviations.
Masked and invalid rows do not contribute. Each written field uses x-fastest packing, `x + nx * (y
+ ny * z)`.

| Prop | Meaning |
| --- | --- |
| `scene` | Packed positions, scales, quaternions in `[w,x,y,z]` order, opacities and optional uint32 mask. |
| `grid` | Fixed `dimensions: [nx, ny, nz]` and initial minimum-corner `origin` and cubic `cellSize` in scene units. Cell size must be positive and normal in float32. |
| `supportSigma` | Initial Mahalanobis support, default 3. Its square must be normal and finite in float32. |
| `minimumAlpha` | Initial count threshold in `[0, 1]`, default `1 / 255`. |
| `parameters` | Optional packed float32 view from `getGPUSplatToVoxelGridParameterValues(settings, grid)`. Update it to change origin, cell size, support or threshold without recompiling. |
| `maximumReachCells` | Maximum distance from a splat centre along any grid axis, in cells, with range 1 to 8 and default 8. |
| `spatialContext` | Native planar context for local Cartesian positions. Defaults to native planar. |
| `output` | Caller-owned fields and status views. Supply at least one field. |
| `id` | Optional graph node and resource prefix. |

| Output or status | Type and meaning |
| --- | --- |
| `density` | Optional float32 volume. Sum of supported Gaussian terms. |
| `occupancy` | Optional float32 volume. One minus the product of residual transmittances. |
| `count` | Optional uint32 volume. Number of supported terms meeting the inclusive threshold in each cell. When a positive threshold equals a row's opacity, only its centre qualifies. |
| `status.invalidCount` | One uint32. Invalid unmasked rows excluded from the result. |
| `status.candidateOverflow` | Required uint32 scalar. One when valid row footprints lost candidates or could not be localized, or when live parameters are invalid. Invalid parameters produce zero fields, even for an empty scene. |
| `status.approximation` | One uint32 scalar. One when unresolved rows lose candidates. |
| `status.unresolvedCount` | One uint32. Number of distinct valid rows with candidate loss or unrepresentable centres. |
| `status.complete` | Optional uint32. 1 certifies the supported field for all valid unmasked rows in a valid parameter frame. This certificate covers voxelization of the supplied scene and mask. |

Limits are 8,192 cells per axis, 33,554,432 total cells, 8,388,608 packed scene rows and a reach
of 8 cells along each axis. The selected scratch fields and caller views must also fit the
device's bindings. Evaluation and float outputs use float32. Integer accumulation removes the
effect of thread order.

```ts
import {GPUSplatToVoxelGrid} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUSplatScene} from '@luma-contributors/analysis/splat-analysis';

declare const graph: GPUCommandGraph;
declare const scene: GPUSplatScene;
declare const density: GraphDataView<'float32'>;
declare const invalidCount: GraphDataView<'uint32'>;
declare const candidateOverflow: GraphDataView<'uint32'>;
declare const approximation: GraphDataView<'uint32'>;
declare const unresolvedCount: GraphDataView<'uint32'>;
declare const complete: GraphDataView<'uint32'>;

const grid = {
  origin: [0, 0, 0],
  cellSize: 0.25,
  dimensions: [64, 64, 32]
} as const;

// density has 64 * 64 * 32 float32 rows. Each status view has one uint32 row.
graph.add(new GPUSplatToVoxelGrid({
  scene,
  grid,
  output: {
    density,
    status: {invalidCount, candidateOverflow, approximation, unresolvedCount, complete}
  }
}));
```

Use `GPUSplatTransform` upstream to place the scene near a local origin. Supply a density or
occupancy field and the same voxel grid to `GPUSplatToMesh` for isosurface extraction. Forward
`approximation`, `unresolvedCount`, and the optional `complete` as mesh `fieldStatus` and allocate
the matching mesh status views. The voxel producer's `candidateOverflow` also covers invalid raw
settings. Forward it as field capacity loss when the voxel settings are known to be valid. If the
scene mask comes from `GPUSplatOutlierDetection`, retain its status alongside the voxel status to
qualify both stages.

{/* parameters: GPUSplatToVoxelGrid generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatToVoxelGrid` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatToVoxelGrid`.

- Packer: `getGPUSplatToVoxelGridParameterValues(settings, grid)`, writes `GPU_SPLAT_TO_VOXEL_GRID_PARAMETER_LENGTH` (6) `float32` values.
  - `grid` (`GPUSplatVoxelGrid`)

Parameter-buffer settings packed by `getGPUSplatToVoxelGridParameterValues`:

| Field | Type | Description |
|---|---|---|
| `supportSigma` (optional) | `number` | Mahalanobis support radius, default 3. Its squared float32 value must be positive and normal. |
| `minimumAlpha` (optional) | `number` | Minimum uncapped term counted in a voxel, inclusive. Defaults to 1 / 255. |

{/* /parameters */}


### `GPUSplatWalkableSurface`

Use `GPUSplatWalkableSurface` from `@luma-contributors/analysis/splat-analysis` to compute
walkable floors from decoded Gaussian splats in a local Cartesian meter frame with +Z up.
Use a calibrated scene and mask floaters in `scene.mask`. Pass an axis-aligned raster `grid`,
`minimumElevation`, `layerHeight`, and `layerCount`. The signed affine determines the order of
columns and rows. Area pixels use half-cell offsets and point pixels use integer coordinates.

```ts
import {
  GPUSplatWalkableSurface,
  type GPUSplatWalkableSurfaceProps
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/api';

declare const graph: GPUCommandGraph;
declare const scene: GPUSplatWalkableSurfaceProps['scene'];
declare const grid: GPUSplatWalkableSurfaceProps['grid'];
declare const output: GPUSplatWalkableSurfaceProps['output'];

graph.add(new GPUSplatWalkableSurface({
  scene, grid, minimumElevation: 0, layerHeight: 0.5, layerCount: 16,
  sigmaLevel: 3, maximumStepHeight: 0.25, minimumHeadroom: 1.8, output
}));
```

Each eligible splat contributes the vertical interval through each sampled raster center within
its sigma ellipsoid. The `uint32` occupancy index is `column + width * (row + height * layer)`.
Layers include the lower boundary and exclude the upper one. Intervals in one layer collapse to
the lowest bottom and highest top. Headroom uses conservative 16-bit bounds, and the top's
upward normal cosine is rounded down. Material continuing through the layer obstructs clearance.

The lowest upward top that passes the slope, floor window and headroom tests wins per column.
The next occupied layer's bottom or the top of the lattice bounds headroom. A step that exceeds
`maximumStepHeight` makes both adjacent selected cells barriers. `maximumIterations` controls
four-connected region labelling with `GPURasterConnectedComponents` (1–1,024, default 32).
Region IDs are the minimum row-major cell indices. Barriers have `validity = 0`,
`regionLabels = 0xffffffff`, and NaN elevation and slowness.
Use `minimumFloorElevation` and `maximumFloorElevation` to select a different deck.

Pass a `float32` band with `storage: {kind: 'buffer', values: output.slowness}` and
`validity: output.validity` to [`GPURasterTravelTime`](./gpu-raster/operations-analysis.md#gpurastertraveltime)
as `medium` with `mediumKind: 'slowness'` and the same grid. Slowness is `flatSlowness` divided
by the upward normal's Z cosine, in seconds per meter. The column-center sampling can miss thin
geometry and represents one floor per column per submission.

Supply `capsules` and `output.collisions` together to opt into `search: 'exhaustive'` across the
full eligible scene, including geometry outside the raster. Packed positions are the midpoints
of vertical centerline segments. `radii` are positive and `halfLengths` are nonnegative, in meters.
A zero half-length makes a sphere. The contact tolerance is `4 × 10⁻⁵` times the larger of the
capsule radius and largest ellipsoid radius. The solver pads its separation bounds by `10⁻⁵`
times the same scale. An unresolved valid pose writes `collides = 1` and `validity = 0`. A malformed
pose writes zero to both. The query status reports `invalidCount`, `unresolvedCount`, and `complete`.

Pack `parameters` with `getGPUSplatWalkableSurfaceParameterValues(settings)` and pack
`latticeParameters` with
`getGPUSplatWalkableSurfaceLatticeParameterValues(grid, minimumElevation, layerHeight, layerCount)`.
The eight setting words encode sigma, minimum opacity, minimum normal Z cosine, maximum step,
minimum headroom, flat slowness, and the lower and upper floor bounds. The seven lattice words
encode X and Y origins, signed column and row strides, center offset, minimum elevation, and
layer height. Write the `float32` views to replay on the same graph. Raster dimensions, layer
count, work budgets, and port layouts stay fixed. Update downstream georeferencing and travel-time
parameters to match when the affine changes. Without those views, the corresponding constructor
settings supply the values.

| Status view | Meaning |
| --- | --- |
| `invalidCount` | Malformed unmasked scene rows. |
| `unresolvedCount` | Eligible scene rows outside the supported numeric domain. |
| `candidateOverflow` | A splat footprint exceeded the horizontal reach budget. |
| `approximation` | One for the column sampling and quantized bounds. |
| `iterationCount` | Connected-component rounds executed. |
| `converged` | The component solver certified the labels. |
| `iterationLimitReached` | The component budget ran out. Partial labels remain available. |
| `complete` | The sampled raster and any requested capsule decisions finished. |

All status words are one-row `uint32` views. Malformed scene rows, unsupported ellipsoids, or
clipped reach clear raster validity and can leave partial occupancy. Invalid live parameters clear
occupancy. An invalid live lattice leaves independent capsule checks available.

Each raster axis is limited to 4,096 cells, the lattice to 64 layers and 4,194,304 voxels, and scene
rows to 1,048,576. `maximumReachCells` is at most eight. The optional query route accepts up to
65,536 capsules and 262,144 capsule–splat pairs. Origins and local position components are bounded
by ±65,536 m. Pixel spacing and layer thickness magnitudes range from `2⁻¹⁰` to `1,024 m`. Effective
ellipsoid radii range from `2⁻¹⁴` to `65,536 m` with a shortest-to-longest axis ratio of at least
`2⁻¹⁰`. Sigma ranges from `2⁻⁸` to `16` and slope from `0°` to `85°`. A positive `minimumOpacity`
must pack to a normal float32. Device binding limits still apply. The layer accumulator uses
12 bytes per voxel.

{/* lens:GPUSplatWalkableSurface */}

Inspect a strip of three one-metre floor columns with four occupancy layers and at most one
sampled floor per column. The east column has only 0.5 m of clearance under an obstruction,
below the required 1 m. The two walkable columns have slowness 2 s/m and share component
label zero.

::lens{scenario=splat-analysis.splat-walkable-surface rung=result caption="The overhead splat blocks the east column despite an occupied floor below it."}
::lens{scenario=splat-analysis.splat-walkable-surface rung=graph caption="Voxel slicing, floor choice, cost and four-connected regions."}

{/* parameters: GPUSplatWalkableSurface generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatWalkableSurface` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatWalkableSurface`.

- Packer: `getGPUSplatWalkableSurfaceLatticeParameterValues(grid, minimumElevation, layerHeight, layerCount)`, writes `GPU_SPLAT_WALKABLE_SURFACE_LATTICE_PARAMETER_LENGTH` (7) `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges
  - `minimumElevation` (`number`)
  - `layerHeight` (`number`)
  - `layerCount` (`number`)
- Packer: `getGPUSplatWalkableSurfaceParameterValues(settings?)`, writes `GPU_SPLAT_WALKABLE_SURFACE_PARAMETER_LENGTH` (8) `float32` values.

Parameter-buffer settings packed by `getGPUSplatWalkableSurfaceParameterValues`:

| Field | Type | Description |
|---|---|---|
| `sigmaLevel` (optional) | `number` | Mahalanobis radius of the occupied confidence ellipsoid. Defaults to 3. |
| `minimumOpacity` (optional) | `number` | Rows with lower opacity are excluded from both results. Zero or normal float32 in [0, 1]. Defaults to 1/255. |
| `maximumSlopeDegrees` (optional) | `number` | Maximum tilt from +Z, in degrees. Defaults to 45. |
| `maximumStepHeight` (optional) | `number` | Maximum difference between selected elevations of adjacent cells, in meters. Defaults to 0.25. |
| `minimumHeadroom` (optional) | `number` | Minimum vertical air gap above a floor, in meters. Defaults to 1.8. |
| `flatSlowness` (optional) | `number` | Seconds per meter on a level floor. Defaults to 1. |
| `minimumFloorElevation` (optional) | `number` | Optional lowest eligible floor elevation, in meters. Defaults to -65536. |
| `maximumFloorElevation` (optional) | `number` | Optional highest eligible floor elevation, in meters. Defaults to 65536. |

{/* /parameters */}

### `GPUSplatClearanceCorridor`

Pass 2 to 4,097 ordered `float32x3` waypoints as `path` and set `search: 'exhaustive'`.
The path and packed `GPUSplatScene` use a shared local Cartesian frame in meters with +Z up.
Waypoint coordinates must be finite and within ±65,536 m on every axis. The default
`spatialContext` uses planar coordinates and native metric distances in meters.

Each consecutive pair of waypoints defines one section. For each tested clearance the
contributor constructs a sphere with radius at least the farther endpoint distance from its
rounded center plus the clearance. The sphere encloses the clearance neighborhood along the
whole segment. Consecutive certified spheres share the clearance neighborhood at their common
waypoint. A contact concerns the enclosing sphere. Subdividing long sections can give tighter
bounds.

The contributor tests five evenly spaced levels from `minimumClearance` through
`maximumClearance`, including both endpoints, and keeps the last consecutive certified level.
The limit is 262,144 sphere–splat pairs, counted as five times the section count times the full
scene row count, including masked rows. Use `scene.mask` to exclude geometry outside the intended
obstacle population. Valid opacity, including zero, does not change contact eligibility.
Unmasked malformed rows prevent certification. An empty scene accepts zero-row views at the
end of a buffer and certifies valid sections up to the maximum clearance with valid settings.

The sphere tests use the shared [sigma-level contact predicate](#gpusplatcollisionquery).
A pair can remain unresolved if the smallest effective radius is below `2^-16` of the largest,
the score would exceed finite float32 range, or the numerical bounds cannot separate the
score from the contact threshold. This uses the tested sphere radius including the outward
rounding guard. A distant splat can exceed the score range even with an in-range path.

| Output | Format | Meaning |
| --- | --- | --- |
| `positions` | `float32x3` | Center of the certified section sphere. |
| `radii` | `float32` | Tested sphere radius in meters, including the section extent and outward rounding guard. |
| `clearance` | `float32` | Certified lower bound on Euclidean clearance throughout the section, in meters. |
| `validity` | `uint32` | One for sections in the connected prefix. Centers, radii and clearance are NaN outside the prefix. |
| `obstacleIds` | `uint32` | Lowest contacting source row at the first rejected level, otherwise the lowest unresolved source row or `0xffffffff` if there is no row witness. |
| `rowStatus` | `uint32` | Local result per section, even after a gap in the corridor. |
| `firstBlockedOrUnresolvedSection` | `uint32`, one row | Zero-based index of the first section without a minimum-clearance certificate, or `0xffffffff` if all qualify. |

Allocate exactly `path.length - 1` rows for each section column. Read the witness with its
section code from `GPU_SPLAT_CLEARANCE_CORRIDOR_ROW_STATUS`. A resolved contact takes priority
over unresolved evidence at the same level.

| Code | Meaning |
| --- | --- |
| `clear` (1) | Maximum clearance certified. |
| `blocked` (2) | Minimum-clearance envelope has resolved contact. |
| `unresolved` (3) | Minimum-clearance envelope could not be classified. |
| `clearLimitedByContact` (4) | A lower level was certified and the first rejected higher level had resolved contact. |
| `clearLimitedByUnresolved` (5) | A lower level was certified and the first rejected higher level had unresolved evidence. |

Allocate a one-row `uint32` view for each field in `output.status`. `count` is the connected
prefix length. `complete` is one if every section meets minimum clearance. `invalidCount`
counts unusable waypoints and unmasked malformed splats once each. `unresolvedCount` counts
sections whose minimum clearance remained unresolved. Each scalar is rewritten on replay.
Construction rejects unsupported status fields, including destinations installed by a getter
during capture.

Path and scene contents can change on replay. Supply a packed `parameters` view to change
`sigmaLevel`, `minimumClearance` and `maximumClearance` in that order between submissions.
The view identities and shapes, `search` and `spatialContext` are fixed at construction.

{/* lens:GPUSplatClearanceCorridor */}

{/* parameters: GPUSplatClearanceCorridor generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatClearanceCorridor` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatClearanceCorridor`.

- Packer: `getGPUSplatClearanceCorridorParameterValues(settings?, id?)`, writes `GPU_SPLAT_CLEARANCE_CORRIDOR_PARAMETER_LENGTH` (3) `float32` values.
  - `id` (`unknown`)

Parameter-buffer settings packed by `getGPUSplatClearanceCorridorParameterValues`:

| Field | Type | Description |
|---|---|---|
| `sigmaLevel` (optional) | `number` | Gaussian semi-axis multiplier in [1/256, 16]. Defaults to 3. |
| `minimumClearance` (optional) | `number` | Smallest tested clearance in meters, in [2^-14, 65536]. Defaults to 0.25. |
| `maximumClearance` (optional) | `number` | Largest tested clearance in meters, in [minimumClearance, 65536]. Defaults to max(1, minimumClearance). |

{/* /parameters */}

### `GPUVolumeSplatFit`

Fit axis-aligned Gaussian splats to a single local Cartesian density volume. Adam minimizes
mean squared reconstruction error after scaling the input to unit peak. The fitted splat
columns can be passed on as a standard scene. Multiply the sum of the Gaussian terms by
`output.densityScale` to recover density in input units.

| Prop | Meaning | When it can change |
| --- | --- | --- |
| `search` | Pass `'exhaustive'` to evaluate every fitted Gaussian at each sampled voxel. | Construction |
| `dimensions` | Voxel counts along x, y, and z. Each axis is limited to 8,192 cells. | Construction |
| `volume` | One packed float32 density per voxel at `x + columns * (y + rows * z)`, with optional parallel uint32 `validity`. | Contents per run |
| `splatCount` | Fixed number of output Gaussians, from 1 to 64. | Construction |
| `batchSize` | Maximum samples per update, from 1 to 256. | Construction |
| `maximumIterations` | Adam update budget, from 0 to 128. | Construction |
| `parameters` | Nine float32 words from `getGPUVolumeSplatFitParameterValues`. | Contents per run |
| `output` | Caller-owned splat columns, peak density, tile errors, and status. | Construction |

Voxel centres are `origin + cellSize * (index + 0.5)` along each axis. The optional
`spatialContext` is planar, with native distances and units. Whole volumes are limited to
1,048,576 voxels, subject to the device's storage and allocation limits. A zero validity
flag masks the voxel before counting invalid densities. Eligible densities are zero or
positive normal float32 values up to `GPU_VOLUME_SPLAT_FIT_MAXIMUM_DENSITY`, approximately
1e30. Origin components must be within 65,536 cell widths of zero. Cell size is in
[1e-20, 1e20] and learning rate is in [1e-8, 1], with limits rounded to float32. Initial
sigma is in [0.25, 8192] voxels.

Every encoding starts a fresh fit. Initialization samples with replacement from voxel
masses `round(2^40 * (density / peak))` and gives each splat its sampled density divided
by the peak and splat count as its normalized amplitude. An update uses all usable voxels
if they fit in the batch. Otherwise it draws a uniform minibatch with replacement using
Philox rejection sampling. Adam projects centres to the voxel-centre extent, sigma to
[0.25, 8192] voxels, and normalized amplitude to [0, 1]. A nonzero tolerance enables
loss-plateau stopping on full batches, including a check of the final projected iterate.
Minibatches use the fixed budget. Zero iterations publishes the seeded initialization.
A usable all-zero field converges with zero updates and amplitudes.

| Output | Packed layout and meaning |
| --- | --- |
| `splats` | Exactly `splatCount` rows. `positions` and `scales` are float32x3 in scene units, with linear one-sigma scales. `rotations` are float32x4 identity quaternions `[1, 0, 0, 0]`. `opacities` are float32 amplitudes normalized to [0, 1]. |
| `densityScale` | One float32 row with the peak usable density. Multiply each opacity by this to recover its amplitude. |
| `error` | One row per clipped 4×4×4 tile in x-fastest order. The float32 columns are `maximumAbsoluteError`, `rootMeanSquaredError`, and `peakSignalToNoiseRatio`. The uint32 columns are `validCount` and `precisionLimited`. |
| `status` | One uint32 row per field. `validity` identifies usable frames, `invalidCount` counts unmasked rejected densities, and `approximation` is one for a positive-density fit. `iterationCount` counts completed updates. `converged` and `iterationLimitReached` distinguish stopping from unconverged budget exhaustion. |

Allocate `ceil(columns/4) * ceil(rows/4) * ceil(layers/4)` rows per error column. The
report evaluates the published float32 splats at every usable voxel. Maximum absolute
error and RMSE have input density units. PSNR is `20 * log10(peak / RMSE)` dB, with
`+Infinity` for an exact tile. A tile with no usable voxels or with
`precisionLimited = 1` reports NaN in all three metric columns. The precision flag
conservatively detects contributions whose normalized tails may underflow even though
rescaling could bring them into the normal float32 range. These voxels still count
toward `validCount`.

An unusable frame writes neutral splat rows, a zero peak, and empty tile metrics.
Keep output buffers separate from external inputs, use disjoint writable ranges, and
use a separate allocation for `status.validity` from every splat column. To resample
the fitted scene with `GPUSplatToVoxelGrid`, multiply its density by `densityScale`
and account for that evaluator's support and reach limits. The fit error uses the
untruncated Gaussian sum.

```ts
import type {GPUCommandGraph} from '@luma.gl/graph/api';
import {
  GPUVolumeSplatFit,
  type GPUVolumeSplatFitProps
} from '@luma-contributors/analysis/splat-analysis';

export function addVolumeFit(
  graph: GPUCommandGraph,
  volume: GPUVolumeSplatFitProps['volume'],
  parameters: GPUVolumeSplatFitProps['parameters'],
  output: GPUVolumeSplatFitProps['output']
): void {
  // Allocate 2,048 voxel values, 8 splats, and 32 rows per error column.
  graph.add(new GPUVolumeSplatFit({
    search: 'exhaustive',
    dimensions: [16, 16, 8],
    volume,
    splatCount: 8,
    batchSize: 128,
    maximumIterations: 24,
    parameters,
    output
  }));
}
```

{/* lens:GPUVolumeSplatFit */}

{/* parameters: GPUVolumeSplatFit generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUVolumeSplatFit` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUVolumeSplatFit`.

- Packer: `getGPUVolumeSplatFitParameterValues(settings?)`, writes `GPU_VOLUME_SPLAT_FIT_PARAMETER_LENGTH` (9) `float32` values.

Parameter-buffer settings packed by `getGPUVolumeSplatFitParameterValues`:

| Field | Type | Description |
|---|---|---|
| `origin` (optional) | `readonly [number, number, number]` | Local Cartesian corner of voxel (0, 0, 0), default [0, 0, 0]. |
| `cellSize` (optional) | `number` | Cubic voxel edge in scene units, default 1. |
| `initialSigma` (optional) | `number` | Initial one-sigma length in voxel units, default 1. |
| `learningRate` (optional) | `number` | Adam learning rate in the normalized parameterization, default 0.03. |
| `tolerance` (optional) | `number` | Relative full-batch loss-plateau tolerance in [0, 1], default 0 (disabled). |
| `seed` (optional) | `number` | Unsigned 32-bit seed for initialization and minibatches, default 0. |

{/* /parameters */}

### `GPUVolumeSplatFitSequence`

Fit an ordered sequence of scalar volumes on one local Cartesian grid. Each frame supplies
its own density and optional validity views and its own caller-owned outputs. Dimensions,
spatial context, splat count, optimizer budget and the live `parameters` view are shared.
Frame order and view identities are fixed at construction. Each encoding starts a fresh
sequence and reads the current contents of those views.

The first usable frame uses the seeded initialization described for
[`GPUVolumeSplatFit`](#gpuvolumesplatfit). Subsequent frames start with the last usable
frame's centres, log scales and peak-relative amplitudes in the same Gaussian slots, with
fresh Adam moments and the current frame's peak density. A frame with `status.validity = 1`
can seed the next fit even when it reaches the iteration limit. A usable all-zero frame
keeps the inherited geometry and publishes zero amplitudes. An unusable frame writes neutral
splats, a zero peak and empty diagnostics while preserving the last usable fit for the next
frame. Gaussian identity is the fixed slot index.

Supply 1 to 32 frames within the shared 32,768-command-node budget. Each frame accepts up to
8,192 cells per axis, 1,048,576 voxels, 64 splats, 256 samples per update and 128 updates.
The [single-frame density, parameter and device limits](#gpuvolumesplatfit) also apply.
The contributor evaluates axis-aligned Gaussians using `search: 'exhaustive'`. Multiply
published opacities by the frame's `densityScale` to recover amplitudes in density units.

Allocate all `GPUVolumeSplatFitOutput` fields for each frame, including the clipped
4×4×4 tile diagnostics in `error`, plus one row per field in `frameError`.

| `frameError` field | Format | Meaning |
| --- | --- | --- |
| `maximumAbsoluteError` | float32 | Largest voxel error in input density units. |
| `rootMeanSquaredError` | float32 | RMSE in input density units, with equal weight for every usable voxel, including voxels in clipped tiles. |
| `peakSignalToNoiseRatio` | float32 | PSNR in dB using the whole-frame peak, with `+Infinity` for an exact fit. |
| `validCount` | uint32 | Number of usable voxels, or zero for an empty result. |
| `precisionLimited` | uint32 | One if any tile is flagged or if nonzero whole-frame RMSE may fall below the normal float32 range. |

The three metrics are NaN for empty or precision-limited results. `validCount` still counts
usable voxels when precision is limited. Keep writable ranges disjoint across frames and
keep output buffers separate from input buffers. The frame-error scalars must be writable
in one dispatch, with buffers separate from that frame's `densityScale` buffer. Allocate
`status.validity` separately from the splat columns.

```ts
import type {GPUCommandGraph} from '@luma.gl/graph/api';
import {
  GPUVolumeSplatFitSequence,
  type GPUVolumeSplatFitSequenceProps
} from '@luma-contributors/analysis/splat-analysis';

export function addVolumeFitSequence(
  graph: GPUCommandGraph,
  frames: GPUVolumeSplatFitSequenceProps['frames'],
  parameters: GPUVolumeSplatFitSequenceProps['parameters']
): void {
  // For each frame, allocate 2,048 density values, 8 splats, 32 tile rows and one frame row.
  graph.add(new GPUVolumeSplatFitSequence({
    search: 'exhaustive',
    dimensions: [16, 16, 8],
    splatCount: 8,
    batchSize: 128,
    maximumIterations: 24,
    frames,
    parameters
  }));
}
```

{/* lens:GPUVolumeSplatFitSequence */}

Computation lens coverage is pending (GN-SPL-06).

{/* parameters: GPUVolumeSplatFitSequence generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUVolumeSplatFitSequence` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUVolumeSplatFitSequence`.

- Packer: `getGPUVolumeSplatFitParameterValues(settings?)`, writes `GPU_VOLUME_SPLAT_FIT_PARAMETER_LENGTH` (9) `float32` values.
  - Input port: `parameters`.

Parameter-buffer settings packed by `getGPUVolumeSplatFitParameterValues`:

| Field | Type | Description |
|---|---|---|
| `origin` (optional) | `readonly [number, number, number]` | Local Cartesian corner of voxel (0, 0, 0), default [0, 0, 0]. |
| `cellSize` (optional) | `number` | Cubic voxel edge in scene units, default 1. |
| `initialSigma` (optional) | `number` | Initial one-sigma length in voxel units, default 1. |
| `learningRate` (optional) | `number` | Adam learning rate in the normalized parameterization, default 0.03. |
| `tolerance` (optional) | `number` | Relative full-batch loss-plateau tolerance in [0, 1], default 0 (disabled). |
| `seed` (optional) | `number` | Unsigned 32-bit seed for initialization and minibatches, default 0. |

{/* /parameters */}

### `GPUSplatTSDFFusion`

Fuse camera-z rasters into a shared voxel field and extract the zero crossing with
`GPUSplatToMesh`. Each voxel centre samples the nearest projected pixel centre, with exact ties
toward the higher index. The signed distance is `sdf = depth - voxelCameraZ`, positive toward the
camera. Samples farther than `truncation` behind the surface are skipped. Other samples use `s =
clamp(sdf / truncation, -1, 1)`. Fusion updates the float32 field with `D = (W * D + w * s) / (W +
w)` and stores `min(W + w, maximumWeight)`.

| Prop | Meaning | When it can change |
| --- | --- | --- |
| `depthRaster` | One product from `GPUSplatDepth.port`, carrying depth and validity, the shared camera view, raster shape, sampling and producer status. Fusion accepts camera z and rejects a signed range descriptor. | Contents per run |
| `depthKind`, `depth`, `validity`, `width`, `height` | Raw raster route. Pass `depthKind: 'z'` explicitly. Packed rows run top to bottom. Zero validity masks the depth sample. | Raster contents per run, shape and kind at construction |
| `camera` or `cameraKind` and `cameraParameters` | Raw raster route. Supply a literal perspective or orthographic camera, or a live 24-word camera view packed by `getGPUSplatCameraParameterValues`. The descriptor route uses its own camera. | Kind at construction, contents of the shared view per run |
| `depthStatus` | Optional upstream loss evidence for a raw depth raster. The constructor rejects a separate map alongside `depthRaster`. Use `depthRaster.status` on that route. When supplied, `depthStatus` and `weightStatus` require `precisionCullCount` and accept optional `overflow`, `candidateOverflow`, and `complete`. | Contents per run |
| `pixelWeights`, `weightStatus` | Optional packed float32 confidence raster and its optional producer status. Omit the raster for unit weights. Use the coverage contributor's readable `status` when the weights come from its opacity raster. Nonfinite, nonpositive or subnormal weights skip the update. | Contents per run |
| `grid` | Local Cartesian voxel grid with minimum-corner origin and cubic cells. | Dimensions at construction. Keep the affine fixed while accumulating. |
| `truncation`, `maximumWeight` | Positive normal float32 band width in scene units and cap on accumulated weight. | Per run through `parameters` |
| `parameters` | Optional float32 view of six words from `getGPUSplatTSDFFusionParameterValues(settings, grid)`. Literal settings are uploaded if omitted. | Contents per run |
| `reset` | With valid fusion settings, clears distances to 1 and weights to 0 before integration, including when an incomplete observation is skipped. Defaults to false. | Construction |
| `spatialContext`, `id` | Optional native planar context and contributor ID. | Construction |
| `output` | Caller-owned voxel fields and status views. | Views at construction, contents per run |

| Output | Meaning |
| --- | --- |
| `distances` | Packed float32 normalized signed distances in [-1, 1]. |
| `weights` | Packed float32 accumulated weights. Zero means unobserved. Both fields use `x + nx * (y + ny * z)`. |
| `status.count` | One uint32 word with the number of voxels updated this run. |
| `status.nonfiniteDepthCount` | One uint32 word with the number of voxel lookups that found a nonfinite depth at a nonzero-validity pixel. A pixel may be looked up several times. |
| `status.candidateOverflow` | Required one-row uint32. Set by nonzero `overflow` or `candidateOverflow` from the depth or weight producer. |
| `status.precisionCullCount` | Optional one-row uint32. Sum of distinct depth and weight precision count views, saturated at the uint32 maximum. Any nonzero upstream precision count skips integration. |
| `status.invalidParameters` | Required one-row uint32. One when invalid live fusion settings suppress reset and integration. |
| `status.complete` | Required one-row uint32. One when the submission processes the observation under the skip rules without upstream loss, invalid settings or nonfinite depth under nonzero validity. |

A supplied nonzero `candidateOverflow`, `overflow` or `precisionCullCount`, or a zero `complete`,
skips integration and writes zero integration and nonfinite-depth counts. A live truncation, maximum weight or cell size outside the positive normal
float32 range, or a nonfinite grid origin, sets `invalidParameters` and leaves both voxel fields
untouched, including with `reset: true`. Every submission rewrites all status words. The certificate
applies to the current submission.
Signed orthographic depths are accepted. A perspective
measurement needs positive z even when its validity is one, because a Gaussian's mathematical peak
can lie at or behind the camera. The image and voxel axes each support up to 8192 elements and the
volume supports up to 33,554,432 cells. Each aligned binding must fit the device. Use a local
origin for float32 work.

```ts
import {GPUSplatTSDFFusion} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUSplatVoxelGrid} from '@luma-contributors/analysis/splat-analysis';

type Props = import('@luma-contributors/analysis/splat-analysis').GPUSplatTSDFFusionProps;
declare const graph: GPUCommandGraph;
declare const width: number;
declare const height: number;
declare const cameraDepth: GraphDataView<'float32'>;
declare const depthValidity: GraphDataView<'uint32'>;
declare const depthStatus: import('@luma-contributors/analysis/splat-analysis').GPUSplatDepthRasterPort['status'];
declare const camera: NonNullable<Props['camera']>;
declare const grid: GPUSplatVoxelGrid;
declare const distances: GraphDataView<'float32'>;
declare const weights: GraphDataView<'float32'>;
declare const count: GraphDataView<'uint32'>;
declare const candidateOverflow: GraphDataView<'uint32'>;
declare const nonfiniteDepthCount: GraphDataView<'uint32'>;
declare const precisionCullCount: GraphDataView<'uint32'>;
declare const invalidParameters: GraphDataView<'uint32'>;
declare const complete: GraphDataView<'uint32'>;

graph.add(
  new GPUSplatTSDFFusion({
    width,
    height,
    depth: cameraDepth,
    validity: depthValidity,
    depthKind: 'z',
    depthStatus,
    camera,
    grid,
    truncation: 0.15,
    maximumWeight: 32,
    reset: true,
    output: {
      distances,
      weights,
      status: {count, nonfiniteDepthCount, candidateOverflow, precisionCullCount, invalidParameters, complete}
    }
  })
);
```

The example resets the volume and integrates its first view. Initialize a persistent volume once,
then disable reset for accumulation. When using `GPUSplatCoverage` opacity for confidence, pass
the Coverage instance's readable `status` as `weightStatus`. Pass `distances` as `field` and
`weights` as `weights` to `GPUSplatToMesh`, with the same `grid`, `isovalue: 0`,
`minimumWeight: 0` and `orientation: 'increasing'`. Use the fusion precision destination
and pass `fieldStatus: {candidateOverflow, precisionCullCount, complete}` to the mesh.
Allocate the matching mesh status destinations. Inspect the fusion status for
every submission that contributed to a volume. Keep earlier status views when the application
needs a history of rejected observations.

{/* parameters: GPUSplatTSDFFusion generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatTSDFFusion` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatTSDFFusion`.

- Packer: `getGPUSplatTSDFFusionParameterValues(settings, grid)`, writes `GPU_SPLAT_TSDF_FUSION_PARAMETER_LENGTH` (6) `float32` values.
  - `grid` (`GPUSplatVoxelGrid`)

Parameter-buffer settings packed by `getGPUSplatTSDFFusionParameterValues`:

| Field | Type | Description |
|---|---|---|
| `truncation` | `number` | Signed-distance truncation band, in scene units. Positive normal float32. |
| `maximumWeight` | `number` | Upper bound on the stored accumulated weight. Positive normal float32. |

{/* /parameters */}

### `GPUSplatToMesh`

Where does a voxel field cross a selected density, occupancy or signed-distance value?
`GPUSplatToMesh` extracts the surface as float32 triangles in the local Cartesian scene frame.
It interpolates each crossing along the segment between neighboring voxel centres. Values equal
to the isovalue are on the greater side. Classic marching cubes can leave holes at ambiguous
faces. Grid boundaries and cells excluded by missing samples can also leave an open surface.

| Prop | Meaning |
| --- | --- |
| `field` | Packed `float32` samples, in `x + nx * (y + ny * z)` order. Contents are per-frame. |
| `fieldStatus` | Optional producer evidence in one-row uint32 views. Supply mesh `status.candidateOverflow` for field `overflow` or `candidateOverflow`, and the matching mesh destination for each supplied `approximation`, `unresolvedCount`, `precisionCullCount`, and `complete`. Contents are per-frame. |
| `weights` | Optional packed `float32` view of the same length. All eight cell corners need finite field values and, if supplied, finite weights strictly above `minimumWeight`. Contents are per-frame. |
| `grid` | Minimum-corner `origin`, positive normal float32 `cellSize` and voxel `dimensions`. Numeric affine values can change via `parameters`. Dimensions are fixed at construction. |
| `isovalue` | Initial surface value, default 0. |
| `minimumWeight` | Initial nonnegative threshold for weights, default 0. |
| `parameters` | Optional six-word `float32` view from `getGPUSplatToMeshParameterValues(settings, grid)`. Rewrite its contents to change the affine, isovalue or threshold without rebuilding. |
| `orientation` | Compile-time `'decreasing'` (default) or `'increasing'`. Determines front-face winding and the sign of normals. |
| `spatialContext` | Optional native planar spatial context. Use a local origin to preserve float32 precision. |
| `output` | Caller-owned views described below. Presence, capacities and binding identities are fixed at construction. |
| `id` | Optional node and resource prefix. Choose distinct IDs for multiple instances in one graph. |

| Output | Meaning |
| --- | --- |
| `positions` | Packed `float32x3`, three rows per triangle. Its length divided by 3 defines capacity. |
| `normals` | Optional packed `float32x3`, one unit vector per position. Uses interpolated finite differences. The oriented face normal replaces a zero, unrepresentable or back-facing gradient. |
| `extractionCellIndices` | Optional packed `uint32`, one value per triangle, indexing extraction cells (cubes between voxel samples) in x-fastest order. |
| `status.count` | One `uint32` row. Number of whole triangles written. |
| `status.requiredCount` | One `uint32` row. Unclamped triangle count on the supplied field. A clipped input field can add or remove crossings, so this count does not estimate the complete field's triangle count. |
| `status.overflow` | One `uint32` row. One if the capacity dropped triangles, zero otherwise. |
| `status.candidateOverflow` | Optional one-row uint32. One for reported field capacity loss. |
| `status.approximation` | Optional one-row uint32. One when the field producer reports intentional approximation. |
| `status.unresolvedCount` | Optional one-row uint32. Preserves the producer's tally of unresolved field work. |
| `status.precisionCullCount` | Optional one-row uint32. Preserves the field producer's projection precision cull count. |
| `status.complete` | Optional one-row uint32. Zero for reported field capacity loss, unresolved work, projection precision culls, a zero field certificate, invalid live mesh settings on a grid with extraction cells, or triangle capacity loss. Approximation alone permits a complete extraction. Meshing uses the supplied field. |

Read only the written triangle prefix. Geometry is emitted in extraction-cell order, followed by
table order. The limits are 8,192 voxel samples per axis, 33,554,432 samples in total and 3,728,270
triangles of output capacity. Device buffer and binding limits also apply.

```ts
import {GPUSplatToMesh} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUSplatVoxelGrid} from '@luma-contributors/analysis/splat-analysis';

declare const graph: GPUCommandGraph;
declare const grid: GPUSplatVoxelGrid;
declare const occupancy: GraphDataView<'float32'>;
declare const positions: GraphDataView<'float32x3'>;
declare const count: GraphDataView<'uint32'>;
declare const requiredCount: GraphDataView<'uint32'>;
declare const overflow: GraphDataView<'uint32'>;

graph.add(
  new GPUSplatToMesh({
    grid,
    field: occupancy,
    isovalue: 0.5,
    output: {positions, status: {count, requiredCount, overflow}}
  })
);
```

Wire the `occupancy` or `density` view and status from `GPUSplatToVoxelGrid`, using an isovalue
such as `0.5`. Request `status.complete` when you need an extraction certificate. Inspect the individual status views for the cause of an incomplete extraction.
For `GPUSplatTSDFFusion`, wire `distances` to `field` and `weights` to `weights` with
isovalue zero. Choose the orientation to match the producer's sign convention. Raster and
terrain contributors consume raster grids. For those analyses use the corresponding splat DSM
or section raster, while the mesh is available to triangle-geometry consumers.

{/* parameters: GPUSplatToMesh generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatToMesh` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatToMesh`.

- Packer: `getGPUSplatToMeshParameterValues(settings, grid)`, writes `GPU_SPLAT_TO_MESH_PARAMETER_LENGTH` (6) `float32` values.
  - `grid` (`GPUSplatVoxelGrid`)

Parameter-buffer settings packed by `getGPUSplatToMeshParameterValues`:

| Field | Type | Description |
|---|---|---|
| `isovalue` (optional) | `number` | Isovalue of the extracted surface. Defaults to 0. |
| `minimumWeight` (optional) | `number` | A supplied weight must be strictly above this nonnegative threshold. Defaults to 0. |

{/* /parameters */}

### `GPUMeshWeld`

Pass the output of [`GPUSplatToMesh`](#gpusplattomesh) as `input`. Three consecutive packed
`float32x3` position rows form a triangle, and `input.status.count` gives the live face prefix.
The input requires `count`, `requiredCount` and `overflow`. Declare the local Cartesian
`frame` of the stored XYZ coordinates and use one linear scale across the axes. If the frame
supplies a spatial context, use planar coordinates with metric `native`.

Supply positive normal float32 `weldTolerance` in frame units, or bind `parameters`, a one-word
`float32` view that takes precedence. Rewrite the parameter word for replay. Each XYZ key
component is the nearest integer to the exact quotient of the represented float32 coordinate and
spacing, with exact halves rounded to even. The grid is anchored at stored coordinate zero.
Positions in one cell can differ by up to one spacing per axis. Close positions can fall in
different cells. `output.status.approximation = 1` identifies position quantization.

Allocate the packed `output.positions` and `output.triangles` views as `float32x3` and
`uint32x3`. Vertex IDs follow signed XYZ lexicographic key order. The lowest eligible source
corner row of each key supplies the original XYZ words and its index in `vertexSourceRows`.
Faces preserve source order, winding, duplicates and degenerates, including repeated indices.
`triangleSourceRows` gives the immediate source face row. Both provenance views are packed
`uint32` and match their corresponding output capacities.

A nonfinite coordinate, a rounded key outside ±8,388,607, or invalid runtime spacing excludes the
entire live face and increments `invalidCount`. `requiredVertexCount` and `requiredCount`
count key groups and keyable faces before capacity limits. Vertex capacity retains a prefix in
key order, and faces that reference omitted vertices are skipped. Triangle capacity retains the
first remaining faces. `vertexCount` and `count` delimit the written prefixes, and `overflow`
reports local capacity loss. `complete` is cleared by invalid faces, malformed counts, local
overflow or supplied upstream loss. Upstream loss includes a nonzero `overflow`,
`candidateOverflow`, `unresolvedCount` or `precisionCullCount`, or a supplied `complete`
value other than one. The certificate covers the advertised soup and its reported losses.

Use `weld.mesh` as the input to `GPUMeshExpansion` in the same graph. To feed
`GPUVolumeVoxelization`, read fresh status values after each completed producer submission and
pass the mesh and the matching frame to `getGPUIndexedMeshVoxelizationInputs` from
`@luma-contributors/analysis/gpu-spatial-analysis`. The adapter requires a complete snapshot and
borrows exact live slices. For a separate graph, import the same buffers into that graph and
construct the mesh port there before obtaining those views. Use the same
handoff with `getGPUIndexedMeshSignedDistanceInputs` or
`getGPUIndexedMeshWindingNumberInputs` for mesh field and containment queries.

Computation lens coverage is pending (RO-MESH-01).

{/* lens:GPUMeshWeld */}

{/* parameters: GPUMeshWeld generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUMeshWeld` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUMeshWeld`.

- Packer: `getGPUMeshWeldParameterValues(weldTolerance)`, writes `GPU_MESH_WELD_PARAMETER_LENGTH` (1) `float32` values.
  - `weldTolerance` (`number`)

{/* /parameters */}

### `GPUMeshExpansion`

Pass a `GPUIndexedMeshPort` as `input`. The frame is carried through unchanged. The gather
works with every coordinate space and metric the port accepts, including planar coordinates with
metric `none`. Optional normals and source rows still belong to the graph and can use
vertex-only buffers where their layout permits. The gather reads indexed positions and faces.

Allocate caller-owned `output.positions` as packed `float32x3`, three rows per face, and
`output.triangleSourceRows` as packed `uint32` with one row per output face. Every retained
face preserves its winding, repeated indices and original position words. Each occurrence of a
welded vertex uses the chosen representative. The emitted source rows address the immediate
indexed input in face order.

Live vertex and face counts are clamped to the input capacities. Any face addressing a vertex
outside the live prefix is skipped whole and increments `invalidCount`. `requiredCount` counts
the valid live faces. `count` delimits the first valid faces that fit in the output, and
`overflow` reports local capacity loss. Malformed input counts, invalid indices, local overflow,
upstream count or completeness loss, and supplied smoothing budget exhaustion clear `complete`.

#### Mesh conversion storage and device limits

Both contributors accept empty inputs and bound each packed view to at most 3,728,270 triangles
and 11,184,810 position rows, subject to the device allocation, binding and dispatch limits.
Each status field is one `uint32` row. Read only the live output prefixes. All supplied views
belong to the declaring graph, including inactive geometry and unused companions. Bound views
must support storage access. Writable views must be logically disjoint and aligned binding ranges
must be disjoint within each dispatch. Status words written by separate dispatches can be
adjacent, including `count` and `overflow`.

A nonempty weld needs eight storage bindings per kernel. An empty weld needs four plus one each
for supplied upstream `complete`, `candidateOverflow`, `unresolvedCount` and
`precisionCullCount`. Expansion needs seven, or eight when the input supplies
`iterationLimitReached`. Workgroup, dispatch and binding-count preflight runs before scratch
declaration.

Computation lens coverage is pending (RO-MESH-01).

{/* lens:GPUMeshExpansion */}

### `GPUSplatMeasurement`

The contributor samples the sum of cutoff, opacity-weighted Gaussians at voxel centres, then
extracts an isosurface with classic marching cubes. Overlapping splats contribute to the same
field. Area sums the emitted face areas in squared scene units. Distances are Euclidean
measurements of the retained triangles in scene units. Use one native local Cartesian frame
with the same length unit on all three axes. Physical measurements require a known scene
scale and a reconstruction that represents a surface.

| Prop | Timing | Meaning |
| --- | --- | --- |
| `scene` | Compile-time views, per-frame contents | Packed decoded Gaussian columns as in `GPUSplatToVoxelGrid`, or [resident prepared pages](#paged-scene-inputs). |
| `grid` | Compile-time dimensions, affine may be live | Minimum corner, cubic cell edge length and dimensions in x, y, z order. |
| `comparisonScene` | Compile-time views, per-frame contents | Optional packed or paged second scene on the same grid, affine, support cutoff and level. Supply with `output.comparison`. |
| `queries` | Compile-time kind and views, per-frame contents | Optional homogeneous query batch. Supply with `output.queries`. |
| `parameters` | Per-frame | Optional six-word float32 view from `getGPUSplatMeasurementParameterValues(settings, grid)`, in origin xyz, cell size, support sigma and isovalue order. |
| `maximumTriangles` | Compile-time | Per-scene cap. The effective capacity is at most five triangles per cube and at most 65,536. |
| `maximumVisitedNodes` | Compile-time | BVH nodes visited per search. Defaults to 2,048 and is at most 131,071. |
| `maximumReachCells` | Compile-time | Gaussian scatter reach per axis. Defaults to the maximum of eight cells. |

The default cutoff is three sigma and the default isovalue is 0.5. For the live view, rewrite the
packed values between submissions and keep the grid dimensions fixed. Each axis needs
from two to 8,192 samples. The grid may hold up to 262,144 centres, each scene up to 8,388,608 Gaussian rows
and a query batch up to 262,144 rows, subject to device binding and allocation limits. Grid
corners and query positions must lie within ±1,048,576. Cell size must be at least 2^-24 and
resolve adjacent centres in float32.

The effective `minimumIsovalue` is `n * 2^(b - 94)`, where `n` is the larger declared scene
row count with a minimum of one and `b` is its binary bit length. A paged scene counts all
rows across its pages, including masked rows. The bound leaves one accumulator unit per
possible term. Worst-case fixed-point rounding per cell is half that bound. The standalone
packer checks the one-row floor of 2^-93. Construction and the live parameter pass check
the effective scene-specific floor.

Request at least one caller-owned product plus `output.status`. Each distance product writes
both `distance` and `validity`.

| Output | Meaning |
| --- | --- |
| `surfaceArea` | One float32 area. An empty retained surface has area zero. |
| `queries` | One unsigned distance per query row. Points use `positions`. Closed segments use matching `starts` and `ends`, with coincident endpoints acting as a point. Infinite planes use a point in `origins` and a finite normal with at least one normal float32 component in `normals`. |
| `comparison` | One unsigned minimum distance between the two retained mesh surfaces. A witnessed intersection gives valid zero even when other walks are unresolved. |
| `signedDistanceField` | One row per centre in `x + columns * (y + rows * z)` order. Distances are negative on the high-density side, positive on the low-density side and zero on the mesh. Density equal to the level belongs to the high-density side. |

The field and triangle emission use the same voxel-centre affine. Empty surfaces and malformed
or unresolved queries yield NaN distances with zero validity. A segment search can be left
unresolved when a candidate triangle's smallest altitude is at most 2^-17 times the largest
component of the endpoint offsets from that triangle. Plane evaluation accumulates signed
projections before rounding them to scene units. Output views from separate passes may share
an allocation with disjoint logical byte ranges. Views bound together need disjoint aligned
storage ranges.

| Status | Meaning |
| --- | --- |
| `invalidCount` | Number of unusable unmasked Gaussians and malformed geometry queries. |
| `candidateOverflow` | Voxel reach or triangle capacity loss. Retained triangles can yield partial measurements. |
| `unresolvedCount` | Incomplete scatters and searches, including float32 localization loss, walk-budget exits and geometric ambiguity. |
| `approximation` | Always one for the sampled reconstruction. |
| `complete` | Certification for the requested products, the supplied grid and eligible inputs under the work and capacity limits. |
| `invalidParameters` | Optional flag for a malformed live affine, support radius or isovalue. An invalid frame clears area to zero, distances to NaN, validity to zero and `complete` to zero. |

All status views are one-row uint32. The mesh is clipped to cubes between voxel centres and
can remain open at grid exits or ambiguous marching-cubes faces. Watertightness and physical
reconstruction accuracy depend on the input and sampling.

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSplatMeasurement, getGPUSplatMeasurementParameterValues,
  type GPUSplatMeasurementOutput, type GPUSplatScene, type GPUSplatVoxelGrid
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';

declare const graph: GPUCommandGraph;
declare const scene: GPUSplatScene;
declare const grid: GPUSplatVoxelGrid;
declare const positions: GraphDataView<'float32x3'>;
declare const output: GPUSplatMeasurementOutput & Required<Pick<
  GPUSplatMeasurementOutput, 'queries' | 'surfaceArea' | 'signedDistanceField'
>>;

const values = getGPUSplatMeasurementParameterValues({isovalue: 0.4}, grid);
const settings = new GPUParameterBuffer(graph.device, {
  id: 'measurement-settings', format: 'float32', length: values.length, values
});
graph.add(new GPUSplatMeasurement({
  scene, grid, queries: {kind: 'point', positions},
  parameters: settings.importToGraph(graph), output
}));
```

{/* lens:GPUSplatMeasurement */}

#### Paged scene inputs

Pass `{pages}` as `scene`, `comparisonScene`, or both. `GPUSplatMeasurementPagedProps`
describes the constructor input. `GPUSplatMeasurementProps` describes the packed form.
Each `GPUSplatMeasurementPage` contains a decoded `GPUSplatScene` and an `ownershipMask`
with one packed `uint32` word per row. Use the same native local Cartesian frame and length
unit for all pages and both scenes.

Set exactly one finest-level occurrence of each Gaussian to nonzero across a scene's pages.
Typically that is the row in the page containing its centre. Set coarser hierarchy rows
and redundant halo copies to zero. If a page supplies `scene.mask`, a row contributes only
when both mask words are nonzero. Use `scene.mask` for caller-prepared selections by source
or class. The caller keeps the original colours and semantic IDs and is responsible for
complete, unique ownership. Invalid Gaussian counts apply to eligible rows.

```ts
import {
  GPUSplatMeasurement,
  type GPUSplatMeasurementOutput,
  type GPUSplatMeasurementPagedScene,
  type GPUSplatScene,
  type GPUSplatVoxelGrid
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';

declare const graph: GPUCommandGraph;
declare const west: GPUSplatScene;
declare const east: GPUSplatScene;
declare const westOwnership: GraphDataView<'uint32'>;
declare const eastOwnership: GraphDataView<'uint32'>;
declare const grid: GPUSplatVoxelGrid;
declare const output: GPUSplatMeasurementOutput;

const scene: GPUSplatMeasurementPagedScene = {
  pages: [
    {scene: west, ownershipMask: westOwnership},
    {scene: east, ownershipMask: eastOwnership}
  ]
};
graph.add(new GPUSplatMeasurement({scene, grid, output}));
```

An eligible splat contributes wherever its support reaches on the shared grid, including
across page boundaries. Each global centre has one density sample and each cube owns the
triangles it emits. The signed field keeps x-fastest order. `complete` applies to the
eligible supplied rows under the existing grid, triangle, scatter-reach, visit and
precision limits.

Each scene accepts 1–256 pages, including empty pages, and up to 8,388,608 total rows,
including masked rows, subject to device binding and allocation limits. Page count, order,
layouts and view identities are fixed at construction. Rewrite page geometry, ownership
and scene mask contents between submissions. With one populated page, the contributor
borrows the geometry and ownership mask and allocates a four-byte mask word per row if
it needs to intersect the two masks. With multiple populated pages, it gathers geometry
and the combined mask into graph-owned staging at 48 bytes per supplied row. Each nonempty
page uses two staging passes with packed, row-bounded destination views. The page limit
bounds staging to 512 command nodes per surface.

For packed parity, use the same declared row capacity and equivalent eligible rows for
each surface. The accumulator's fixed-point density unit uses that surface's capacity,
and the minimum isovalue uses the larger capacity when comparing two scenes. Adding even
a masked row can change the minimum accepted isovalue or move a density sample across the
chosen threshold through rounding.

{/* parameters: GPUSplatMeasurement generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatMeasurement` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatMeasurement`.

- Packer: `getGPUSplatMeasurementParameterValues(settings, grid)`, writes `GPU_SPLAT_MEASUREMENT_PARAMETER_LENGTH` (6) `float32` values.
  - `grid` (`GPUSplatVoxelGrid`)

Parameter-buffer settings packed by `getGPUSplatMeasurementParameterValues`:

| Field | Type | Description |
|---|---|---|
| `supportSigma` (optional) | `number` | Mahalanobis cutoff for density terms. Defaults to 3. |
| `isovalue` (optional) | `number` | Density level at least the contributor's minimumIsovalue. Defaults to 0.5. |

{/* /parameters */}

### `GPUSplatCrossSection`

See where Gaussian splat field density, occupancy, colour and semantic class intersect a
horizontal, vertical or oblique section. Build a slice frame with `getSplatSliceCamera` or
`getSplatVerticalSectionCamera`. Each raster is a packed row-major image with row 0 at the top.
Use `getGPUSplatCrossSectionPosition(camera, column, row)` to map a sampled pixel centre back to
scene coordinates. The helper inverts the packed camera in float64, including its encoded
translation, principal point and reciprocal pixel scales.


For a listed Gaussian, the slice frame supplies conic quadratic `Q` and amplitude `A`, corrected
for the Gaussian's distance from the plane. A row contributes when `min(0.99, a) >= minimumAlpha`,
where `a = A * exp(-Q / 2)`. The walk visits the full bounded tile prefix. Density and RGB use
compensated float32 sums in tile visit order, with separate accumulators for the RGB components.
The colour alpha channel stores capped occupancy.

An RGB component with a source magnitude above `2^111` enters the extreme path while retaining its
ordinary prefix. The extreme path rounds the weighted product before each addition and uses a second
correction word to retain rounding lost by the primary correction. On imminent overflow during the
walk, it scales the sum and subsequent terms by `2^-17`. It returns to the original scale when the
leading pair cancels exactly and the second correction is zero. The kernel divides by field density
before restoring scale. Ordinary components retain the existing product expression and native
division. Extreme mixed-sign components use integer nearest-even rounding when the quotient
operands and result are normal float32 values. Rounded products and finite correction precision can
still lose residuals.

| Prop | Timing | Meaning |
| --- | --- | --- |
| `frame` | Compile-time port, per-frame contents | `GPUSplatFrame.port` built with `cameraKind: 'slice'`. Frame loss is conveyed by `frame.status.overflow` and `frame.status.precisionCullCount`. Construction rejects unsupported status fields, including `complete`, `candidateOverflow`, and `unresolvedCount`. |
| `scene` | Compile-time port, per-frame contents | The scene used by the frame. Supply it when requesting `colors` or `dominantFieldSemanticIds`. The requested attributes must be present. |
| `parameters` | Compile-time view, per-frame contents | Two packed float32 words from `getGPUSplatCrossSectionParameterValues`. Overrides literal thresholds. |
| `minimumAlpha` | Graph-owned initial value without `parameters` | Minimum capped contribution in [0, 1]. Defaults to 1/255. |
| `minimumOpacity` | Graph-owned initial value without `parameters` | Inclusive validity threshold in [0, 1], tested on accumulated opacity before rounding. Defaults to 1/255. |
| `maximumTileSplats` | Compile-time | Maximum listed rows inspected per pixel. Defaults to 4096. |
| `output` | Compile-time | Caller-owned output views. Give each its own buffer, separate from input buffers. |
| `id` | Compile-time | Optional graph node prefix. |

| Output | Format | Meaning |
| --- | --- | --- |
| `fieldDensity` | float32 | `sum(a)` over the admitted rows. Can exceed one. `GPUSplatCoverage.output.alphaSum` sums capped alpha. |
| `occupancy` | float32 | `1 - prod(1 - min(0.99, a))`. |
| `validity` | uint32 | One when a positive weight contributed and accumulated opacity reaches `minimumOpacity` before float32 publication, otherwise zero. |
| `colors` | float32x4, optional | `sum(a * RGB) / sum(a)` with occupancy as alpha. Nonfinite source RGB components contribute zero. |
| `dominantFieldRows` | uint32, optional | Scene row of largest positive uncapped `a`, ties by smallest row index. `GPUSplatAttributeRaster.output.dominantRows` ranks slices by capped alpha. |
| `dominantFieldSemanticIds` | uint32, optional | Class of the row selected by uncapped field value, from `scene.semanticIds`. |
| `contributingCount` | uint32, optional | Number of rows meeting the inclusion threshold at a valid pixel. |
| `status.candidateOverflow` | uint32 scalar | One for frame pair or projection loss, or when a tile exceeded the walk cap. Truncated prefixes are still published. |

Invalid pixels use zero for float values and contributing count, and `0xffffffff` for missing rows
and classes. A pixel with no positive contribution is invalid even at threshold zero. The frame
excludes invalid, masked and culled rows. All supplied views are rewritten each submission.

The maximum section axis is 8192 pixels, the maximum tile edge is 64 pixels, and the maximum walk
cap is 65536 rows. The device storage limit applies separately to each raster and to the scratch
binding of one to three words per pixel. Recenter distant local scenes with `GPUSplatTransform` to
preserve float32 resolution.

```ts
import {GPUSplatCrossSection} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUSplatFrame} from '@luma-contributors/analysis/splat-analysis';

declare const graph: GPUCommandGraph;
declare const sliceFrame: GPUSplatFrame;
declare const density: GraphDataView<'float32'>;
declare const occupancy: GraphDataView<'float32'>;
declare const validity: GraphDataView<'uint32'>;
declare const candidateOverflow: GraphDataView<'uint32'>;

const section = new GPUSplatCrossSection({
  frame: sliceFrame.port,
  output: {fieldDensity: density, occupancy, validity, status: {candidateOverflow}}
});
graph.add(sliceFrame);
graph.add(section);
```

Compare field density with `GPUSplatToVoxelGrid` where a section pixel and voxel share a centre,
the section pixel is valid, both results have full candidate coverage, and both include the same
Gaussian terms. The section uses tile membership and an alpha cutoff for inclusion. The voxel grid
applies the 3D support ellipsoid to density and uses its alpha cutoff for count. For example, a
single centred unit isotropic splat of opacity 1/512 gives section field density 0 at an invalid
pixel when `minimumOpacity = 0` and the default alpha cutoff applies. At the same sample point,
voxel density is 1/512 and voxel count is 0. Setting the section alpha cutoff to zero admits the
term and yields a valid pixel.

For Gaussian field isolines or zonal means, pass `fieldDensity` and `validity` as a
`GPURasterBand` with an affine expressed in the plane's own axes. For example, pass the band to
`GPUIsolines`, `GPURasterProfile`, or `GPURasterZonalStatistics`. A centred unit-opacity splat
gives field density 1 and coverage alpha sum approximately 0.99, which fall on opposite sides of
an isoline level of 0.995. Vertical and oblique sections use section coordinates. For a slab
integral, sum parallel sections weighted by their spacing.

#### `GPUSplatCrossSectionOperation`

Add this named form to a `GPUGraph` to pass section rasters to a downstream profile. Copy the
local Cartesian slice frame's dimensions, tile size and scene row count. Supply one packed
chunk per graph input. Bind fresh input data on each invocation as needed. Names, shape, walk cap
and output selection are fixed when the operation is constructed.

Use the same packed camera parameters and projected records as `GPUSplatCrossSection`. For a
well-formed frame, the last CSR tile offset equals `frame.status.count` and can be smaller than
`frame.sceneRows` capacity. Required status names bind uint32 values for `count`, `requiredCount`,
`overflow` and `precisionCullCount`. Supply `invalidCount` when available. Additional diagnostics can
be graph names for uint32 vectors or `{value, format}` descriptors for other supported mixed-graph
numeric vector formats. Class-backed status getters can supply names. The shared reader accepts
`overflow` and `precisionCullCount` as frame loss evidence and rejects unsupported loss fields,
including `inputIncomplete` and `complete`, even when a proxy hides them from enumeration.

```ts
import {GPUSplatCrossSectionOperation} from '@luma-contributors/analysis/splat-analysis';
import type {GPUGraph} from '@luma.gl/graph/api';

declare const graph: GPUGraph;
// Declare these packed inputs through the graph or supply them from preceding stages.
graph.add(new GPUSplatCrossSectionOperation({
  frame: {
    cameraKind: 'slice',
    width: 3,
    height: 2,
    tileSize: 2,
    rowCount: 2,
    cameraParameters: 'slice-camera',
    records: 'projected-splats',
    tileOffsets: 'tile-offsets',
    sceneRows: 'tile-scene-rows',
    status: {
      count: 'live-pairs',
      requiredCount: 'required-pairs',
      overflow: 'pair-overflow',
      precisionCullCount: 'precision-culls'
    }
  },
  output: {
    fieldDensity: 'section-density',
    occupancy: 'section-occupancy',
    validity: 'section-validity',
    status: {candidateOverflow: 'section-loss'}
  }
}));
```

The optional scene uses the frame's original scene row order. Supply scene colors for
`output.colors` and scene semantic IDs for `output.dominantFieldSemanticIds`. Colors accept
`float32x4` or one `uint32` word of packed RGBA8 per row, with red in the low byte. The adapter
views the packed bytes as `unorm8x4`.

Each raster has `width * height` rows in row-major image order. `fieldDensity` and `occupancy`
are float32, `validity` is uint32, optional `colors` is float32x4, and optional
`dominantFieldRows`, `dominantFieldSemanticIds` and `contributingCount` are uint32. Density sums
admitted uncapped Gaussian values and can exceed one. Occupancy uses capped alpha. Invalid pixels
have zero field density, occupancy, validity, color and count, and `0xffffffff` for missing rows
and class IDs.

Carry `validity` and the one-row uint32 `output.status.candidateOverflow` into the downstream
operation. Capacity loss, precision culls and a tile exceeding its walk cap set
`candidateOverflow`. The rasters describe the available prefix in that case.

Bind `parameters` to the two float32 words from
[`getGPUSplatCrossSectionParameterValues`](#gpusplatcrosssection-parameters) to update both
thresholds through graph inputs. Otherwise `minimumAlpha` and `minimumOpacity` are fixed at
construction and each defaults to `1 / 255`. The operation ID defaults to
`gpu-splat-cross-section`. Image axes allow 1–8192 pixels, tile edges allow 1–64 pixels,
and `maximumTileSplats` allows 1–65536, defaulting to 4096. The shared command-node and device
storage-binding limits apply, including scratch of one to three words per pixel.

{/* parameters: GPUSplatCrossSection generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatCrossSection` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatCrossSection`.

- Packer: `getGPUSplatCrossSectionParameterValues(settings?)`, writes `GPU_SPLAT_CROSS_SECTION_PARAMETER_LENGTH` (2) `float32` values.

Parameter-buffer settings packed by `getGPUSplatCrossSectionParameterValues`:

| Field | Type | Description |
|---|---|---|
| `minimumAlpha` (optional) | `number` | Smallest contributing capped alpha in [0, 1]. Defaults to 1 / 255. |
| `minimumOpacity` (optional) | `number` | Smallest valid occupancy in [0, 1]. Defaults to 1 / 255. |

{/* /parameters */}

## Geospatial products

### `GPUSplatOrthomosaic`

Produces an RGBA image for a north-up grid, looking straight down at the splat scene. Each pixel
composites base colours in the frame's depth order. Splat alpha is `min(0.99, amplitude * exp(-Q /
2))` for the projected conic quadratic `Q`. Each splat that reaches `minimumAlpha` adds `T * alpha
* color.rgb`, where `T` is the transmittance from the preceding splats. Float32 opacity is one
minus the product of the visited `1 - alpha` terms. The walk stops below transmittance `1e-4`.
Straight RGB divides the accumulated RGB by opacity at valid pixels.

Build the frame with `getSplatNadirCamera(grid, elevations)` and pass the same grid to
`getRasterGridAffineFromSplatGrid`. The camera helper accounts for the rounding of the west and
north edges when packed into a float32 translation. The affine describes area pixels in the local
scene frame, with the northern row first. It applies when the per-frame camera is nadir.
Perspective and slice frames are rejected. The product uses base colour, the usual choice for a
nadir mosaic. View-dependent spherical harmonics and CRS conversion are outside its scope.

| Prop | Meaning |
| --- | --- |
| `id` | Optional compile-time graph node ID prefix. |
| `frame` | `GPUSplatFramePort` from an orthographic frame. Kind, dimensions, tile layout and view identities are fixed at construction. Frame contents may change per submission. |
| `scene` | Original scene or an object with its `colors` view, one packed linear `float32x4` or `unorm8x4` row per frame row. Contents may change per submission. The colour alpha channel is ignored. |
| `parameters` | Optional per-frame two-word float32 view from `getGPUSplatOrthomosaicParameterValues`, ordered as `[minimumAlpha, minimumOpacity]`. |
| `minimumAlpha` | Literal fallback if `parameters` is omitted. In `[0, 1]`, default `1 / 255`. |
| `minimumOpacity` | Literal fallback if `parameters` is omitted. In `[0, 1]`, default `1 / 255`, as in Coverage. |
| `premultiplied` | Compile-time choice. Defaults to `false` for straight RGB. Set to `true` to retain the weighted RGB sum. |
| `packedColorTransfer` | Compile-time RGB transfer for `packedColors`. `'linear'` clamps to `[0, 1]`. `'srgb'` clamps then encodes RGB. Alpha remains linear. Defaults to `'linear'`. |
| `maximumTileSplats` | Compile-time walk cap in `[1, 65536]`. Defaults to 4096. |
| `output` | Caller-owned views. Each must use a different buffer from all inputs and other outputs. |

| Output | Meaning |
| --- | --- |
| `colors` | Required `float32x4` linear RGBA, one packed row per pixel. Invalid pixels are transparent black. |
| `packedColors` | Optional `uint32` RGBA8, red in the least significant byte and alpha in the most significant byte. Invalid pixels are zero. The word order matches `rgba8unorm`. Honour texture-copy row alignment when uploading the tightly packed raster. |
| `validity` | Required `uint32` raster. One when at least one positive weight contributes and accumulated opacity reaches `minimumOpacity` before rounding the stored alpha. Zero otherwise. |
| `status.candidateOverflow` | Required one-row `uint32`, set to one when the frame reports pair or projection loss or any tile exceeds the walk cap. The bounded raster is still written. The scalar is rewritten on every submission. |

Each raster has exactly `width * height` rows. Masked, culled and geometrically invalid rows are
already omitted by the frame. Nonfinite RGB components contribute zero. Each image axis is capped
at 8192, tile edges at 64 and the per-tile walk at 65536. Aligned storage bindings are also
subject to the device limit.

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSplatFrame,
  GPUSplatOrthomosaic,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  getGPUSplatCameraParameterValues,
  getRasterGridAffineFromSplatGrid,
  getSplatNadirCamera
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/api';
import type {GPUSplatFrameOutput, GPUSplatRasterGrid, GPUSplatScene} from '@luma-contributors/analysis/splat-analysis';

type Output = import('@luma-contributors/analysis/splat-analysis').GPUSplatOrthomosaicProps['output'];
declare const graph: GPUCommandGraph;
declare const scene: GPUSplatScene;
declare const grid: GPUSplatRasterGrid;
declare const frameOutput: GPUSplatFrameOutput;
declare const mosaicOutput: Output;

// scene, frameOutput and mosaicOutput use views owned by graph.
const {width, height} = grid;
const camera = getSplatNadirCamera(grid, {topElevation: 20, bottomElevation: -5});
const cameraBuffer = new GPUParameterBuffer(graph.device, {
  id: 'mosaic-camera',
  format: 'float32',
  length: GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  values: getGPUSplatCameraParameterValues(camera)
});
const frame = new GPUSplatFrame({
  scene,
  width,
  height,
  cameraKind: camera.kind,
  cameraParameters: cameraBuffer.importToGraph(graph),
  output: frameOutput
});
graph.add(frame);
graph.add(new GPUSplatOrthomosaic({frame: frame.port, scene, output: mosaicOutput}));
const rasterGrid = getRasterGridAffineFromSplatGrid(grid);
```

The same frame and grid can produce elevations through `GPUSplatToDSM`. Pair the resulting DSM
with the mosaic for a terrain drape. Downstream point extraction needs the floating
`mosaicOutput.colors` raster, its companion `mosaicOutput.validity`, and its
`mosaicOutput.status.candidateOverflow` evidence. For scalar `GPURasterProfile` or
`GPURasterZonalStatistics` inputs, extract a packed float32 channel and pair it with
`mosaicOutput.validity` and `rasterGrid` using `makeGPURasterBand`.

{/* parameters: GPUSplatOrthomosaic generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatOrthomosaic` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatOrthomosaic`.

- Packer: `getGPUSplatOrthomosaicParameterValues(settings?)`, writes `GPU_SPLAT_ORTHOMOSAIC_PARAMETER_LENGTH` (2) `float32` values.

Parameter-buffer settings packed by `getGPUSplatOrthomosaicParameterValues`:

| Field | Type | Description |
|---|---|---|
| `minimumAlpha` (optional) | `number` | Smallest contributing splat alpha, in [0, 1]. Defaults to 1 / 255. |
| `minimumOpacity` (optional) | `number` | Smallest valid pixel opacity, in [0, 1]. Defaults to 1 / 255. |

{/* /parameters */}

### `GPUSplatToDSM`

What visible elevation does each cell of a north-up raster represent? Build a frame with
`getSplatNadirCamera` and choose the first surface that reaches the opacity threshold, a
blending-weight mean, the median crossing, the strongest blended return, or the lowest eligible
visible surface. The result uses float32 scene units and preserves row 0 at the north edge.

| Prop | Meaning |
| --- | --- |
| `id` | Optional compile-time graph node prefix. |
| `frame` | Compile-time view layout and dimensions from a nadir `GPUSplatFrame.port`. View contents, including camera top elevation, can change each submission. |
| `elevationRaster` | Optional fixed-grid handoff. Supply the same `grid` used to build the nadir camera, plus an optional `bandId` and `verticalDatum`. |
| `scene` | The original decoded scene used to build the frame. Required when `splatDepth` is omitted or set to `'ray-maximum'`. For explicit `'center'` sampling, omit it. The packed row shapes are fixed and their contents can change with the frame. |
| `spatialContext` | Optional planar coordinate declaration with a native linear metric. Geographic degrees must be projected to a local frame before building the graph. |
| `surface` | Compile-time selection. `'first-surface'` takes the first row where opacity reaches `firstSurfaceOpacity` and is the default. `'expected'` uses `sum(w * depth) / sum(w)`. `'median'` takes the first row where transmittance reaches 0.5 or less. `'maximum-weight'` selects the greatest two-word blending weight, with exact ties resolved by centre depth then scene row. `'last-surface'` takes the lowest visible row with `w >= lastSurfaceMinimumWeight`. All selections require a positive-weight contribution. |
| `splatDepth` | Compile-time `'ray-maximum'` (default) or `'center'`. Ray-maximum evaluates the position of greatest Gaussian density on the vertical ray through the cell centre. Centre depth uses one elevation over the splat footprint, so slopes can form steps. For centre depth, omit `scene`. |
| `parameters` | Optional live float32 thresholds packed by `getGPUSplatToDSMParameterValues`. When omitted the literal settings stay fixed. |
| `minimumAlpha` | Smallest accepted sample alpha, default 1/255. |
| `minimumOpacity` | Minimum accumulated opacity of a valid cell, default 1/255. |
| `firstSurfaceOpacity` | First-surface opacity crossing threshold, default 0.5. |
| `lastSurfaceMinimumWeight` | Lowest eligible blending weight for last-surface, default 1/255. |
| `maximumTileSplats` | Compile-time visit cap, default 4,096. |
| `output` | Caller-owned views with fixed dimensions and independent buffers. |

All thresholds are in [0, 1]. Blending weight is `w = T * alpha` and the walk ends when transmittance
`T` falls below 1e-4. The camera supplies `topElevation` from the same view matrix the frame read.
The result is `topElevation - depth`. The frame already excludes invalid, masked and culled rows.
Last-surface can reveal lower returns under semitransparent cover within the walk's weight budget.
Opaque cover can leave no supported ground return.

| Output | Meaning |
| --- | --- |
| `elevations` | `width * height` float32 scene elevations. Invalid cells are zero. |
| `validity` | `width * height` uint32 words. One means a positive-weight surface was selected and the walk reached minimum opacity before rounding. Zero is no data. |
| `opacity` | Optional float32 accumulated opacity in valid cells. Invalid cells are zero. |
| `heightRange` | Optional float32 highest minus lowest positive-weight contribution in each valid cell. Zero on invalid cells or if the span exceeds float32 range. |
| `status.validCount` | One uint32 tally of cells with validity one anywhere in the raster. |
| `status.candidateOverflow` | One uint32, set to one for frame pair or projection loss or a tile list exceeding the walk cap. A nonzero value applies to the submission as a whole, including cells with valid computed values. |

An image axis may have at most 8,192 cells. Each tile edge may have at most 64 pixels and a walk
may inspect at most 65,536 rows. The device's binding limit also bounds each packed view. A
larger scene origin reduces float32 precision, so use a local frame. Pass every downstream
consumer the same grid affine and validity raster.

```ts
import {
  GPUSplatFrame,
  GPUSplatToDSM,
  getGPUSplatCameraParameterValues,
  getSplatNadirCamera
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUSplatFrameOutput, GPUSplatRasterGrid, GPUSplatScene} from '@luma-contributors/analysis/splat-analysis';

declare const graph: GPUCommandGraph;
declare const grid: GPUSplatRasterGrid;
declare const cameraBuffer: import('@luma-contributors/analysis/analysis-core').GPUParameterBuffer<'float32'>;
declare const cameraParameters: GraphDataView<'float32'>;
declare const scene: GPUSplatScene;
declare const frameOutput: GPUSplatFrameOutput;
declare const elevations: GraphDataView<'float32'>;
declare const validity: GraphDataView<'uint32'>;
declare const validCount: GraphDataView<'uint32'>;
declare const candidateOverflow: GraphDataView<'uint32'>;

const camera = getSplatNadirCamera(grid, {topElevation: 80, bottomElevation: -5});
cameraBuffer.write(getGPUSplatCameraParameterValues(camera));
const frame = new GPUSplatFrame({
  scene,
  cameraKind: camera.kind,
  cameraParameters,
  width: grid.width,
  height: grid.height,
  output: frameOutput
});
graph.add(frame);
const dsm = new GPUSplatToDSM({
  frame: frame.port,
  scene,
  elevationRaster: {grid, bandId: 'surface'},
  output: {elevations, validity, status: {validCount, candidateOverflow}}
});
graph.add(dsm);
const elevation = dsm.outputElevation;
if (!elevation) throw new Error('DSM elevation raster is required');
const {grid: rasterGrid, band: elevationBand} = elevation;
```

In the snippet, `cameraParameters` is the graph view of `cameraBuffer`, starting at byte 0.
The frame outputs and DSM rasters are preallocated caller views. Use `grid: rasterGrid` and
`elevation: elevationBand` in `GPUTerrainDerivatives` for slope and aspect, `GPUTerrainCurvature`,
`GPUTerrainFlow`, or `GPUTerrainViewshed`. Use `grid: rasterGrid` and `values: elevationBand` in
`GPURasterProfile` or `GPURasterZonalStatistics`. Zonal statistics can take
`incompleteSources: [candidateOverflow]` with `output.status.incomplete` wired.

#### Matching depth and variance

`GPUSplatDepth` and `GPUSplatToDSM` default to a first-surface crossing of 0.5 and a
minimum opacity of 1/255. Use the same thresholds when comparing a Profile station with
a DSM cell centre. On the same nadir frame, use
`depthKind: 'z'` and the original scene with `splatDepth: 'ray-maximum'` in
`GPUSplatDepth` to match the terrain defaults. Alternatively, choose
`splatDepth: 'center'` for DSM and Profile to match the Depth default. Use the same
walk settings.

For each epoch in a change analysis, construct `GPUSplatDepthVariance` with the same
frame, `splatDepth`, minimum alpha, minimum opacity, and tile-walk cap as the DSM.
For a default DSM, explicitly supply `splatDepth: 'ray-maximum'`, the original
`scene`, and `depthKind: 'z'` to DepthVariance. A centre-sampled DSM pairs with
DepthVariance's default centre camera-z sampling. Use the variance in squared scene
units and its validity when wiring the epoch. With Profile, dispersion at the cell
centre is a standard deviation in scene units. Squaring it yields the corresponding
variance for the same walk and sampling mode.

#### Ground-model composition

For a raster-only ground approximation, apply a grayscale opening. Use `GPURasterErosion`
from `@luma.gl/graph/gpu-raster` with `input: elevationBand`, DSM `width` and `height`, a
window `radius` in cells (at most eight), and caller-owned float32 `output` and uint32
`outputValidity`. Then use `GPURasterDilation` at the same dimensions, radius and structuring
element, binding the erosion values and flags as a float32 buffer band. Keep the DSM
`rasterGrid`, including its southward rows, for the opened band. This estimates a smooth
lower surface where a filter window reaches exposed ground. A larger roof or dense canopy
can survive the opening and steep terrain can be smoothed.

A digital terrain model (DTM) needs classified ground. Use the decoded `scene.positions` and a
separate uint32 classification column as `GPUPointCloudSMRF.positions` and `classifications`. Pass
a point-aligned `mask` if applicable. Choose the matching point-cloud grid with `origin:
[grid.westEdge, grid.northEdge - grid.height * grid.cellSize]`, `width: grid.width`, `height:
grid.height`, `cellSize: grid.cellSize`, and `rowDirection: 'south'`. For a one-unit grid, for
example, start with `window: 8` and the default class 2, then tune the window and thresholds to
the terrain and object size. Use `GPUPointCloudSMRF.output.outputClassifications` as
`GPUPointCloudSurfaces.classifications`, the same packed positions and grid as `positions` and
`grid`, and the same `groundClass`. Only pass points intended for terrain estimation to the
surfaces stage, since it has no point-mask prop. For a masked selection, compact the retained
points and their labels in matching row order before applying both stages. The ground raster is
`GPUPointCloudSurfaces.output.terrain`. A cell has direct ground support when its
`output.coverage` has `GPU_POINT_CLOUD_COVERAGE_GROUND` (bit 2). Use
`GPUPointCloudCoverageValidity` with `GPUPointCloudSurfaces.output.coverage` as `coverage` and
wire its three output views. Use its `output.terrainValidity` in the DTM band so cells containing
only non-ground points remain unsupported. The north-up classified DTM and the DSM align directly.
For height above ground, use `GPURasterBandMath` from `@luma.gl/graph/gpu-raster` with the DSM band as `left`, the DTM band as
`right` and `operation: 'subtract'`. Pass the same `width` and `height` and supply `output` and
`outputValidity`. The result's validity requires support in both bands.

`GPUPointCloudGround` is an alternate classification stage given a co-registered
`minimumSurface` and `coverage` from the same input points. A first-surface DSM measures
top elevations and cannot supply that minimum surface. Use the same point-grid dimensions,
cell size and row direction through classification and rasterization.

This fragment uses input points and classification views filtered to the intended point set.

```ts
import {
  GPUPointCloudCoverageValidity, GPUPointCloudSMRF, GPUPointCloudSurfaces,
  type GPUPointCloudCoverageValidityOutput, type GPUPointCloudSMRFOutput,
  type GPUPointCloudSurfacesOutput, type PointCloudRasterGrid
} from '@luma-contributors/analysis/pointcloud-analysis';
import type {GPUSplatRasterGrid} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';

declare const graph: GPUCommandGraph;
declare const splatGrid: GPUSplatRasterGrid;
declare const positions: GraphDataView<'float32x3'>;
declare const classifications: GraphDataView<'uint32'>;
declare const classified: GPUPointCloudSMRFOutput;
declare const surfaces: GPUPointCloudSurfacesOutput;
declare const flags: GPUPointCloudCoverageValidityOutput;

const grid: PointCloudRasterGrid = {
  origin: [splatGrid.westEdge, splatGrid.northEdge - splatGrid.height * splatGrid.cellSize],
  width: splatGrid.width, height: splatGrid.height, cellSize: splatGrid.cellSize, rowDirection: 'south'
};
graph.add(new GPUPointCloudSMRF({
  positions, classifications, grid, window: 8 * grid.cellSize, groundClass: 2, output: classified
}));
graph.add(new GPUPointCloudSurfaces({
  positions, classifications: classified.outputClassifications, grid, groundClass: 2, output: surfaces
}));
graph.add(new GPUPointCloudCoverageValidity({coverage: surfaces.coverage, output: flags}));
const terrainBand = {
  id: 'classified-terrain', format: 'float32',
  storage: {kind: 'buffer', values: surfaces.terrain}, validity: flags.terrainValidity
} as const;
```

{/* parameters: GPUSplatToDSM generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatToDSM` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatToDSM`.

- Packer: `getGPUSplatToDSMParameterValues(settings?)`, writes `GPU_SPLAT_TO_DSM_PARAMETER_LENGTH` (4) `float32` values.

Parameter-buffer settings packed by `getGPUSplatToDSMParameterValues`:

| Field | Type | Description |
|---|---|---|
| `minimumAlpha` (optional) | `number` | Smallest contributing alpha. Defaults to 1 / 255. |
| `minimumOpacity` (optional) | `number` | Smallest accumulated opacity for a valid cell. Defaults to 1 / 255. |
| `firstSurfaceOpacity` (optional) | `number` | First-surface crossing threshold. Defaults to 0.5. |
| `lastSurfaceMinimumWeight` (optional) | `number` | Least blending weight eligible for last-surface selection. Defaults to 1 / 255. |

{/* /parameters */}

### `GPUSplatViewshed`

How much light reaches each target through a Gaussian splat scene? A perspective frame starts
at the observer. An orthographic frame tests parallel rays, such as the shadows cast along a
sun direction. The float32 result at the target's exact projected position is
`T = prod(1 - alpha)` over contributing splats with centre depth strictly below
`targetDepth - depthBias`. The walk terminates at `T < 1e-4`. Broad splats occlude at their
centre depth, like slabs. A positive depth bias on the order of one local splat scale reduces
self-occlusion. Negative bias extends the walk beyond the target.

Perspective targets need positive normal camera depth. Both projections exclude targets
past the far boundary or outside the half-open image. A tagged nadir camera checks the
packed scene elevation at the bottom boundary. The frame's near plane clips splat centres.

| Prop | Meaning |
| --- | --- |
| `frame` | Perspective or orthographic `GPUSplatFrame.port`. The target projection reads the same packed camera. |
| `targets` | Packed `float32x3` scene positions, in the same local frame as the splats. |
| `targetValidity` | Optional packed uint32 view aligned with `targets`. Zero marks an invalid row, even with finite XYZ. |
| `targetCount` | Optional live uint32 count scalar for compact targets. Rows at or above this count are inactive. The walk only reads rows within target capacity. |
| `targetStatus` | Optional target-producer `overflow`, `candidateOverflow`, `approximation`, and `complete` scalars. Nonzero overflow or approximation, or zero completeness, signals loss. |
| `gridBounds` | Optional authored scene bounds for a north-up nadir frame, four float32 words packed by `getGPUSplatElevationProfileGridBounds`. Update them with the camera. With no view, nominal bounds are recovered from the packed camera. |
| `spatialContext` | Optional planar, native coordinate declaration. |
| `parameters` | Optional packed settings from `getGPUSplatViewshedParameterValues`. Values can change on each submission. |
| `minimumAlpha` | Smallest contributing alpha in `[0, 1]`, default `1/255`. |
| `visibilityThreshold` | Inclusive visible transmittance in `[0, 1]`, default `0.5`. |
| `depthBias` | Finite signed offset in scene units, default zero. |
| `maximumTileSplats` | Compile-time walk cap, default 4096. |
| `output` | Caller-owned views listed below, using distinct buffers. |
| `id` | Optional compile-time graph node prefix. |

Literal settings are used when the packed settings view is omitted. Fill packed settings and
camera views with their packers. Shape, view identities and optional outputs are compile-time.

| Output | Meaning |
| --- | --- |
| `transmittance` | Target-aligned float32. Outside, invalid and inactive targets receive zero. |
| `targetStatus` | Target-aligned uint32. `0` visible, `1` occluded, `2` outside the frame, `3` invalid or masked target, `4` the tile cap may omit a contributor before the depth cutoff, `5` inactive compact suffix. A first uninspected depth at or beyond the cutoff can resolve the target even when all inspected rows fail the alpha test. |
| `occluderRows` | Optional uint32 scene row with the largest `T_before * alpha`, or `0xffffffff` when none. |
| `occluderDepths` | Optional float32 centre depth of the reported occluder, or zero when none. |
| `status.visibleCount` | One uint32 row counting visible codes for the available targets and candidates. |
| `status.candidateOverflow` | One uint32 row combining observer-frame loss, any over-cap tile, target-producer loss and a live count above capacity. With missing observer candidates, the result bounds the full product over eligible rows before floor termination, subject to float32 rounding. Frame loss can put the reported value above or below the full frame's floor-terminated value. The reported occluder is provisional. |

The viewshed accepts up to 8,388,608 targets and at most 65,536 listed splats per target.
Frame axes are at most 8,192 pixels and tile edges at most 64 pixels. All bound views and
scratch also need to fit the device. Masked, invalid and culled scene rows were excluded by
the frame. Outside, invalid and inactive targets always receive the documented fill values.

```ts
import {GPUSplatViewshed} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUSplatFrame} from '@luma-contributors/analysis/splat-analysis';

declare const graph: GPUCommandGraph;
declare const observerFrame: GPUSplatFrame;
declare const targets: GraphDataView<'float32x3'>;
declare const transmittance: GraphDataView<'float32'>;
declare const targetStatus: GraphDataView<'uint32'>;
declare const visibleCount: GraphDataView<'uint32'>;
declare const candidateOverflow: GraphDataView<'uint32'>;

graph.add(observerFrame);
graph.add(new GPUSplatViewshed({
  frame: observerFrame.port,
  targets,
  depthBias: 0.1,
  output: {
    transmittance,
    targetStatus,
    status: {visibleCount, candidateOverflow}
  }
}));
```

Use `GPUSplatDepthToPointCloud` with a nadir z-depth raster to supply packed ground or surface
targets. Pass its output `positions` as `targets`, its output `status` as input `targetStatus`,
and either fixed-layout `validity` as `targetValidity` or compact `status.count` as `targetCount`.
Request the cloud's `candidateOverflow` when carrying upstream depth loss, which may come from
a different frame than the observer's. Fixed rows retain their raster alignment. Use compact
source `ids` to place live targets back on the raster for zonal analysis. For a full-circle query,
`getSplatCubeFaceCameras(eye, {width, near, far, overlapSeams: true})` supplies six square,
slightly overlapping cameras in +X, −X, +Y, −Y, +Z, −Z order.
Build a frame and a viewshed per face with distinct IDs. Choose the first face per target
whose status is in-frame, and retain candidate loss. The first four cameras use +Z as up.
The +Z camera uses +Y and the −Z camera uses −Y. The overlap keeps exact cube seams inside
the half-open images after float32 packing.

{/* parameters: GPUSplatViewshed generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatViewshed` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatViewshed`.

- Packer: `getGPUSplatViewshedParameterValues(settings?, id?)`, writes `GPU_SPLAT_VIEWSHED_PARAMETER_LENGTH` (3) `float32` values.
  - `id` (`string`)

Parameter-buffer settings packed by `getGPUSplatViewshedParameterValues`:

| Field | Type | Description |
|---|---|---|
| `minimumAlpha` (optional) | `number` | Smallest contributing alpha in [0, 1]. Defaults to 1 / 255. |
| `visibilityThreshold` (optional) | `number` | Smallest visible transmittance in [0, 1], inclusive. Defaults to 0.5. |
| `depthBias` (optional) | `number` | Signed scene-unit offset subtracted from target depth. Defaults to zero. |

{/* /parameters */}

### `GPUSplatElevationProfile`

Sample a surface under a road centreline, river or transect directly in a Gaussian splat scene. At
each exact scene XY, the contributor composites the nadir frame's depth-ordered Gaussian
contributions using `w = T * alpha`. Elevation is `topElevation - depth`, where the packed nadir
view matrix supplies the top at word 14. Expected depth is the weighted mean. First surface and
median return the depth at the first accumulated-opacity crossing of `firstSurfaceOpacity` and 0.5
respectively. Both selections and opacity validity require a positive-weight visit and compare the
two-word transparency before rounding the published opacity. Dispersion is the weighted standard
deviation of the contributing elevations. Ray-maximum depth uses the maximum Gaussian response
along the vertical ray and approaches the local plane elevation for thin splats.

| Prop | Meaning |
| --- | --- |
| `frame` | `GPUSplatFrame.port` from a north-up nadir camera. The image and tile shape are fixed. Packed camera contents may change between runs. |
| `scene` | Scene used by the frame. Required for ray-maximum depth, which uses live scales and rotations. Omit it in centre mode. |
| `stations` | Packed `float32x2` scene XY. Change its contents at fixed capacity to replay a path. |
| `stationCount` | Optional live uint32 count clamped to station capacity. Omit it for a full view. |
| `stationStatus` | Optional producer scalar views. Supply any of `overflow`, `candidateOverflow`, and `complete` independently. Nonzero overflow or zero completeness contributes to profile candidate loss. |
| `surface` | Compile-time `'first-surface'` (default), `'expected'` or `'median'`. |
| `splatDepth` | Compile-time `'ray-maximum'` (default) or `'center'`. |
| `parameters` | Packed `[minimumAlpha, minimumOpacity, firstSurfaceOpacity]` from `getGPUSplatElevationProfileParameterValues`. Takes precedence over literals. |
| `minimumAlpha`, `minimumOpacity`, `firstSurfaceOpacity` | Unit-interval thresholds with defaults `1 / 255`, `1 / 255`, `0.5`. Literal values initialize a settings view. Use `parameters` for live changes. |
| `gridBounds` | Optional packed `[west, north, east, south]` from `getGPUSplatElevationProfileGridBounds(grid)`. Preserves the authored half-open extent for float32 stations. Far edges use the exact binary values of the supplied origin and cell size before directed float32 rounding. Upload it alongside camera parameters when the grid moves. |
| `maximumTileSplats` | Compile-time number of listed splats inspected per queried tile. Defaults to 4096. |
| `spatialContext` | Optional local Cartesian declaration with a native planar metric. |
| `output`, `id` | Caller-owned views in separate buffers and an optional graph node ID prefix. |

| Output | Meaning |
| --- | --- |
| `elevations` | Packed scene elevation, zero for any nonzero station code. |
| `opacity` | Packed final ray opacity. A truncated tile returns its available prefix opacity. |
| `dispersion` | Packed weighted standard deviation in scene units, zero for any nonzero station code. |
| `rowStatus` | Packed uint32 codes. 0 valid, 1 no usable surface, 2 outside the frame, 3 nonfinite station, 4 the tile walk would have continued beyond its cap, 5 inactive suffix, 6 unrepresentable ray correction or statistic. An incompatible orthographic camera upload yields code 2 for live finite stations. |
| `status.validCount` | One uint32 row with the number of code-0 stations. |
| `status.candidateOverflow` | One uint32 row. One on frame loss, any over-cap frame tile or station-side loss. |
| `status.stationOverflow` | Optional uint32 row isolating loss from the station producer or a live count above capacity. |

The station cap is 1,048,576. Frame bounds are 4,194,304 scene rows, 8192 pixels per axis, 64
pixels per tile edge and 65,536 listed rows per station walk. GPU arithmetic is float32. Keep the
scene close to its origin. Scene rows masked, invalid or culled in the frame make no contribution.

This example adds a profile to a graph containing a frame built with `getSplatNadirCamera` over
the path corridor.

```ts
import {Buffer} from '@luma.gl/core';
import {createTransientView} from '@luma.gl/graph/api';
import {
  GPUSplatElevationProfile,
  getSplatProfileStations
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/api';
import type {Device} from '@luma.gl/core';
import type {GPUSplatFrame, GPUSplatScene} from '@luma-contributors/analysis/splat-analysis';

declare const graph: GPUCommandGraph;
declare let device: Device;
declare const frame: GPUSplatFrame;
declare const scene: GPUSplatScene;

const stations = getSplatProfileStations([1, 1, 4, 1, 4, 5], {spacing: 1});
const stationBuffer = device.createBuffer({
  data: stations.positions,
  usage: Buffer.STORAGE | Buffer.COPY_DST
});
const stationHandle = graph.importBuffer(
  {id: 'station-positions', byteLength: stationBuffer.byteLength, usage: stationBuffer.usage},
  stationBuffer
);
const stationView = graph.createDataView(stationHandle, {
  format: 'float32x2',
  length: stations.distances.length
});
const sampleCount = stationView.length;
const output = {
  elevations: createTransientView(graph, 'profile-elevation', 'float32', sampleCount),
  opacity: createTransientView(graph, 'profile-opacity', 'float32', sampleCount),
  dispersion: createTransientView(graph, 'profile-dispersion', 'float32', sampleCount),
  rowStatus: createTransientView(graph, 'profile-station-status', 'uint32', sampleCount),
  status: {
    validCount: createTransientView(graph, 'profile-count', 'uint32', 1),
    candidateOverflow: createTransientView(graph, 'profile-overflow', 'uint32', 1)
  }
};
graph.add(new GPUSplatElevationProfile({frame: frame.port, scene, stations: stationView, output}));
```

Join each code-0 result with the host helper's distance at the same row. Slope between two valid
stations with distinct distances is the elevation difference divided by the distance difference.
When a DSM already exists, `GPURasterProfile` samples its band with the raster interpolation and
no-data policy and can publish cumulative gains and losses. To reuse its geometric stations in the
original scene frame, bind the same `samplePositions` as `stations`, pass the raster producer’s
`output.status.count` as `stationCount` and pass its `output.status` as `stationStatus`. Replay
can shrink the prefix without changing the graph. The inactive suffix is zero-filled with code 5
and the shorter run rewrites both loss flags. `GPUSplatToDSM` produces the raster input for that
workflow and for terrain contributors that consume a grid.

At a nadir pixel centre, `GPUSplatToDSM` uses the same default ray-maximum samples. To align with
`GPUSplatDepth` and `GPUSplatDepthVariance`, select the same `splatDepth` and the same opacity and
tile-walk settings, and use camera z. The image-depth products default to centre samples. Compare
profile dispersion with raster standard deviation, or square it for variance in squared scene
length units. Different station positions sample different rays.

{/* parameters: GPUSplatElevationProfile generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatElevationProfile` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatElevationProfile`.

- Packer: `getGPUSplatElevationProfileParameterValues(settings?, id?)`, writes `GPU_SPLAT_ELEVATION_PROFILE_PARAMETER_LENGTH` (3) `float32` values.
  - `id` (`unknown`)

Parameter-buffer settings packed by `getGPUSplatElevationProfileParameterValues`:

| Field | Type | Description |
|---|---|---|
| `minimumAlpha` (optional) | `number` | Smallest contributing alpha in [0, 1]. Defaults to 1 / 255. |
| `minimumOpacity` (optional) | `number` | Smallest final opacity in [0, 1] required for a surface. Defaults to 1 / 255. |
| `firstSurfaceOpacity` (optional) | `number` | First-surface accumulated opacity threshold in [0, 1]. Defaults to 0.5. |

{/* /parameters */}

### `GPUSplatChangeDetection`

Which pixels changed between two captures of the same place, and by how much? Supply elevation
from a shared nadir grid or depth from a shared camera. All views are packed and row-major, with a
common width and height. Surface values use the same local Cartesian length unit.

The difference is `after - before`. The level of detection is `max(minimumLevelOfDetection,
confidenceMultiplier × sqrt(beforeVariance + afterVariance + registrationError²))`. Positive
elevation change is gain. Positive depth change means the surface moved farther from the camera.
The z score is `difference × confidenceMultiplier / levelOfDetection`, clamped to ±1,000,000. At
zero detection level, equal surfaces have zero significance and any nonzero difference reaches the
signed clamp.

| Prop | Meaning |
| --- | --- |
| `id?` | Compile-time graph identifier. |
| `width`, `height` | Compile-time pixel dimensions. |
| `surfaceKind` | Compile-time `'elevation'` or `'depth'`. Only elevation supports volume outputs. |
| `before`, `after` | Compile-time port maps and per-frame contents. Supply `surface` (float32) and `validity` (uint32, nonzero is present), or `depthRaster` for a typed Depth product. Raw depth requires `depthKind: 'z'`, `cameraKind` and `splatDepth`. Range is rejected. Optional inputs are a raw `variance` in squared surface units or a variance-bearing `varianceRaster`, plus `opacity` and `colors`. With an elevation surface and a typed `varianceRaster`, give the DSM's `splatDepth` explicitly. Pass auxiliary masks as `varianceValidity`, `opacityValidity` and `colorValidity`. Pass producer evidence as `surfaceStatus`, `varianceStatus`, `opacityStatus` and `colorStatus` or the single-source shorthand `status`. A typed raster supplies its own validity and status. Typed depth status must include `candidateOverflow` and `precisionCullCount`. |
| `parameters` | A packed five-word float32 view. `getGPUSplatChangeDetectionParameterValues` packs per-frame `confidenceMultiplier` (1.96), `registrationError` (standard deviation in scene units, default 0), `minimumLevelOfDetection` (0), `colorChangeThreshold` (0.05), and `cellArea` (0, squared scene units). |
| `output` | Caller-owned views. Keep optional output presence fixed and use distinct backing buffers for writable views. |

| Output | Meaning |
| --- | --- |
| `difference`, `levelOfDetection`, `significance` | Float32 rasters. If both surfaces are usable and a supplied variance is masked, the difference remains available and the level and significance are zero. Other unavailable results are zero. |
| `changeClass` | Uint32 class. 0 = within the detection level, 1 = above it, 2 = below its negative, 3 = appeared, 4 = disappeared, 5 = no data or invalid. The `GPU_SPLAT_CHANGE_CLASS_*` constants name these codes. |
| `validity` | Uint32 raster with 1 for comparable pixels (classes 0–2), 0 elsewhere. |
| `colorDifference?` | Float32 Euclidean distance in stored RGB channels, independent of alpha when using straight RGB. Zero when either surface or color sample is unavailable. Saturates to the largest finite float32. |
| `colorChanged?` | Uint32 raster with value 1 when class 0 exceeds the color threshold, 0 elsewhere. Both color outputs require RGBA from both epochs. |
| `status.changedCount`, `gainCount`, `lossCount` | One-row uint32 totals for classes 1–4, class 1, and class 2 respectively. |
| `status.nonfinitePixelCount` | One-row uint32 total of class-5 pixels with a nonfinite raster value in an unmasked epoch. |
| `status.candidateOverflow?` | One-row uint32 flag required when any epoch, band or typed descriptor supplies `candidateOverflow`, `overflow`, `precisionCullCount` or `complete`. It is 1 for any nonzero overflow or precision count or any supplied `complete` other than 1. |
| `status.gainVolume?`, `lossVolume?` | One-row float32 elevation volumes, summed over classes 1 and 2 respectively. Loss is negative. Zero cell area writes zero volume. Out-of-range volume yields signed infinity. |

Each axis accepts 1–8192 pixels. The total cannot exceed 4,194,304 pixels and each binding must
fit the device. Volume sums quantize the float32 cell products to deterministic signed 96-bit
fixed point, with error at most half a quantization unit per term before float32 output rounding.
Each sign uses its own unit, `2^(E + 1 + h - 95)`, where `E` is the largest finite term exponent
floored at −126 and `h` is the pixel-count bit length.

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSplatChangeDetection,
  GPU_SPLAT_CHANGE_DETECTION_PARAMETER_LENGTH,
  getGPUSplatChangeDetectionParameterValues
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/api';

type Props = Extract<
  import('@luma-contributors/analysis/splat-analysis').GPUSplatChangeDetectionProps,
  {surfaceKind: 'elevation'}
>;
type Output = import('@luma-contributors/analysis/splat-analysis').GPUSplatChangeDetectionProps['output'];
declare const graph: GPUCommandGraph;
declare const before: Props['before'];
declare const after: Props['after'];
declare const output: Output;

// graph and the packed before, after and output views are caller-owned.
const parameters = new GPUParameterBuffer(graph.device, {
  id: 'survey-change-settings',
  format: 'float32',
  length: GPU_SPLAT_CHANGE_DETECTION_PARAMETER_LENGTH,
  values: getGPUSplatChangeDetectionParameterValues({
    registrationError: 0.08,
    minimumLevelOfDetection: 0.1,
    cellArea: 4
  })
});
graph.add(new GPUSplatChangeDetection({
  width: 64,
  height: 64,
  surfaceKind: 'elevation',
  before,
  after,
  parameters: parameters.importToGraph(graph),
  output
}));
```

For elevation, wire the DSM output as `{surface: dsmOutput.elevations, validity:
dsmOutput.validity, surfaceStatus: dsmOutput.status, splatDepth: 'ray-maximum', varianceRaster:
dispersion.port}`. Create `dispersion` with `GPUSplatDepthVariance`, `splatDepth: 'ray-maximum'`,
and the same nadir frame, scene, and alpha and walk settings as the default DSM. For an explicit
centre DSM, use centre-z variance. The nadir conversion `topElevation - z` preserves variance.
Centre sampling can overstate or understate ray-maximum dispersion because the peak shifts depend
on each Gaussian's tilt and offset from the ray. For example, centre depths of 3.4 m and 4.6 m
can both peak at 4 m along a vertical ray when the cross-covariance shifts them inward by 0.6 m.
Match Profile's sampling mode when comparing its spread to either product. Request a variance
output so `dispersion.port` carries the required variance view. Change Detection rejects a
descriptor with `variance: null` and an explicit `varianceRaster: undefined`. Omit
`varianceRaster` entirely when using raw variance views or when supplying no variance band.
When passing DSM status, `validCount` is a supported diagnostic tally. A missing variance
sample can leave a measured difference available while withholding its statistical comparison.

For camera-z depth, pass `{depthRaster: depth.port.firstSurface, varianceRaster: dispersion.port}`
when both were requested and have matching sampling and projection. Select the same named
depth product in both epochs. The `firstSurface` port member carries the `'first-surface'`
statistic. Change Detection rejects two typed depth descriptors with different `statistic`
values. Use the same camera geometry within and across epochs and the same walk settings for
surface and dispersion.
A nonpositive perspective z is absent. Signed orthographic z is permitted. With raw bands, the
caller also supplies matching units and sampling.

Supply Orthomosaic's straight RGBA, validity and status as `colors`, `colorValidity` and
`colorStatus`. Supply Coverage's opacity, validity and status as `opacity`, `opacityValidity` and
`opacityStatus`. A missing RGB or opacity sample leaves appearance, disappearance and surface
significance independent of that mask. A masked variance sample with two usable surfaces yields
class 5 with validity zero and preserves the measured difference. Inspect
`output.status.candidateOverflow` with the results. `validity` marks comparable cells, including
class 0 below or at the detection level. For significant numeric changes, mask `difference` with
`changeClass` equal to class 1 (gain) or class 2 (loss). For uniform-area elevation totals use
`output.status.gainVolume` and `output.status.lossVolume`.

```ts
import {
  GPU_SPLAT_CHANGE_CLASS_GAIN,
  GPU_SPLAT_CHANGE_CLASS_LOSS
} from '@luma-contributors/analysis/splat-analysis';

// Apply this predicate to each changeClass value when consuming difference.
function isSignificantSplatChange(changeClass: number): boolean {
  return changeClass === GPU_SPLAT_CHANGE_CLASS_GAIN || changeClass === GPU_SPLAT_CHANGE_CLASS_LOSS;
}
```

{/* parameters: GPUSplatChangeDetection generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatChangeDetection` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatChangeDetection`.

- Packer: `getGPUSplatChangeDetectionParameterValues(settings?)`, writes `GPU_SPLAT_CHANGE_DETECTION_PARAMETER_LENGTH` (5) `float32` values.

Parameter-buffer settings packed by `getGPUSplatChangeDetectionParameterValues`:

| Field | Type | Description |
|---|---|---|
| `confidenceMultiplier` (optional) | `number` | Positive confidence multiplier, default 1.96. |
| `registrationError` (optional) | `number` | Nonnegative standard deviation of residual registration error in scene units, default 0. |
| `minimumLevelOfDetection` (optional) | `number` | Nonnegative minimum level of detection in scene units, default 0. |
| `colorChangeThreshold` (optional) | `number` | Nonnegative RGB distance threshold for colorChanged, default 0.05. |
| `cellArea` (optional) | `number` | Nonnegative uniform area in squared scene units. Zero, the default, disables volume. |

{/* /parameters */}

## Scene preparation

### `GPUSplatTransform`

Use this contributor to align a decoded Gaussian scene or move its origin before projecting,
comparing or exporting splats. It applies `p′ = s R p + t`, multiplies each axis length by
`s`, and writes the normalized Hamilton product `q_R q` with a canonical sign. A general affine
transformation is outside the API because a sheared Gaussian needs an eigendecomposition to
recover its axes. The result uses float32. At 1e6 units the spacing is 0.0625 units. Use local
coordinates for fine detail.

| Prop | Shape and meaning | Timing |
| --- | --- | --- |
| `scene` | Single packed scene with positions, scales, rotations and opacity. Optional mask uses nonzero to keep a row. | View identities compile-time, contents per-frame |
| `parameters` | Eight float32 words packed from `rotation` in `[w, x, y, z]` order, positive `scale`, and `translation`. The packer writes unit quaternion words, using binary scaling near a cancelling matrix diagonal to preserve component ratios. | View identity compile-time, values per-frame |
| `spatialContext` | Optional native planar context in a linear scene unit. | Compile-time |
| `output` | Caller-owned views on separate buffers, disjoint from every input. | Compile-time |
| `id` | Optional graph node and scratch prefix. Defaults to `gpu-splat-transform`. | Compile-time |

| Output | Meaning |
| --- | --- |
| `positions` | `float32x3`, transformed centre per input row. |
| `scales` | `float32x3`, transformed one-sigma lengths. |
| `rotations` | `float32x4`, unit quaternion with nonnegative w, except pass-through rows. |
| `status.invalidCount` | One uint32 word counting unmasked rows that fail scene validity. |

Masked and invalid rows are copied through unchanged. The portable limit is 8,388,608 rows.
Aligned bindings must also fit the device. Empty scenes write an invalid count of zero.

To georeference a capture, express the calibrated capture-to-survey similarity relative to
a local survey origin. Keep that origin in the host metadata and use the same local frame
for camera poses, grids and query positions.

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSplatTransform,
  GPU_SPLAT_TRANSFORM_PARAMETER_LENGTH,
  getGPUSplatTransformParameterValues,
  getSplatSimilarityFromMatrix,
  type GPUSplatScene
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';

declare const graph: GPUCommandGraph;
declare const scene: GPUSplatScene;
declare const captureToLocalSurvey: Float64Array; // Column-major positive uniform similarity.
declare const positions: GraphDataView<'float32x3'>;
declare const scales: GraphDataView<'float32x3'>;
declare const rotations: GraphDataView<'float32x4'>;
declare const invalidCount: GraphDataView<'uint32'>;

const similarity = getSplatSimilarityFromMatrix(captureToLocalSurvey);
const parameterBuffer = new GPUParameterBuffer(graph.device, {
  id: 'local-similarity',
  format: 'float32',
  length: GPU_SPLAT_TRANSFORM_PARAMETER_LENGTH,
  values: getGPUSplatTransformParameterValues(similarity)
});
graph.add(new GPUSplatTransform({
  scene,
  parameters: parameterBuffer.importToGraph(graph),
  output: {positions, scales, rotations, status: {invalidCount}}
}));
const localScene = {...scene, positions, scales, rotations};
```

Pass `localScene` to `GPUSplatSelection`, `GPUSplatFrame` or other scene consumers. Its frame
can feed `GPUSplatToDSM` for terrain analysis. Reuse the source opacity, colors, semantic IDs and
mask with the transformed geometry.

{/* parameters: GPUSplatTransform generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatTransform` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatTransform`.

- Packer: `getGPUSplatTransformParameterValues(settings)`, writes `GPU_SPLAT_TRANSFORM_PARAMETER_LENGTH` (8) `float32` values.

Parameter-buffer settings packed by `getGPUSplatTransformParameterValues`:

| Field | Type | Description |
|---|---|---|
| `rotation` | `readonly [number, number, number, number]` | Rotation quaternion in [w, x, y, z] order. |
| `scale` | `number` | Uniform positive multiplier for positions and Gaussian axes. |
| `translation` | `readonly [number, number, number]` | Translation applied after rotation and scale. |

{/* /parameters */}

### Gaussian triplet conversion

Encode each flat Gaussian as three points, deform those points in a caller stage, then
reconstruct its centre and in-plane covariance. Both operators accept local Cartesian data
with the same linear unit on all axes. Each writable destination uses a separate buffer on
the same command graph, disjoint from the input buffers. View identities, lengths,
`spatialContext` and mask presence are fixed at construction. Buffer contents may change
between submissions. Each status destination has one packed `uint32` row, written on every
submission.

Both operators accept up to `GPU_SPLAT_TRIPLET_MAXIMUM_ROWS` (3,728,270) Gaussian rows. Three
`float32x3` positions per Gaussian fit in one default 128 MiB binding at that cap. Actual
aligned binding ranges must fit the device. Keep the local origin close enough that float32
coordinate spacing is much smaller than the retained scales.

The two nonzero edges use float32 differences of the stored points. The largest absolute
component of each edge must be in [2⁻⁶³, 2⁶³], inclusive. A usable triangle has an angle sine
greater than 2⁻¹². An exact difference of 2⁶³ + 2³⁰ between packed coordinates rounds to 2⁶³
and passes the upper bound. [GASP, section 3](https://arxiv.org/html/2409.05819v3#S3)

### `GPUSplatToTriplet`

The encoder uses the same linear one-sigma convention as
[`GPUSplatTransform`](#gpusplattransform). All three input scales must be finite and
nonnegative. The shortest scale may be zero and is omitted. The first axis in X/Y/Z order
wins a tie. The two retained axes follow cyclic order, so a usable undeformed triplet winds
toward the omitted local rotation column. Only the two in-plane variances are represented.

#### `GPUSplatToTriplet` parameters

Import `GPUSplatToTriplet` from `@luma-contributors/analysis/splat-analysis`.

| Port | Format and layout |
| --- | --- |
| `scene.positions`, `scene.scales` | `float32x3`, N Gaussian centres and linear scales. |
| `scene.rotations` | `float32x4`, N normalized-on-use local-to-scene quaternions in `[w, x, y, z]` order. |
| `scene.materialIds`, `scene.sourceIds` | `uint32`, N caller-defined IDs each. |
| `scene.mask` | Optional `uint32`, N rows. A nonzero word includes the row. |
| `output.positions` | `float32x3`, 3N rows. Gaussian i owns centre row 3i and endpoint rows 3i + 1 and 3i + 2. |
| `output.validity` | `uint32`, N rows. One for a usable triangle at stored precision. |
| `output.materialIds`, `output.sourceIds` | `uint32`, N rows each. Every ID word is copied verbatim, including masked or rejected rows. |
| `output.status.invalidCount` | Counts unmasked rows with unusable source geometry or unusable stored triplets. |

The encoder zeros geometry for masked and rejected rows. At centre `(8192, 8192, 0)`,
requested XY scales of `3/2048` round to accepted edges of length `1/512`. An undeformed
round trip then gives `16/9` of each original in-plane variance. Inspect the encoder
`invalidCount` even when its validity mask is passed downstream.

{/* lens:GPUSplatToTriplet */}

### `GPUSplatFromTriplet`

Supply the deformed points in their original order. Reuse the encoded IDs and validity mask.
Maintain the referenced material data in the caller's material table.

The first point is the centre. With edges `a = p1 − p0` and `b = p2 − p0`, the decoder projects
`b` perpendicular to `a` to get `b⊥`. The covariance is `a aᵀ + b⊥ b⊥ᵀ`, with zero
mathematical variance along the oriented normal. The unit normal follows `a × b`.
With well-resolved endpoints, a rigid motion with linear part R produces `R Σ Rᵀ` for the
flat covariance. Reflection transforms the covariance and flips the winding relative to a
reflected normal. Shear parallel to the first edge is dropped from the second edge. For
edges `(1, 0, 0)` and `(1, 1, 0)`, the packed covariance is `[1, 0, 0, 1, 0, 0]`.

#### `GPUSplatFromTriplet` parameters

Import `GPUSplatFromTriplet` from `@luma-contributors/analysis/splat-analysis`.

| Port | Format and layout |
| --- | --- |
| `triplets.positions` | `float32x3`, 3N rows in centre, first endpoint, second endpoint order. |
| `triplets.materialIds`, `triplets.sourceIds` | `uint32`, N rows each. |
| `triplets.mask` | Optional `uint32`, N rows. A nonzero word includes the row. |
| `output.positions`, `output.normals` | `float32x3`, N centres and N oriented unit normals. |
| `output.covariance` | `float32x3`, 2N rows. Row 2i is `[xx, xy, xz]` and row 2i + 1 is `[yy, yz, zz]`. |
| `output.validity`, `output.degenerate` | `uint32`, N rows each. One marks usable moments or degenerate geometry, respectively. |
| `output.materialIds`, `output.sourceIds` | `uint32`, N rows each. Every ID word is copied verbatim. |
| `output.status.invalidCount` | Counts unmasked nonfinite rows, unsupported edge ranges and rejected packed covariances. |
| `output.status.unresolvedCount` | Counts unmasked degenerate triplets. |

A zero edge or an angle sine at most 2⁻¹² marks degeneracy for supported finite input. A finite
zero edge takes precedence over the other edge's magnitude check. Degenerate rows preserve the
centre and zero the normal and covariance. The packed covariance must have nonnegative
principal minors and at least one positive 2×2 minor. Rounding can make a usable tilted
triangle's covariance indefinite, erase its second variance or prevent certification of the
determinant sign. All three are invalid. Invalid and masked rows have zero geometry. Physics
simulation and material evaluation remain caller stages.

#### Measure displacement between corresponding triplets

Supply `referenceTriplets` together with `output.motion`. Put each reference triplet at the
row of its deformed counterpart and use the same local Cartesian frame and endpoint order
for both. The GPU compares the two `uint32` source IDs at that row. When reusing points from
`GPUSplatToTriplet`, use its `output.validity` as the reference mask.

| Port | Format and layout |
| --- | --- |
| `referenceTriplets.positions` | `float32x3`, 3N rows in centre, first endpoint, second endpoint order. |
| `referenceTriplets.sourceIds` | `uint32`, N rows in the same source order as `triplets.sourceIds`. |
| `referenceTriplets.mask` | Optional `uint32`, N rows. A nonzero word includes the row. A supplied mask on either input can exclude the pair. |
| `output.motion.vectors` | `float32x3`, 3N rows. Rows 3i, 3i + 1 and 3i + 2 contain centre displacement and the first and second axis changes for source row i. |
| `output.motion.rowStatus` | `uint32`, N rows. Bit 0 certifies centre displacement, bit 1 certifies both axis changes, bit 2 marks a degenerate pair and bit 3 marks an invalid pair. Higher bits are zero. |

Each vector is the deformed value minus the reference value, in the units of the input frame.
The first axis is the first edge `a = p1 − p0`. The second axis is the perpendicular component
`b⊥ = b − a(a · b)/(a · a)`, where `b = p2 − p0`. Pure translation gives zero axis changes.
A positive quarter turn about Z from axes `(2, 0, 0)` and `(0, 3, 0)` gives axis changes
`(-2, 2, 0)` and `(-3, -3, 0)`.

| Status | Meaning |
| --- | --- |
| 0 | At least one input masked the pair. |
| 3 | All three vectors are available. |
| 5 | At least one triplet is degenerate and centre displacement is available. |
| 8 | The unmasked pair has mismatched source IDs, invalid geometry on either input or an out-of-range centre difference. This status takes precedence over degeneracy. |

Unavailable vectors are zero. Motion uses the decoder's published validity and degeneracy for
the deformed row. The reference uses the edge-component, angle and packed covariance checks
described above, with an additional finite float32 range check on exact reference edge
differences. Each exact centre-difference component of the packed coordinates must also fit
the finite float32 range, even when an out-of-range difference could round to a finite value.

The `GPU_SPLAT_TRIPLET_MAXIMUM_ROWS` limit of 3,728,270 rows and device binding limits apply.
Give each writable destination its own buffer on the same graph, separate from the inputs.
For a nonempty batch, motion adds one dispatch with at most eight storage bindings. The scalar
status counters still describe the deformed rows. Reference data affects only `output.motion`.

{/* lens:GPUSplatFromTriplet */}

### `GPUSplatSelection`

Use this contributor to isolate regions or classes or remove splats outside opacity and size
ranges. All enabled tests must pass. A box checks its centre-relative coordinates after rotating
into the box axes. A sphere checks centre distance. Extent mode tests a circumscribing sphere of
radius `supportSigma × max(scale)` against each enabled region and may keep splats whose
ellipsoids miss that region. All tests use float32 coordinates in the local scene frame.

With `regionMode: 'centers'`, a sphere whose radius packs to float32 zero keeps a valid,
unmasked row only if all three packed centre coordinates match and all other enabled criteria
pass. Both signs of zero compare equal. Distinct subnormal coordinates remain distinct, even
one float32 step apart. The same rule applies when a positive input radius rounds to zero.

Positive packed radii use an inclusive centre-distance test. Rounding can keep a centre just
outside the boundary. For radius 5 at the origin, `(3, 4, 2^-26)` has exact squared distance
`25 + 2^-52`. The smallest squared term can round away in the sum of the minor-axis squares,
so the point can compare as a boundary contact. In extent mode the distance test uses the query
radius plus the splat's circumscribing support radius, including when the query radius is zero.

| Prop | Shape and meaning | Timing |
| --- | --- | --- |
| `scene` | Single packed scene. Optional input mask uses nonzero to keep a row. The class criterion requires `semanticIds`. | View identities compile-time, contents per-frame |
| `criteria` | Optional boolean flags `box`, `sphere`, `opacityRange`, `largestScaleRange`, and optional `classes: {mode, capacity}`. | Compile-time |
| `regionMode` | `'centers'` by default or conservative `'extent'`. | Compile-time |
| `parameters` | 52 uint32 words. Pack against the same criteria with `getGPUSplatSelectionParameterValues`. Enabled box uses centre, half sizes and a binary-scaled quaternion. Enabled sphere uses centre and radius. Ranges are closed. `supportSigma` defaults to 3. Missing `classIds` is an empty list. | View identity compile-time, values per-frame |
| `spatialContext` | Optional native planar context in a linear scene unit. | Compile-time |
| `output` | Caller-owned views on separate buffers, disjoint from every input. | Compile-time |
| `id` | Optional graph node and scratch prefix. Defaults to `gpu-splat-selection`. | Compile-time |

| Output | Meaning |
| --- | --- |
| `mask` | One uint32 per row. 1 keeps the row and 0 rejects it. Invalid and masked rows write 0. |
| `status.keptCount` | One uint32 word counting the ones in the full-length mask. Read the mask to identify the kept rows. |
| `status.invalidCount` | One uint32 word counting unmasked rows that fail scene validity. |

The portable limit is 8,388,608 rows. Aligned bindings must also fit the device. Class capacity
is at most 32. An empty exclude list excludes no classes. An empty include list keeps no
classes. Empty scenes clear both counts. Footprint polygon selection is outside the API.

```ts
import {GPUSplatSelection, GPU_SPLAT_SELECTION_PARAMETER_LENGTH, getGPUSplatSelectionParameterValues} from '@luma-contributors/analysis/splat-analysis';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {Device} from '@luma.gl/core';
import type {GPUSplatScene} from '@luma-contributors/analysis/splat-analysis';

declare const graph: GPUCommandGraph;
declare let device: Device;
declare const scene: GPUSplatScene;
declare const mask: GraphDataView<'uint32'>;
declare const keptCount: GraphDataView<'uint32'>;
declare const invalidCount: GraphDataView<'uint32'>;

const criteria = {box: true};
const values = getGPUSplatSelectionParameterValues(criteria, {
  box: {center: [0, 0, 0], halfSizes: [10, 10, 2], rotation: [1, 0, 0, 0]}
});
const parameterBuffer = new GPUParameterBuffer(device, {
  id: 'selection-box',
  format: 'uint32',
  length: GPU_SPLAT_SELECTION_PARAMETER_LENGTH,
  values
});
graph.add(new GPUSplatSelection({
  scene,
  criteria,
  parameters: parameterBuffer.importToGraph(graph),
  output: {mask, status: {keptCount, invalidCount}}
}));
const selectedScene = {...scene, mask};
```

Pass `selectedScene` to `GPUSplatFrame`, `GPUSplatToPointCloud` or other mask-aware scene
consumers. For a filtered terrain raster, pass the resulting nadir frame to `GPUSplatToDSM`.

{/* parameters: GPUSplatSelection generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatSelection` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatSelection`.

- Packer: `getGPUSplatSelectionParameterValues(criteria, settings)`, writes `GPU_SPLAT_SELECTION_PARAMETER_LENGTH` `uint32` values.
  - `criteria` (`GPUSplatSelectionCriteria`)

Parameter-buffer settings packed by `getGPUSplatSelectionParameterValues`:

| Field | Type | Description |
|---|---|---|
| `box` (optional) | `{ center: readonly [number, number, number]; halfSizes: readonly [number, number, number]; rotation: readonly [number, number, number, number]; }` | Oriented box in scene units, with a local-to-scene rotation in [w, x, y, z] order. |
| `sphere` (optional) | `{ center: readonly [number, number, number]; radius: number; }` | Sphere in scene units. |
| `opacityRange` (optional) | `readonly [number, number]` | Inclusive minimum and maximum opacity in [0, 1]. |
| `largestScaleRange` (optional) | `readonly [number, number]` | Inclusive minimum and maximum largest one-sigma axis, in scene units. |
| `classIds` (optional) | `readonly number[]` | Exact uint32 IDs, including 0xffffffff when the unclassified category should match. |
| `supportSigma` (optional) | `number` | Multiplier for the bounding sphere in extent mode. Defaults to 3. |

{/* /parameters */}

### `GPUSplatVoxelMerge`

Create a coarser local Cartesian Gaussian scene by grouping splat centres into regular cubic
voxels. Each voxel's output matches the weighted mean and covariance of the retained rows using `w
= opacity × sx × sy × sz`. The covariance includes the covariance of each source and the spread of
its centre from the merged mean. The fitted opacity is `min(1, sum(w) / outputVolume)` after
applying the scale floor.

| Prop | Meaning |
| --- | --- |
| `scene` | One packed splat scene. The optional mask keeps nonzero rows. Optional RGBA is `float32x4` or `unorm8x4`. |
| `grid` | Fixed `dimensions` and initial `origin` and positive normal float32 `cellSize` in scene units. The lower grid boundary is inclusive and the upper boundary is exclusive. |
| `parameters?` | Five float32 words from `getGPUSplatVoxelMergeParameterValues`. Rewrite the view to update origin, cell size and scale floor before submitting the existing graph. |
| `minimumScale?` | Initial output scale floor, default `1e-6` scene units. The cell size and floor must be positive normal float32 values. |
| `outputCapacity` | Allocated length of each compact output column. Zero requests counts only. |
| `maximumRowsPerVoxel?` | Retain this many eligible rows per voxel in input order. Defaults to 1024. |
| `spatialContext?` | Local planar native context. Omission uses the default native planar context. |
| `output` | Caller-owned packed views listed below. |
| `id?` | Optional graph node prefix. |

| Output | Meaning |
| --- | --- |
| `positions`, `scales`, `rotations`, `opacities` | Compact `float32x3`, `float32x3`, `float32x4` and `float32` columns in ascending voxel-key order. Rotations are normalized `[w, x, y, z]` with nonnegative `w`. Inactive positions are overwritten with NaN xyz on every submission. |
| `colors`, `semanticIds` | Present exactly when the matching input column is present. Weighted RGBA in the scene's input format and the `uint32` class of the heaviest retained row. Ties use the lowest source row. |
| `sourceCounts` | `uint32` count of retained source rows per emitted voxel. |
| `mask` | Full-capacity `uint32` scene mask, with one on the live prefix and zero in the tail on every submission. |
| `rowStatus` | `uint32` bit field. Opacity saturation 1, scale floor 2, all-zero-mass fallback 4, numerical approximation 8 (including a positive-mass fit whose opacity rounds to zero), colour approximation 16. |
| `outputRows?` | A `uint32` per input row, holding its destination or `0xffffffff` for excluded and dropped rows. |
| `status.maskedCount?` | One `uint32` count of masked rows, before invalidity checks. |
| `status.count`, `status.requiredCount`, `status.overflow` | Number written, number of occupied accepted voxels, and whether the final capacity dropped any voxel. |
| `status.candidateOverflow`, `status.invalidCount` | Whether a voxel exceeded the source cap, and how many unmasked rows failed scene validity. |
| `status.approximation`, `status.complete?` | Approximation reports a candidate, localization, parameter or emitted-row approximation. The optional certificate is 1 when there was no approximation or output truncation. |

The limits are 8192 cells per axis, 33,554,432 total grid cells, 1,048,576 source or output rows
and 4096 retained rows per voxel. The device's storage-binding limits also apply. The output scene
uses float32 and the live prefix ends at `status.count`.

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSplatVoxelMerge,
  GPU_SPLAT_VOXEL_MERGE_PARAMETER_LENGTH,
  getGPUSplatVoxelMergeParameterValues
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/api';
import type {Device} from '@luma.gl/core';
import type {GPUSplatScene} from '@luma-contributors/analysis/splat-analysis';

type Output = import('@luma-contributors/analysis/splat-analysis').GPUSplatVoxelMergeProps['output'];
declare const graph: GPUCommandGraph;
declare let device: Device;
declare const scene: GPUSplatScene;
declare const output: Output;

const grid = {origin: [0, 0, 0], cellSize: 2, dimensions: [16, 16, 8]} as const;
const frameParameters = new GPUParameterBuffer(device, {
  id: 'merge-parameters',
  format: 'float32',
  length: GPU_SPLAT_VOXEL_MERGE_PARAMETER_LENGTH,
  values: getGPUSplatVoxelMergeParameterValues({minimumScale: 0.01}, grid)
});

graph.add(new GPUSplatVoxelMerge({
  scene,
  grid,
  parameters: frameParameters.importToGraph(graph),
  outputCapacity: output.positions.length,
  output
}));
```

Pass `scene: output` directly to `GPUSplatFrame`, `GPUSplatToVoxelGrid` or `GPUSplatToPointCloud`.
The mask filters unused capacity on each submission. Check the merge status separately for
truncation and fit diagnostics. A frame can feed `GPUSplatToDSM` or `GPUSplatOrthomosaic`. The DSM
then supports existing raster and terrain contributors.

{/* parameters: GPUSplatVoxelMerge generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatVoxelMerge` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatVoxelMerge`.

- Packer: `getGPUSplatVoxelMergeParameterValues(settings, grid)`, writes `GPU_SPLAT_VOXEL_MERGE_PARAMETER_LENGTH` (5) `float32` values.
  - `grid` (`GPUSplatVoxelGrid`)

Parameter-buffer settings packed by `getGPUSplatVoxelMergeParameterValues`:

| Field | Type | Description |
|---|---|---|
| `minimumScale` (optional) | `number` | Positive normal float32 lower bound for each output scale, default 1e-6 scene units. |

{/* /parameters */}

### `GPUSplatSimplify`

Simplify a local Cartesian scene while keeping material and surface boundaries represented in the
grouping key. A fitted group uses weights `w = opacity × sx × sy × sz`. The weighted mean and
covariance include both each source Gaussian's shape and the spread of its centre. The fitted
opacity is `min(1, sum(w) / fittedVolume)`. Geometry is fitted in float32.

| Prop | Meaning |
| --- | --- |
| `scene` | One packed `GPUSplatScene`. The optional mask keeps nonzero rows. Unmasked invalid Gaussians are counted and excluded. |
| `groupIds?` | Packed uint32 labels, one per input row. Equal labels share a group, and `0xffffffff` copies each row individually. Supply this or `key`. |
| `groupStatus?` | With `groupIds`, optionally pass a status map with `candidateOverflow`, `converged`, and `iterationLimitReached`, plus optional `complete`. Nonzero loss or iteration-limit flags, convergence other than one, or zero completeness set simplify's `candidateOverflow` and `approximation`. The fit still uses the supplied labels. |
| `key?` | Select any of `voxel`, `colorLevels`, `normalLevels` or `semanticClass`. Every selected part must agree. The voxel grid uses a positive normal float32 cell size, a half-open extent and x-fastest keys. Colour bins use RGBA. Normal bins use a sign-insensitive cube projection of the shortest axis. Both level counts range from 1 to 256. |
| `parameters?` | Six float32 words packed by `getGPUSplatSimplifyParameterValues(settings, voxel?)`. Rewrite this view to update voxel origin, cell size and the two scale bounds without rebuilding. When omitted, the literal settings initialize a graph-owned parameter view. Grid dimensions and bin counts stay fixed. |
| `maximumMergedScale?` | Largest permitted one-sigma scale of a fitted Gaussian. Defaults to the largest finite float32. Declined fits copy each source row. |
| `minimumScale?` | Positive scale floor applied to the fit. Defaults to `1e-6` scene units. |
| `maximumRowsPerGroup?` | Largest fitted group, defaults to 1024. Larger groups copy their sources individually and report candidate overflow. |
| `outputCapacity` | Allocated length of each compact column. Zero requests counts only. |
| `spatialContext?` | Local planar coordinates and native units. |
| `output` | Caller-owned packed views listed below. |
| `id?` | Graph node prefix. |

| Output | Meaning |
| --- | --- |
| `positions`, `scales`, `rotations`, `opacities` | Compact Gaussian columns in scene format. Merged scales are ascending and merged quaternions are unit `[w, x, y, z]` with nonnegative `w`. Copied live rows preserve their original bits. Inactive positions are overwritten with NaN xyz on every submission. |
| `colors?`, `semanticIds?` | Present exactly when supplied in the scene. Colour is mass-weighted in the source RGBA format. Class comes from the source with the largest exact mass product, with ties to the lowest input row. |
| `sourceCounts` | Number of source rows represented by each compact row. Use for explicitly source-count-weighted measures of the representatives. |
| `rowStatus` | Opacity saturation 1, scale flooring 2, equal weights for zero mass 4, numerical approximation 8, and colour approximation 16. Copied rows have zero flags. |
| `mask` | Required uint32 scene column of length `outputCapacity`. Every replay writes one inside the live prefix and zero in the tail. |
| `outputRows?` | Full source-to-destination uint32 map with `0xffffffff` for unmapped rows. |
| `status.maskedCount?` | Optional count of masked inputs before validity checks. |
| `status.count`, `status.requiredCount`, `status.overflow` | Rows written, rows needed for the supplied keys before the final capacity clamp, and whether that cap dropped rows. |
| `status.invalidCount`, `status.candidateOverflow` | Unmasked invalid Gaussian count, and whether an oversized group or the supplied label producer reported candidate loss, unfinished convergence, or an incomplete certificate. |
| `status.approximation`, `status.complete?` | Approximation covers candidate loss, malformed parameters, numerical fallback and row flags. The optional certificate is one when the frame had no approximation or output truncation. |

The live prefix ends at `status.count`. Keyed groups appear in ascending key order, with declined
members interleaved in input order. Individually unlabelled or out-of-grid rows follow the keyed
groups. The limits are 1,048,576 input and output rows each, 4096 rows per fitted group, 256 bins
per colour channel or normal coordinate, and 62 combined key bits. The voxel grid accepts up to
8192 cells per axis and 33,554,432 cells total. Device allocation and storage limits apply.

This example uses a scene with `colors` and caller-owned output views.

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSplatSimplify,
  GPU_SPLAT_SIMPLIFY_PARAMETER_LENGTH,
  getGPUSplatSimplifyParameterValues
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/api';
import type {Device} from '@luma.gl/core';
import type {GPUSplatScene} from '@luma-contributors/analysis/splat-analysis';

type Output = import('@luma-contributors/analysis/splat-analysis').GPUSplatSimplifyProps['output'];
declare const graph: GPUCommandGraph;
declare let device: Device;
declare const scene: GPUSplatScene;
declare const outputCapacity: number;
declare const output: Output;

const voxel = {origin: [0, 0, 0], cellSize: 2, dimensions: [16, 16, 8]} as const;
const frameParameters = new GPUParameterBuffer(device, {
  id: 'simplify-settings',
  format: 'float32',
  length: GPU_SPLAT_SIMPLIFY_PARAMETER_LENGTH,
  values: getGPUSplatSimplifyParameterValues({maximumMergedScale: 1}, voxel)
});
graph.add(new GPUSplatSimplify({
  scene,
  key: {voxel, colorLevels: 8, normalLevels: 8},
  outputCapacity,
  parameters: frameParameters.importToGraph(graph),
  output
}));
```

Alternatively pass `groupIds: clusteringOutput.labels` and `groupStatus: clusteringOutput.status`
with the clustered scene. Pass `scene: output` directly to `GPUSplatFrame`,
`GPUSplatToPointCloud`, `GPUSplatVoxelMerge` and other scene consumers. The output mask keeps only
the current live prefix on every replay. `GPUSplatFrame` and `GPUSplatToDSM` can turn the
simplified scene into a terrain analysis input. Each eligible representative counts once in
downstream scene statistics.

{/* parameters: GPUSplatSimplify generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatSimplify` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatSimplify`.

- Packer: `getGPUSplatSimplifyParameterValues(settings?, voxel?)`, writes `GPU_SPLAT_SIMPLIFY_PARAMETER_LENGTH` (6) `float32` values.
  - `voxel` (`GPUSplatVoxelGrid`)

Parameter-buffer settings packed by `getGPUSplatSimplifyParameterValues`:

| Field | Type | Description |
|---|---|---|
| `minimumScale` (optional) | `number` | Positive floor applied to fitted scales. Defaults to 1e-6. |
| `maximumMergedScale` (optional) | `number` | A fit with a largest scale above this limit passes through its source rows. Defaults to float32 max. |

{/* /parameters */}


### `GPUSplatTransportMorph`

This research prototype builds a balanced, entropically regularized transport plan for
two small decoded Gaussian splat scenes. Each eligible row carries equal mass within its
scene. The pair cost is squared Bures–Wasserstein distance, including squared centre
distance. Log-domain Sinkhorn sweeps fit the uniform marginals. Each positive published
pair interpolates the centre and covariance along its Gaussian Wasserstein geodesic.
It also interpolates RGBA components in the supplied encoding. Opacity weights are split
according to coupling mass at each endpoint, interpolated and clamped to [0, 1].
The rendered alpha depends on the compositor.

| Prop | Timing | Meaning |
| --- | --- | --- |
| `source`, `destination` | Compile-time views, per-frame contents | 1–64 packed rows each. Both scenes require RGB and alpha in `float32x4` with components in [0, 1] or `unorm8x4`. An optional mask excludes rows before validation. |
| `spatialContext`, `destinationSpatialContext` | Compile-time | One shared local Cartesian frame supporting native planar distances. XYZ centres and one-sigma scales use the same length unit. |
| `search` | Compile-time | Pass `'exhaustive'` to opt in to the dense pair table. |
| `parameters` | Per-frame | Three float32 words `[t, epsilon, tolerance]`. `t` runs from 0 to 1. `epsilon` is in [1e-20, float32 maximum] in squared scene units. Absolute marginal tolerance is in [1e-6, 1]. |
| `maximumIterations` | Compile-time | 0–256 full sweeps, default 64. Zero publishes the independent coupling. |

Pair row `i * destination.positions.length + j` corresponds to source row `i` and destination row
`j`. The table holds at most 4,096 rows and retains the same layout on each submission.
Supply separate caller-owned pair-sized `positions`, `scales`, `rotations`, `opacities`, `colors`,
`transportMass`, `validity`, `sourceRows` and `destinationRows` views. Pass `output.validity` as the
mask of a downstream splat stage. Inactive pairs have zero mass, position, scale, opacity and
colour, identity rotation and row indices of `0xffffffff`.

`barycentricPositions` holds one conditional destination centre per source row, with NaN
components when the row has no published mass. Subnormal weighted coordinate terms can flush
to zero in this map. `maximumMarginalError` is one float32 absolute error, measured across
both marginals of the published plan. Subnormal probabilities are written as zero.

Input position components must be finite and within ±1e6. Scales are in [1e-6, 1e6] with
a within-splat ratio at most 64. For every eligible pair, squared cost divided by `epsilon`
must be at most 1024. Empty eligible populations, malformed live settings or unresolved
pair costs suppress the plan and make the marginal error NaN. On a sweep-budget exit the
last plan is published with `iterationLimitReached = 1`.

Each status field is a one-row `uint32` view. `iterationCount` counts completed sweeps.
`converged` certifies the marginal tolerance, and `complete` additionally requires zero
`invalidCount` and `unresolvedCount`. `invalidCount` counts excluded unmasked input rows.
`unresolvedCount` counts eligible pairs that fail the numerical envelope or factorization.
`approximation` marks a published bounded entropic plan.

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSplatTransportMorph,
  getGPUSplatTransportMorphParameterValues,
  type GPUSplatScene,
  type GPUSplatTransportMorphOutput
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/api';

declare const graph: GPUCommandGraph;
declare const source: GPUSplatScene;
declare const destination: GPUSplatScene;
declare const output: GPUSplatTransportMorphOutput;

const values = getGPUSplatTransportMorphParameterValues({t: 0.5, epsilon: 2});
const settings = new GPUParameterBuffer(graph.device, {
  id: 'morph-settings', format: 'float32', length: values.length, values
});
graph.add(new GPUSplatTransportMorph({
  source, destination, search: 'exhaustive', parameters: settings.importToGraph(graph), output
}));
```

{/* lens:GPUSplatTransportMorph */}

{/* parameters: GPUSplatTransportMorph generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatTransportMorph` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatTransportMorph`.

- Packer: `getGPUSplatTransportMorphParameterValues(settings?)`, writes `GPU_SPLAT_TRANSPORT_MORPH_PARAMETER_LENGTH` (3) `float32` values.

Parameter-buffer settings packed by `getGPUSplatTransportMorphParameterValues`:

| Field | Type | Description |
|---|---|---|
| `t` (optional) | `number` | Interpolation fraction in [0, 1]. Default 0.5. |
| `epsilon` (optional) | `number` | Positive entropy strength in squared scene units. Default 1. |
| `tolerance` (optional) | `number` | Maximum absolute probability error in either marginal. Default 1e-5. |

{/* /parameters */}

### `GPUSplatBlockedTransportMorph`

Use this contributor when you can determine which groups of Gaussians may exchange mass. Both
scenes supply packed decoded rows with RGBA colours in `float32x4` with components in [0, 1] or
`unorm8x4`, and may supply masks. Supply both scenes in one common local Cartesian frame using
the same native units. Supply one `{sourceCount, destinationCount}` for each compatible block,
with the rows of each scene contiguous in that order. Counts include masked rows and must cover
each scene exactly. Set `search` to `'exhaustive'` to evaluate all eligible pairs within each block.
Block layout, search, view identities, spatial contexts and the sweep budget are fixed at
construction. Scene values, masks and `[t, epsilon, tolerance]` can change on replay.

The contributor accepts 1–64 blocks with 0–128 rows per side of each block. Each block needs at
least one row on either side and has at most 16,384 pair slots. Pair evaluation uses 8×8 tiles.
A sole two-sided block with at most 64 rows per side uses the dense solve and publication path of
[`GPUSplatTransportMorph`](#gpusplattransportmorph). The sweep budget is 0–256 per block and defaults
to 64. The total contributor graph is capped at 32,768 commands, so some combinations of blocks and
sweeps exceed the budget. Device storage and dispatch limits also apply.

Give each pair column `sum(sourceCount * destinationCount)` rows. A block starts after the pair
slots of all preceding blocks. Its local pair index is
`localSourceRow * destinationCount + localDestinationRow`. Columns may be zero-length end-of-buffer
views if there are no pair slots. For positive published mass, `sourceRows` and `destinationRows`
name scene-relative input rows. Each published pair interpolates its centre and covariance along
the Gaussian Wasserstein geodesic and interpolates RGBA in the input encoding. Pass `validity` as
the mask of a downstream splat stage.
`barycentricPositions` holds one conditional destination centre per source row, with NaN components
where the row has no published transport.

Each eligible row has equal weight within its scene. The source and destination shares of a block
are their fractions of the eligible scene totals. A side with no eligible rows has share zero.
The contributor fits uniform local marginals and scales the block's plan by the smaller of the
two scene shares. Each side's unmatched mass is its share minus the published coupling budget.
Malformed live settings or unresolved pair geometry suppress a block's plan and leave its full
shares unmatched. Pair opacity contributions scale with the matched portion of the endpoint
row's mass, and rendered alpha depends on compositing. Float32 rounding and subnormal mass
suppression can shift published marginals. Subnormal weighted coordinate terms can flush to zero.

Positions must be finite and within ±1e6. Scales must be in [1e-6, 1e6] with a within-splat scale
ratio at most 64. Squared Bures–Wasserstein cost divided by `epsilon` must be at most 1024 for each
eligible pair. Valid live settings use `t` in [0, 1], `epsilon` in [1e-20, float32 maximum] in squared
scene units and `tolerance` in [1e-6, 1].

Allocate one row per block in every column of `output.blockDiagnostics`. The float32 columns
hold `sourceMass`, `destinationMass`, `matchedMass`, `sourceUnmatchedMass`,
`destinationUnmatchedMass` and `maximumMarginalError`. Marginal error is measured in normalized
block probabilities before scene weighting. The uint32 columns hold `iterationCount`, `converged`,
`iterationLimitReached`, `invalidCount`, `unresolvedCount`, `complete` and `approximation`. With a
zero sweep budget a solvable block publishes the independent coupling and sets
`iterationLimitReached`. A block that exhausts its budget keeps its last plan. A known empty
coupling with valid parameters converges in zero sweeps with zero marginal error under the tiled
path. The dense single-block path retains its empty-population behavior and reports NaN error
without a plan. `complete` requires convergence and zero invalid rows and unresolved pairs, and
permits known unmatched mass. `approximation` marks publication of a positive-budget entropic plan.

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSplatBlockedTransportMorph,
  getGPUSplatTransportMorphParameterValues,
  type GPUSplatBlockedTransportMorphOutput,
  type GPUSplatScene
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/api';

declare const graph: GPUCommandGraph;
declare const source: GPUSplatScene;
declare const destination: GPUSplatScene;
declare const output: GPUSplatBlockedTransportMorphOutput;

// The scenes have 12 and 15 rows. Allocate 96 pair slots and four diagnostic rows.
const blocks = [
  {sourceCount: 9, destinationCount: 10},
  {sourceCount: 2, destinationCount: 3},
  {sourceCount: 1, destinationCount: 0},
  {sourceCount: 0, destinationCount: 2}
];
const values = getGPUSplatTransportMorphParameterValues({t: 0.5, epsilon: 2.5});
const settings = new GPUParameterBuffer(graph.device, {
  id: 'blocked-morph-settings', format: 'float32', length: values.length, values
});
graph.add(new GPUSplatBlockedTransportMorph({
  source, destination, blocks, search: 'exhaustive', parameters: settings.importToGraph(graph), output
}));
```

{/* lens:GPUSplatBlockedTransportMorph */}

{/* parameters: GPUSplatBlockedTransportMorph generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatBlockedTransportMorph` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatBlockedTransportMorph`.

- Packer: `getGPUSplatTransportMorphParameterValues(settings?)`, writes `GPU_SPLAT_TRANSPORT_MORPH_PARAMETER_LENGTH` (3) `float32` values.
  - Input port: `parameters`.

Parameter-buffer settings packed by `getGPUSplatTransportMorphParameterValues`:

| Field | Type | Description |
|---|---|---|
| `t` (optional) | `number` | Interpolation fraction in [0, 1]. Default 0.5. |
| `epsilon` (optional) | `number` | Positive entropy strength in squared scene units. Default 1. |
| `tolerance` (optional) | `number` | Maximum absolute probability error in either marginal. Default 1e-5. |

{/* /parameters */}

## Gaussian analysis

### Population of downstream statistics

Downstream statistics describe the retained scene rows that meet the consumer's eligibility rules.
An emitted simplify representative counts once, and a masked or capacity-dropped row is excluded.
`sourceCounts` supplies weights for explicitly weighted measures of the representatives. Those
counts alone cannot reconstruct arbitrary statistics over the original shapes. Claims about the
original population require upstream loss and approximation evidence and a method that preserves
the statistic being reported.

### `GPUSplatShapeStatistics`

Describe the shape and size of each Gaussian directly in the scene. Use the row flags to identify
thin needles, oversized splats, near-transparent splats, and axes whose normal direction is
ambiguous. With one-sigma lengths `s1 ≥ s2 ≥ s3`, the shape triplet is `((s1−s2)/s1, (s2−s3)/s1,
s3/s1)`. The results use float32 in a local Cartesian frame. Shape descriptors and measures
are computed once per retained, eligible scene row, including each eligible simplify representative.

| Prop | Timing | Meaning |
| --- | --- | --- |
| `scene` | Compile-time view layout, per-frame contents | Packed positions, scales, rotations, opacities, and optional mask. A nonzero mask value keeps the row. |
| `spatialContext` | Compile-time, optional | Native planar coordinates in one local linear length unit. Defaults to native planar. |
| `output` | Compile-time view layout | Caller-owned destinations listed below. |
| `parameters` | Compile-time view layout, per-frame contents, optional | Eight float32 words from `getGPUSplatShapeStatisticsParameterValues`. If omitted, the graph uploads the constructor settings on each encoding. |
| `needleThreshold` | Per-frame setting or constructor fallback | Minimum middle-to-largest scale ratio, in [0, 1]. Default 0.1. |
| `oversizedThreshold` | Per-frame setting or constructor fallback | Maximum major-axis one-sigma length. Default largest finite float32. |
| `nearTransparentThreshold` | Per-frame setting or constructor fallback | Minimum opacity, in [0, 1]. Default 1/255. |
| `ambiguousNormalThreshold` | Per-frame setting or constructor fallback | Minimum relative gap `(s2−s3)/s1`, in [0, 1]. Default 0.01. |
| `orientation` | Per-frame setting or constructor fallback | `none` (default), `viewpoint`, or `up`. |
| `viewpoint` | Per-frame setting or constructor fallback | Three scene coordinates required in viewpoint mode. |
| `id` | Compile-time, optional | Prefix for graph nodes and validation errors. |

| Output | Format | Meaning |
| --- | --- | --- |
| `rowStatus` | Required uint32 per row | Zero for a clean row. Bits 1, 2, 4, 8, 16, and 32 mean invalid, needle, oversized, near-transparent, ambiguous normal, and masked. |
| `normals` | Optional float32x3 per row | Scene-space unit vector of the shortest local axis. Ties follow local x, y, z order. |
| `sortedScales` | Optional float32x3 per row | Descending one-sigma lengths. |
| `shapes` | Optional float32x3 per row | Linearity, planarity and sphericity. |
| `measures` | Optional float32x3 per row | Volume `4πs1s2s3/3`, area `πs1s2`, and opacity mass `opacity·(2π)^(3/2)·s1s2s3`. |
| `status.flaggedCount` | Optional uint32 scalar | Rows with any flag, including masked rows. |
| `status.invalidCount` | Optional uint32 scalar | Invalid unmasked scene rows. |

Every supplied view is written on each run. Masked and invalid rows get zero triplets and an
exclusive masked or invalid bit. On a valid row, any combination of the four shape flags can be
set. Tied shortest scales always flag ambiguity. Shape selects the first tied local axis in x, y,
z order. The stable descending eigensystem from `GPUSplatPrincipalAxes` puts the last tied local
axis in `minorAxes`, which can be perpendicular to the shape normal. For identity rotation and
scales `[2, 1, 1]`, shape returns local +Y and the principal minor axis is local +Z. Overflowed
measures saturate to largest finite float32.

The limit is 8,388,608 scene rows from a single packed view per column. Every bound view must also
fit the device's aligned storage binding. With an empty scene, the graph clears only the requested
scalar statuses. Pass a parameters view to change thresholds or orientation on the same compiled
graph.

```ts
import {GPUSplatShapeStatistics} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUSplatScene} from '@luma-contributors/analysis/splat-analysis';

declare const graph: GPUCommandGraph;
declare const scene: GPUSplatScene;
declare const normals: GraphDataView<'float32x3'>;
declare const rowFlags: GraphDataView<'uint32'>;

// scene uses local Cartesian coordinates. normals and rowFlags are caller-owned row views.
graph.add(new GPUSplatShapeStatistics({
  scene,
  orientation: 'up',
  output: {normals, rowStatus: rowFlags}
}));
```

Pass any descriptor triplet to `GPUSplatAttributeRaster` as a row-aligned, three-component
attribute with the scene's frame. Mask or handle flagged rows before rasterizing when your
analysis excludes them. The resulting band can feed raster zonal statistics after choosing a
descriptor component and carrying its raster validity.

{/* parameters: GPUSplatShapeStatistics generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatShapeStatistics` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatShapeStatistics`.

- Packer: `getGPUSplatShapeStatisticsParameterValues(settings?)`, writes `GPU_SPLAT_SHAPE_STATISTICS_PARAMETER_LENGTH` (8) `float32` values.

Parameter-buffer settings packed by `getGPUSplatShapeStatisticsParameterValues`:

| Field | Type | Description |
|---|---|---|
| `needleThreshold` (optional) | `number` | Flag a needle when `s2 / s1` is below this ratio in [0, 1]. Defaults to 0.1. |
| `oversizedThreshold` (optional) | `number` | Flag when `s1` exceeds this size in scene units. Defaults to the largest finite float32. |
| `nearTransparentThreshold` (optional) | `number` | Flag when opacity is below this value in [0, 1]. Defaults to 1 / 255. |
| `ambiguousNormalThreshold` (optional) | `number` | Flag when `(s2 - s3) / s1` is below this ratio in [0, 1]. Defaults to 0.01. |
| `orientation` (optional) | `'none' \| 'viewpoint' \| 'up'` | Keep the axis sign (default), flip toward the viewpoint, or make z nonnegative. |
| `viewpoint` (optional) | `readonly [number, number, number]` | Viewpoint in the scene frame. Required with viewpoint orientation. |

{/* /parameters */}

### `GPUSplatPrincipalAxes`

Find the principal directions and scene-frame covariance of each Gaussian ellipsoid. If `R` is the
normalized quaternion rotation and `s` holds one-sigma lengths, the covariance is `R diag(s²) Rᵀ`.
The sorted squared lengths are its eigenvalues, in squared scene units, and the matching rotation
columns give its unit eigenvectors. Equal lengths retain local x, y, z order. Each reported axis
has its largest-magnitude component positive, with ties going to the earliest component. When all
three axes are supplied, a right-handed basis takes precedence over the minor axis sign. On a
shortest-scale tie, the stable sort puts the last tied local axis in `minorAxes`. The normal from
`GPUSplatShapeStatistics` uses the first tied local axis and can be perpendicular. Calculations
use float32 in the local Cartesian scene frame.

| Prop | Timing | Meaning |
| --- | --- | --- |
| `scene` | Compile-time views, per-frame contents | One packed view per decoded Gaussian column. A nonzero mask keeps its row. |
| `output` | Compile-time views | Caller-owned destinations listed below. |
| `spatialContext` | Compile-time, optional | Defaults to native planar coordinates in one linear scene unit. |
| `parameters` | Compile-time view, per-frame contents, optional | One float32 word from `getGPUSplatPrincipalAxesParameterValues`. |
| `degeneracyTolerance` | Per-frame setting or constructor fallback | Adjacent eigenvalue gap as a fraction of the larger member of the pair. Accepts `[0, 1]` and defaults to `1e-5`. If `parameters` is omitted, a graph-owned view receives the packed constructor value. |
| `id` | Compile-time, optional | Graph node and validation message prefix. |

| Output | Format | Meaning |
| --- | --- | --- |
| `eigenvalues` | `float32x3` per row | Descending squared scales. |
| `majorAxes`, `middleAxes`, `minorAxes` | Optional `float32x3` each per row | Matching unit eigenvectors in the scene frame. |
| `covariances` | Packed `float32`, six words per row | Upper-triangle entries in row-major order `xx, xy, xz, yy, yz, zz`. |
| `anisotropy` | Optional `float32x3` per row | `sqrt(3/2) × norm(λ − mean(λ)) / norm(λ)`, `s1/s2`, and `s2/s3`, where `s1 ≥ s2 ≥ s3`. |
| `rowStatus` | `uint32` per row | 0 usable, 1 invalid, 2 masked, 4 degenerate ordering, 8 variance overflow. Invalid, masked and variance-overflow rows write zeros. Degenerate rows retain their chosen values and basis. |
| `status.invalidCount` | Optional one-row `uint32` | Number of unmasked rows that fail scene validation. |

Every supplied destination is rewritten on replay. The row cap is `5,592,405` so the six
covariance words per row fit a 128 MiB binding. Bindings must fit the target device. Elongation
and flattening saturate at `1,000,000`.

When positive and negative contributions to a cross-covariance nearly cancel, its absolute
rounding error scales with the sum of their magnitudes. A small cross-covariance can therefore
have high relative error. Eigenvalue and row status destinations can share a buffer when their
aligned bindings are disjoint.

```ts
import {GPUSplatPrincipalAxes} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUSplatScene} from '@luma-contributors/analysis/splat-analysis';

declare const graph: GPUCommandGraph;
declare const scene: GPUSplatScene;
declare const eigenvalues: GraphDataView<'float32x3'>;
declare const covariances: GraphDataView<'float32'>;
declare const rowFlags: GraphDataView<'uint32'>;
declare const invalidCount: GraphDataView<'uint32'>;

// The scene and destinations are packed views on this graph.
graph.add(new GPUSplatPrincipalAxes({
  scene,
  output: {eigenvalues, covariances, rowStatus: rowFlags, status: {invalidCount}}
}));
```

Use a transformed scene from `GPUSplatTransform` for analysis in a chosen local frame.
`GPUSplatAttributeRaster` accepts `eigenvalues` or `anisotropy` as a three-component attribute
when its frame uses the same scene row order. Matrix and dataframe workflows can read the packed
covariance and axis columns in scene row order, filtering with the row status bits. Use
`GPUSplatShapeStatistics` for sorted one-sigma lengths, linearity, planarity, sphericity and
volume.

{/* parameters: GPUSplatPrincipalAxes generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatPrincipalAxes` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatPrincipalAxes`.

- Packer: `getGPUSplatPrincipalAxesParameterValues(settings?)`, writes `GPU_SPLAT_PRINCIPAL_AXES_PARAMETER_LENGTH` (1) `float32` values.

Parameter-buffer settings packed by `getGPUSplatPrincipalAxesParameterValues`:

| Field | Type | Description |
|---|---|---|
| `degeneracyTolerance` (optional) | `number` | Relative eigenvalue gap in [0, 1], inclusive. Each adjacent pair uses its larger eigenvalue as denominator. Defaults to 1e-5. |

{/* /parameters */}

### `GPUSplatOverlap`

Find splats whose Gaussians occupy nearly the same space, identify splats with little overlap
among their listed neighbors, or assign edge weights for clustering. With mean covariance `Σ = (Σᵢ
+ Σⱼ)/2` and center difference `d = μᵢ − μⱼ`, the coefficient is `exp(−dᵀΣ⁻¹d/8) ·
sqrt(sqrt(det(Σᵢ) · det(Σⱼ)) / det(Σ))`. Calculations use float32. Translate large coordinates
near a local origin with `GPUSplatTransform` to preserve center precision.
With opacity weighting, a pair with either opacity zero resolves to zero without a
determinant calculation.

| Prop | Timing | Meaning |
| --- | --- | --- |
| `scene` | Construction layout, per-frame contents | Packed positions, scales, rotations, opacities and optional mask. |
| `neighbors` | Construction layout and capacity, per-frame contents | Pass `producer.outputNeighbors` from a search on `scene.positions` with implicit source order, or provide fixed-stride scene-row indices, counts, capacity and optional producer status. Squared distances are unused. |
| `spatialContext` | Optional at construction | Local planar coordinates with native metric. Defaults to native planar. |
| `output` | Construction layout | Caller-owned packed destinations. |
| `weightedBy` | Optional at construction | `'none'` by default, or `'opacity'` to multiply each coefficient by both rows' opacities. |
| `parameters` | Optional construction layout, per-frame contents | One float32 word from `getGPUSplatOverlapParameterValues`, for threshold updates on a compiled graph. |
| `minimumOverlap` | Optional constructor fallback | Inclusive threshold in [0, 1]. Defaults to 0.5. If no parameter view is supplied, this value initializes a graph-owned float32 view. |
| `id` | Optional at construction | Prefix for graph nodes and validation messages. |

| Output | Format | Meaning |
| --- | --- | --- |
| `overlaps` | Float32, rows × capacity | Resolved coefficients are in [0, 1]. Unused and excluded slots contain zero. Unresolved pairs contain NaN. |
| `maximumOverlaps` | Float32 per row | Maximum listed eligible coefficient, zero when absent, or NaN if any pair in the row is unresolved. |
| `maximumOverlapRows` | Uint32 per row | Smallest scene row with the maximum eligible coefficient, or `0xffffffff` when absent or unresolved. |
| `overlapSums` | Float32 per row | Sum of resolved eligible coefficients only. |
| `overlapCounts` | Uint32 per row | Resolved eligible coefficients at or above the threshold. |
| `rowStatus` | Uint32 per row | Bits 1, 2, 4 and 8 mean invalid scene row, masked, truncated and incomplete neighborhood. Bits 4 and 8 can combine with other flags. |
| `status.candidateOverflow` | Uint32 scalar | One for an unresolved pair, a truncated list, or a neighbor-producer invalid query or unsupported extent, including for excluded rows. |
| `status.invalidCount` | Uint32 scalar | Number of invalid unmasked scene rows. |

The limit is 524,288 scene rows and 1–64 slots per row. Each aligned view must fit the device's
storage binding limit. Scaled covariance arithmetic covers one-sigma lengths from 0.001 to 300
scene units, including anisotropic pairs. Invalid and masked rows have zero-valued overlap outputs
and the missing-row sentinel. Every output is rewritten on each run.
Treat zero sums or counts on an unresolved row as partial evidence. Check the maximum for NaN
and carry the loss status when using overlap to judge isolation.

```ts
import {GPUSplatOverlap} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUSplatScene} from '@luma-contributors/analysis/splat-analysis';

declare const graph: GPUCommandGraph;
declare const scene: GPUSplatScene;
declare const neighborhood: import('@luma-contributors/analysis/pointcloud-analysis').GPUPointCloudNeighborhoods;
declare const overlaps: GraphDataView<'float32'>;
declare const maximumOverlaps: GraphDataView<'float32'>;
declare const maximumOverlapRows: GraphDataView<'uint32'>;
declare const overlapSums: GraphDataView<'float32'>;
declare const overlapCounts: GraphDataView<'uint32'>;
declare const rowFlags: GraphDataView<'uint32'>;
declare const candidateOverflow: GraphDataView<'uint32'>;
declare const invalidCount: GraphDataView<'uint32'>;

// The neighborhood was added to this graph with scene.positions and no queryRows.
graph.add(new GPUSplatOverlap({
  scene,
  neighbors: neighborhood.outputNeighbors,
  weightedBy: 'none',
  minimumOverlap: 0.5,
  output: {
    overlaps, maximumOverlaps, maximumOverlapRows, overlapSums, overlapCounts,
    rowStatus: rowFlags, status: {candidateOverflow, invalidCount}
  }
}));
```

Pass the unweighted `overlaps` with the same neighbor list and capacity to `GPUSplatClustering`
for its geometric link rule. Use opacity weighting for visible-redundancy scores. The row-aligned
maximum or sum can be rasterized as an attribute by `GPUSplatAttributeRaster` with a frame for the
same scene.

{/* parameters: GPUSplatOverlap generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatOverlap` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatOverlap`.

- Packer: `getGPUSplatOverlapParameterValues(settings?)`, writes `GPU_SPLAT_OVERLAP_PARAMETER_LENGTH` (1) `float32` values.

Parameter-buffer settings packed by `getGPUSplatOverlapParameterValues`:

| Field | Type | Description |
|---|---|---|
| `minimumOverlap` (optional) | `number` | Count eligible pairs with weights at least this value in [0, 1]. Defaults to 0.5. |

{/* /parameters */}

### `GPUSplatCollisionQuery`

Test a batch of ellipsoid poses against the Gaussians in one local Cartesian scene. Pose radii
are positive semi-axis lengths in scene units. The contributor normalizes each local-to-scene
quaternion in WXYZ order. Gaussian scales are linear one-sigma lengths and are multiplied by
`sigmaLevel`, which defaults to 3.

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSplatCollisionQuery,
  type GPUSplatCollisionQueryProps,
  GPU_SPLAT_COLLISION_QUERY_PARAMETER_LENGTH,
  getGPUSplatCollisionQueryParameterValues
} from '@luma-contributors/analysis/splat-analysis';

declare const scene: GPUSplatCollisionQueryProps['scene'];
declare const queries: GPUSplatCollisionQueryProps['queries'];
declare const output: GPUSplatCollisionQueryProps['output'];

const parameterBuffer = new GPUParameterBuffer(device, {
  id: 'collision-query-parameters',
  format: 'float32',
  length: GPU_SPLAT_COLLISION_QUERY_PARAMETER_LENGTH,
  values: getGPUSplatCollisionQueryParameterValues({sigmaLevel: 3, maximumCollisionCount: 8})
});
graph.add(new GPUSplatCollisionQuery({
  scene, queries, search: 'exhaustive', parameters: parameterBuffer.importToGraph(graph), output
}));
```

Supply a two-word float32 `parameters` view to change `sigmaLevel` and
`maximumCollisionCount` on replay. The packer writes them in that order. Without a view, the
constructor supplies the values. The count cap is an integer from 0 through 262,144 and defaults
to 262,144. The exhaustive search is limited to 262,144 rows per input table and 1,048,576 pairs.

For ellipsoid shape matrices `A` and `B` and centre difference `d`, the pair margin is the
maximum of `s(1-s) dᵀ[(1-s)A+sB]⁻¹d` over `s` in `[0, 1]`, minus one. Negative margins
indicate overlap, zero indicates tangency, and positive margins indicate separation. The
GPU uses 32 golden-section rounds and counts margins at or below the dimensionless contact
tolerance of `1e-4`.

Allocate one row per pose for each of these outputs. Every destination is rewritten on submission.

| Output | Meaning |
| --- | --- |
| `collides` | One if any resolved pair with the pose meets the contact tolerance. |
| `collisionCount` | Number of resolved contacts, capped at `maximumCollisionCount`. |
| `nearestMargin` | Minimum dimensionless pair margin, positive infinity if no splat is eligible, or NaN for an unusable pose. |
| `validity` | One if the pose and runtime parameters are usable and every eligible pair was resolved. |

`output.status` holds three one-word outputs. `invalidCount` counts malformed poses and
unmasked malformed splats once each. `unresolvedCount` counts eligible pairs the GPU could
not resolve. Invalid runtime settings make all poses unusable and count each otherwise eligible
pair as unresolved. Resolved pairs still contribute to the collision flag and count of a pose
with an unresolved pair. `overflow` is one if any resolved collision count exceeds the cap.
The flag and margin are independent of that cap. Status words can share a buffer at disjoint
offsets. The co-bound pairs (`collides` with `collisionCount` and `nearestMargin` with
`validity`) need disjoint aligned binding ranges.

The scene mask excludes rows before validation. Valid opacity values do not affect contact.
Scaled centre differences support subnormal centres and differences outside float32 range.
Choose a local origin before storing centre coordinates to preserve small separations.
Effective radii must be positive normal float32 magnitudes, and the smallest effective radius
in each pair must be at least `2^-16` times the largest.
A pair is unresolved when its score exceeds float32 range, the contact polynomial cannot be
bounded reliably, or the score interval includes the contact threshold. The interval accounts
for quaternion-to-axis conversion, cancellation and roundoff in the contact polynomial, the
golden-section search, and conversion of centre differences. Two spheres use the closed form
based on the sum of their radii.

The contact criterion follows [Gilitschenski and Hanebeck](https://tisl.utm.utoronto.ca/publication/201207-fusion-kalman_filter_fault_detection/fusion12-kalman_filter_fault_detection.pdf)
and is used by [Splat-Nav](https://arxiv.org/abs/2403.02751).

#### Indexed search and nearest source IDs

Choose `search: 'indexed'` when constructing the query to refit a scene BVH on replay
using the current centres, scales, mask and `sigmaLevel`. The traversal uses the same
ellipsoid contact test as `search: 'exhaustive'`. It skips a subtree only when its bounds
certify that every eligible pair is a resolved miss and its scores are strictly above a
resolved score already found for the pose. The minimum margin is still available when
all eligible splats are separated. Scene rows retain their input order. Spatially coherent
row order improves pruning.

Both routes allow up to 262,144 rows per geometry table. The exhaustive route allows up
to 1,048,576 pairs. The indexed route allows up to 1,048,576 pose/subtree walks
(`GPU_SPLAT_COLLISION_QUERY_MAXIMUM_INDEX_TASKS`). The tree pads the scene to the next power
of two and each walk visits at most 63 nodes with up to 32 leaf tests. A nonempty indexed
batch requires eight storage buffer bindings per shader stage. That check runs before
scratch is declared, allowing an exhaustive fallback with the same contributor ID when
the batch fits the exhaustive limits.

Pruning is certified for centre component magnitudes through `2^30` and effective radii
from `2^-20` through `2^30`, with a largest-to-smallest radius ratio of at most four across
the pose and subtree, including the scene radius rounding allowance. Dense scenes and
scenes outside the pruning range can still require the narrow phase for every eligible
splat. The narrow-phase numerical limits and unresolved diagnostics apply to both routes.

Either route accepts `output.nearestSourceIds`, a caller-owned packed uint32 view with one
row per pose. The splat with the smallest computed contact score wins before one is
subtracted to form the margin. Scores below the positive normal float32 range compare as
zero, and ties choose the lowest scene row. Supply an aligned packed uint32 `sourceIds`
view with one ID per scene row, or omit it to publish scene row indices. The output is
`0xffffffff` for zero pose validity or no eligible splat. A matching row can also carry
that missing ID. For an empty scene, `sourceIds` can be a zero-length view at the end of
a buffer in the same graph. Use separate buffers for `nearestSourceIds` and `validity`
when both the scene and the pose batch are nonempty.

{/* lens:GPUSplatCollisionQuery */}

The exhaustive lens tests five poses against two scene spheres at two sigma. The usable
poses have nearest margins of −1, 0, about 0.0000305 and 1.25. Zero is geometric tangency.
The slightly separated third pose also counts as contact because its certified margin is
within the dimensionless tolerance of 0.0001. The fourth pose is closest to scene row one.
The first pose has two contacts, publishes a count of one and sets overflow. The final pose
has a zero radius on one axis, so its margin is missing and its validity is zero.

::lens{scenario=splat-analysis.splat-collision-query rung=result caption="Overlap, geometric tangency, tolerance contact, separation and an invalid pose."}
::lens{scenario=splat-analysis.splat-collision-query rung=formula caption="Nearest signed margin from the ellipsoid contact condition."}
::lens{scenario=splat-analysis.splat-collision-query rung=graph caption="Pair contact evaluation, per-pose reduction and named status."}

{/* parameters: GPUSplatCollisionQuery generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatCollisionQuery` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatCollisionQuery`.

- Packer: `getGPUSplatCollisionQueryParameterValues(settings?, id?)`, writes `GPU_SPLAT_COLLISION_QUERY_PARAMETER_LENGTH` (2) `float32` values.
  - `id` (`unknown`)

Parameter-buffer settings packed by `getGPUSplatCollisionQueryParameterValues`:

| Field | Type | Description |
|---|---|---|
| `sigmaLevel` (optional) | `number` | Gaussian semi-axis multiplier, a positive normal float32, defaulting to 3. |
| `maximumCollisionCount` (optional) | `number` | Inclusive per-query count cap, 0 through MAXIMUM_ROWS, defaulting to MAXIMUM_ROWS. |

{/* /parameters */}

### `GPUSplatDensity`

How strongly do nearby Gaussians support each splat centre? The field at centre `mu_i` sums
`opacity_j exp(-0.5 (mu_i - mu_j)^T Sigma_j^-1 (mu_i - mu_j))` over retained usable neighbors.
Each term uses the contributing Gaussian's shape and orientation. The field carries a rounding
residual through the neighbor sum and optional self addition to preserve weak contributions.
The geometric and eligible radius densities divide their respective counts by `4π radius³ / 3`.

| Prop | Timing | Meaning |
| --- | --- | --- |
| `scene` | Compile-time layout, per-frame contents | Packed Gaussian centres, scales, quaternions, opacities and optional mask in local Cartesian coordinates. |
| `neighbors` | Compile-time layout and capacity, per-frame contents | Pass `producer.outputNeighbors` from an identity-order search on the scene positions, or provide fixed-stride views and capacity in scene order. Kth outputs require squared distances. |
| `radius` | Per-frame with parameters, otherwise fixed | For external lists, supply the positive radius in scene units used to build them. With a producer result, the radius comes from that result, including a live radius from the producer parameter view. |
| `neighborCount` | Per-frame with parameters, otherwise fixed | One-based usable neighbor rank. Defaults to 1. |
| `minimumAlpha` | Per-frame with parameters, otherwise fixed | Individual term threshold for support counts. Defaults to 1/255. |
| `includeSelf` | Per-frame with parameters, otherwise fixed | Adds the query opacity to the field. Defaults to false. Keep it false for a surrounding-field handoff to outlier detection. |
| `parameters` | Compile-time view, per-frame contents | Four float32 words for `radius`, `neighborCount`, `minimumAlpha`, and `includeSelf`. For a producer result, call `getGPUSplatDensityParameterValues({radius: 'neighbors', neighborCount, minimumAlpha, includeSelf}, neighbors.capacity)` to reserve the radius word. The producer radius takes precedence. For external lists, pack a numeric radius. |
| `output` | Compile-time | Packed caller-owned result views on distinct buffers disjoint from the inputs. |
| `spatialContext` | Compile-time | Native planar coordinates in linear scene units. |
| `id` | Compile-time | Graph and validation prefix, default `gpu-splat-density`. |

| Output | Format | Meaning |
| --- | --- | --- |
| `fieldDensities` | float32 per row | Field at the query centre. It is a lower bound when candidate coverage is incomplete. |
| `neighborDensities` | float32 per row | Reported geometric count per cubic scene unit. Counts include truncated slots and can be partial when neighborhood coverage is incomplete. |
| `eligibleNeighborDensities` | Optional float32 per row | Retained unmasked valid neighbors per cubic scene unit. Exact for a complete list and a lower bound when the list is truncated or coverage is incomplete. |
| `supportCounts` | uint32 per row | Retained usable terms at or above `minimumAlpha`. |
| `kthDistances`, `kthDensities` | Optional float32 per row | `d_k` and `k / (4π d_k³ / 3)`. Both are zero for a missing rank, coincident centres or an unresolved distance. A zero stored square triggers a scaled norm if the centre displacement contains a positive normal float32 magnitude. |
| `rowStatus` | uint32 per row | `1` invalid unmasked Gaussian, `2` masked query, `4` truncated, `8` kth missing, `16` kth neighbor coincident, `32` invalid runtime settings, `64` incomplete neighborhood coverage, `128` kth distance unresolved. A zero word indicates no reported issue. |
| `status.candidateOverflow` | One uint32 | One when any list was truncated or the producer reported incomplete coverage. |
| `status.invalidCount` | One uint32 | Number of unmasked invalid Gaussian rows. |

Each submission rewrites all outputs. Masked and invalid queries get zero numeric results. A
masked or invalid neighbor remains in the producer's geometric count, with no contribution to
the field, support count or kth rank. A scene accepts up to 524288 rows and 64 slots per query.
Device storage-binding limits also apply. Calculations use float32 and volumes use cubic scene
units. Density overflow saturates at the largest finite float32 value. Move large global
coordinates near a local origin with `GPUSplatTransform`.

```ts
import {GPUSplatDensity} from '@luma-contributors/analysis/splat-analysis';
import {GPUPointCloudNeighborhoods} from '@luma-contributors/analysis/pointcloud-analysis';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUSplatScene} from '@luma-contributors/analysis/splat-analysis';

declare const graph: GPUCommandGraph;
declare const scene: GPUSplatScene;
declare const indices: GraphDataView<'uint32'>;
declare const counts: GraphDataView<'uint32'>;
declare const squaredDistances: GraphDataView<'float32'>;
declare const neighborhoodStatus: GraphDataView<'uint32'>;
declare const fieldDensities: GraphDataView<'float32'>;
declare const neighborDensities: GraphDataView<'float32'>;
declare const supportCounts: GraphDataView<'uint32'>;
declare const rowStatus: GraphDataView<'uint32'>;
declare const candidateOverflow: GraphDataView<'uint32'>;
declare const invalidCount: GraphDataView<'uint32'>;

const neighborOutput = {indices, counts, squaredDistances, status: neighborhoodStatus};
const grid = {
  origin: [-8, -8, -8] as const,
  dimensions: [16, 16, 16] as const,
  cellSize: 1
};
const radius = 1.5;
const neighborhood = new GPUPointCloudNeighborhoods({
  positions: scene.positions,
  radius,
  capacity: 32,
  grid,
  output: neighborOutput
});
graph.add(neighborhood);
graph.add(new GPUSplatDensity({
  scene,
  neighbors: neighborhood.outputNeighbors,
  output: {
    fieldDensities,
    neighborDensities,
    supportCounts,
    rowStatus,
    status: {candidateOverflow, invalidCount}
  }
}));
```

For floater diagnostics, pass `densityOutput` as a `GPUSplatDensityPort` containing
`fieldDensities` and `rowStatus`. Build both stages with the same scene, mask and lists, and
set `includeSelf: false` in density on every frame. The row flags distinguish unavailable
fields from valid zero fields.
`GPUSplatToVoxelGrid` evaluates the same per-Gaussian term on a 3D grid with a Mahalanobis
support cutoff. At the same sample location, compare sums when self inclusion, the neighbor
radius and retained capacity, and voxel support select the same Gaussians. Use
`GPUSplatCrossSection` to sample a planar slice.

{/* parameters: GPUSplatDensity generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatDensity` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatDensity`.

- Packer: `getGPUSplatDensityParameterValues(settings, capacity)`, writes `GPU_SPLAT_DENSITY_PARAMETER_LENGTH` (4) `float32` values.
  - `capacity` (`number`)

Parameter-buffer settings packed by `getGPUSplatDensityParameterValues`:

| Field | Type | Description |
|---|---|---|
| `neighborCount` (optional) | `number` | One-based rank in the usable retained list, from 1 to capacity. Defaults to 1. |
| `minimumAlpha` (optional) | `number` | A neighbor counts toward support when its field term is at least this value in [0, 1]. Defaults to 1 / 255. |
| `includeSelf` (optional) | `boolean` | Add the query splat's opacity to its field density. Defaults to false. |
| `radius` | `number \| 'neighbors'` | - |

{/* /parameters */}

### `GPUSplatOutlierDetection`

Find Gaussians that are isolated, unusually far from their neighbors, weakly supported by the
surrounding Gaussian field, low-overlap, oversized, faint, or needle-shaped. Use the keep mask to
exclude debris before estimating depth, elevation, or geometry.

| Prop | Meaning |
| --- | --- |
| `scene` | `GPUSplatScene`, one packed view per column in local Cartesian coordinates. Its contents, including `mask`, are per-frame. |
| `neighbors` | `GPUSplatNeighborsPort`, queried on this scene's positions in scene order. Supply `squaredDistances` for SPARSE or OVERSIZED and pass through producer `status` when available. Capacity and view shapes are fixed. |
| `criteria` | Construction switches `isolated`, `sparse`, `unsupported`, `oversized`, `faint`, `needle`, and `noOverlap`. Omitted switches are disabled. |
| `density` | Optional `GPUSplatDensityPort` containing `fieldDensities` and `rowStatus`. Pass the output of Density on the same scene, mask and lists, with `includeSelf: false` on every run. |
| `fieldDensities` | Optional independently validated, scene-aligned float32 field excluding the query's own term. Supply either `density` or `fieldDensities` to reuse a field. With neither, UNSUPPORTED evaluates the retained neighbors. |
| `maximumOverlaps` | Unweighted per-row maximum from `GPUSplatOverlap`, required for NO_OVERLAP. |
| `minimumOverlap`, `overlapParameters` | Minimum overlap in [0, 1], default 0.01, or an overriding one-word per-frame view packed by `getGPUSplatOutlierOverlapParameterValues`. |
| `parameters` | Optional eight-word float32 view packed by `getGPUSplatOutlierDetectionParameterValues`. Its contents can change between submissions. |
| Numeric settings | `minimumNeighbors` (1), `neighborCount` (4), `multiplier` (2), `minimumFieldDensity` (0.01), `maximumScale` (largest finite float32), `scaleMultiplier` (8), `minimumOpacity` (0.05), and `minimumAxisRatio` (0.1). Supply through the parameters view for replay or directly on props for fixed settings. |
| `spatialContext`, `id` | Optional construction settings for planar/native scene coordinates and graph resource names. |
| `output` | Caller-owned row views and scalar status views on distinct buffers. |

| Output | Meaning |
| --- | --- |
| `reasons` | uint32 bit set with ISOLATED (1), SPARSE (2), UNSUPPORTED (4), OVERSIZED (8), FAINT (16), NEEDLE (32), NO_OVERLAP (64). Bits can co-occur. |
| `mask` | uint32 with 1 for a valid unmasked row with no decisive reason, including undecided rows. This view can be passed directly as `scene.mask`. |
| `scores` | Signed float32 SPARSE z scores from the population of supported mean distances. Zero for unavailable scores and populations with zero spread. |
| `rowStatus` | uint32 bits 1 for truncation, 2 for incomplete neighborhood coverage, 4 for unusable supplied field evidence, 8 for an unusable distance, and 16 for an invalid supplied maximum overlap. Masking preserves the input-list diagnostics. |
| `status.flaggedCount` | Number of rows with a decisive reason. It is a tally over scene rows. |
| `status.invalidCount` | Number of unmasked rows failing Gaussian validation. |
| `status.candidateOverflow` | 1 if any query reports candidate loss or unusable evidence, 0 otherwise. |

ISOLATED checks the eligible radius count and accounts for potential omitted neighbors. NO_OVERLAP
compares the largest Bhattacharyya coefficient with its threshold. The distance statistic averages
up to the first `neighborCount` usable retained distances after taking their square roots. SPARSE checks
whether the result exceeds the population mean plus `multiplier` times population standard
deviation. UNSUPPORTED checks whether the sum of source-opacity-weighted Gaussian responses at the
query center is below `minimumFieldDensity`. OVERSIZED checks the largest one-sigma length against
the absolute limit and, when available, the relative distance limit. NEEDLE compares the
middle-to-largest scale ratio with `minimumAxisRatio`.

The maximum scene size is 524,288 rows, and each list can retain up to 64 entries.
Use `1 <= neighborCount <= 64` and `0 <= minimumNeighbors <= 524288`. All data columns are single
packed views, calculations use float32, and device binding limits also apply. Invalid and masked
queries get zero reasons, scores, and keep flags. Incomplete coverage suppresses list-dependent
decisions. If candidate loss leaves a distance mean unavailable, available scores still rank
their partial population and no SPARSE reason is emitted from it. Carry `candidateOverflow`
beside downstream status. For example,
voxel `complete` certifies the supplied masked scene, while outlier `candidateOverflow` qualifies
how the mask was derived.

```ts
import {GPUSplatOutlierDetection} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUSplatScene} from '@luma-contributors/analysis/splat-analysis';

type Props = import('@luma-contributors/analysis/splat-analysis').GPUSplatOutlierDetectionProps;
declare const graph: GPUCommandGraph;
declare const scene: GPUSplatScene;
declare const neighbors: Props['neighbors'];
declare const reasons: GraphDataView<'uint32'>;
declare const mask: GraphDataView<'uint32'>;
declare const scores: GraphDataView<'float32'>;
declare const rowStatus: GraphDataView<'uint32'>;
declare const flaggedCount: GraphDataView<'uint32'>;
declare const invalidCount: GraphDataView<'uint32'>;
declare const candidateOverflow: GraphDataView<'uint32'>;

const contributor = new GPUSplatOutlierDetection({
  scene,
  neighbors,
  criteria: {isolated: true, sparse: true},
  minimumNeighbors: 3,
  neighborCount: 4,
  multiplier: 2,
  output: {reasons, mask, scores, rowStatus, status: {flaggedCount, invalidCount, candidateOverflow}}
});
graph.add(contributor);
const cleanedScene = {...scene, mask};
```

Build the lists with `GPUPointCloudNeighborhoods` on the same `scene.positions` and pass its
output views, including status when present, and capacity to this contributor. Optionally connect
`GPUSplatOverlap.maximumOverlaps` and enable NO_OVERLAP. Feed the resulting mask to
`GPUSplatSelection`, `GPUSplatFrame`, or a scene-to-geometry contributor. For image-based cleanup,
logically AND the keep mask with row-aligned evidence from `GPUSplatContribution` or with
`GPUSplatDepthVariance` FLOATER evidence after mapping pixels to their source rows.

{/* parameters: GPUSplatOutlierDetection generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatOutlierDetection` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatOutlierDetection`.

- Packer: `getGPUSplatOutlierDetectionParameterValues(settings?)`, writes `GPU_SPLAT_OUTLIER_DETECTION_PARAMETER_LENGTH` (8) `float32` values.

Parameter-buffer settings packed by `getGPUSplatOutlierDetectionParameterValues`:

| Field | Type | Description |
|---|---|---|
| `minimumNeighbors` (optional) | `number` | Minimum eligible radius count for ISOLATED. Defaults to 1. |
| `neighborCount` (optional) | `number` | How many usable retained neighbors to average. Defaults to 4. |
| `multiplier` (optional) | `number` | Nonnegative population standard-deviation multiplier. Defaults to 2. |
| `minimumFieldDensity` (optional) | `number` | Minimum field of the other Gaussians. Defaults to 0.01. |
| `maximumScale` (optional) | `number` | Largest allowed one-sigma length in scene units. Defaults to the largest finite float32. |
| `scaleMultiplier` (optional) | `number` | Largest allowed scale as a multiple of the mean neighbor distance. Defaults to 8. |
| `minimumOpacity` (optional) | `number` | Minimum linear opacity in [0, 1]. Defaults to 0.05. |
| `minimumAxisRatio` (optional) | `number` | Minimum middle-to-largest one-sigma length ratio in [0, 1]. Defaults to 0.1. |

{/* /parameters */}

### `GPUSplatClustering`

Find connected splats that may belong to the same object or surface. Each retained neighbor slot
can link its two rows when both are eligible and all enabled rules hold. The distance cutoff is a
fixed length or `linkSigma × (max(scaleᵢ) + max(scaleⱼ))`. Gaussian overlap compares the
Bhattacharyya coefficient with `minimumOverlap`. Color compares Euclidean RGB distance, class
compares semantic IDs, and normal agreement compares `min(length(nᵢ − nⱼ), length(nᵢ + nⱼ))` with
`2 sin(angle / 2)`.

Calculations use float32 in a local Cartesian scene frame. Both distance modes refine ambiguous
cutoffs using the original centre words. Scale-aware mode uses the rounded comparison when its
scaled distance or cutoff is too small to square in normal float32. The inline and supplied
overlap routes use the same coefficient calculation for the same inputs. Use `GPUSplatTransform`
to move large coordinates closer to a local origin.
A pair with an unresolved coefficient can pass a zero overlap cutoff because the underlying
coefficient is nonnegative. The edge must still meet the other rules, and `candidateOverflow`
reports the unresolved coefficient.

| Prop | Timing | Meaning |
| --- | --- | --- |
| `scene` | Construction layout, per-frame contents | Single packed Gaussian columns. Optional mask filters rows. |
| `neighbors` | Construction layout and capacity, per-frame contents | Shared `GPUSplatNeighborsPort` in scene row order. Pass the producer's optional per-row `status` to carry incomplete support into `candidateOverflow`. Optional squared distances are unused. |
| `spatialContext` | Construction | Defaults to native planar coordinates. |
| `distanceMode` | Construction | `'absolute'` by default, or `'scale-aware'`. |
| `useOverlap` | Construction | Enable the Bhattacharyya cutoff. Defaults to enabled when `overlaps` is supplied. |
| `overlaps` | Construction layout, per-frame contents | Optional unweighted overlap coefficients in the exact neighbor-slot order. NaN marks an unresolved coefficient. Enabled overlap is computed inline when omitted. |
| `useColor`, `useSemanticIds`, `useNormals` | Construction | Optional rule switches, each false by default. Color uses `scene.colors` and class uses `scene.semanticIds`. |
| `maximumIterations` | Construction | Integer round budget from 0 through 64. Default 32. |
| `parameters` | Construction layout, per-frame contents | Six float32 words from `getGPUSplatClusteringParameterValues`, including the chord cutoff in word 4. Without a view the constructor settings populate the same GPU layout. |
| `linkDistance`, `linkSigma` | Constructor fallbacks or packed parameters | Nonnegative inclusive cutoffs, both defaulting to 1. |
| `minimumOverlap` | Constructor fallback or packed parameter | Inclusive unweighted coefficient in [0, 1]. Default 0.5. |
| `maximumColorDistance` | Constructor fallback or packed parameter | Nonnegative inclusive RGB cutoff. Default 0.1. Alpha is ignored. |
| `maximumNormalAngleDegrees` | Constructor fallback or packed parameter | Inclusive unoriented angle in [0, 90]. Default 30. |
| `minimumClusterSize` | Constructor fallback or packed parameter | Minimum integer membership. Default 1. |
| `output` | Construction layout | Caller-owned uint32 outputs on distinct buffers. |
| `id` | Construction | Optional graph node and error prefix. |

| Output | Shape | Meaning |
| --- | --- | --- |
| `labels` | Per row | Smallest row index in the component at convergence, or its current label at the round limit. Noise is `0xffffffff`. |
| `clusterSizes` | Per row | Population of the published label. Noise has size zero. |
| `denseLabels` | Optional, one row per scene row | Dense rank of the retained label in ascending canonical-label order. Noise is `0xffffffff`. |
| `rowStatus` | Per row | Bit 1 invalid splat, bit 2 masked, bit 4 list truncated, bit 8 incomplete neighborhood. |
| `status.clusterCount` | Scalar | Number of current label groups that meet the minimum size. |
| `status.iterationCount` | Scalar | Number of rounds executed, including the successful fixed-point round when present. |
| `status.converged` | Scalar | One for an unchanged round or empty scene. |
| `status.iterationLimitReached` | Scalar | One when the budget ended before a fixed point. |
| `status.invalidCount` | Scalar | Number of unmasked invalid scene rows. |
| `status.candidateOverflow` | Scalar | One if any list was truncated, the producer reported an invalid query or unsupported search extent, or overlap was unresolved for an otherwise eligible edge. Missing edges can split the result even if labels converged. |

The contributor accepts up to 524288 scene rows, 64 retained neighbors per row, and 64 rounds.
Each bound is checked at construction. Buffers also have to fit the device's aligned storage
binding limit. Update the settings via a `GPUParameterBuffer` to replay a compiled graph with a
new cutoff.

```ts
import {GPUSplatClustering} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/api';
import type {GPUSplatScene} from '@luma-contributors/analysis/splat-analysis';

type Props = import('@luma-contributors/analysis/splat-analysis').GPUSplatClusteringProps;
type Output = import('@luma-contributors/analysis/splat-analysis').GPUSplatClusteringProps['output'];
declare const graph: GPUCommandGraph;
declare const scene: GPUSplatScene;
declare const neighbors: Props['neighbors'];
declare const output: Output;

// graph, scene, neighbors and output are the caller's graph and packed views.
graph.add(new GPUSplatClustering({
  scene,
  neighbors,
  output,
  linkDistance: 0.35,
  minimumClusterSize: 4
}));
```

Build `neighbors` with `GPUPointCloudNeighborhoods` on `scene.positions`. Its query radius bounds
which links are available. `GPUSplatOverlap` can supply a reusable coefficient for each listed
slot. After checking convergence and candidate loss, pass the cluster labels to `GPUSplatSimplify`
as merge keys or to `GPUSplatAttributeRaster` as semantic IDs. The noise sentinel represents no
class.

{/* parameters: GPUSplatClustering generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatClustering` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatClustering`.

- Packer: `getGPUSplatClusteringParameterValues(settings?)`, writes `GPU_SPLAT_CLUSTERING_PARAMETER_LENGTH` (6) `float32` values.

Parameter-buffer settings packed by `getGPUSplatClusteringParameterValues`:

| Field | Type | Description |
|---|---|---|
| `linkDistance` (optional) | `number` | Inclusive center distance in scene units for absolute mode. Defaults to 1. |
| `linkSigma` (optional) | `number` | Inclusive distance in units of the sum of the two largest scales for scale-aware mode. Defaults to 1. |
| `minimumOverlap` (optional) | `number` | Inclusive minimum unweighted Bhattacharyya coefficient in [0, 1]. Defaults to 0.5. |
| `maximumColorDistance` (optional) | `number` | Inclusive maximum Euclidean RGB difference, ignoring alpha. Defaults to 0.1. |
| `maximumNormalAngleDegrees` (optional) | `number` | Inclusive angle between unoriented shortest axes in degrees, in [0, 90]. Defaults to 30. |
| `minimumClusterSize` (optional) | `number` | Minimum number of rows in a retained cluster. Defaults to 1. |

{/* /parameters */}

## Ray queries

### `GPUSplatRayGrid`

Build a reusable cell index for asking which Gaussian splats may contribute along a segment
in a local Cartesian scene. Each splat contributes to the cells touched by its support box.
Along axis `k` the box extends `supportSigma * sqrt(Sigma_kk)` on both sides of its centre,
where `Sigma = R diag(scale²) Rᵀ` uses the normalized scene quaternion. Support geometry uses
float32. Masked and invalid rows produce no pairs. Coordinates far from the origin can be
recentered with `GPUSplatTransform`.

| Prop | Meaning |
| --- | --- |
| `scene` | One packed view per scene column. Bindings and row count are compile-time. Contents are per-frame. |
| `dimensions` | Compile-time cell counts `[nx, ny, nz]`. |
| `parameters` | Eight float32 words from `getGPUSplatRayGridParameterValues`. Write new origin, cell size or support sigma into the view between submissions. The packer defaults support sigma to 3.33. |
| `output` | `GPUSplatRayGridOutput` with caller-owned, compile-time bindings and lengths. Use a separate buffer for each output and status scalar, disjoint from all input buffers. |
| `maximumRowCells` | Compile-time maximum cells per clipped support box, from 0 to 65536. Defaults to 4096. An oversized row is excluded in full. |
| `spatialContext` | Optional compile-time local Cartesian context with native distance. |
| `id` | Optional compile-time graph command ID prefix. Defaults to `gpu-splat-ray-grid`. |

| Output | Meaning |
| --- | --- |
| `cellOffsets` | `nx * ny * nz + 1` packed uint32 words. Cell `x + nx * (y + ny * z)` has the half-open span between its offset and the next offset. The last offset equals `count`. |
| `sceneRows` | Packed `uint32`, one value per candidate slot, indexing scene rows. Rows ascend within each cell. Its length is capacity. The prefix of length `count` is live. |
| `status.count` | Pairs written. |
| `status.requiredCount` | Pairs after row filtering and before final truncation. Saturates at 4,294,967,295. Candidate loss can make this a lower bound on the full grid. |
| `status.overflow` | One if final pair capacity clipped the result. Retained pairs are chosen first by scene row and then by ascending cell index. |
| `status.candidateOverflow` | Required. One if row capacity or unrepresentable box geometry dropped an entire box, or if the parameter words were unusable. |
| `status.invalidCount` | Optional exact count of invalid unmasked scene rows. |
| `status.unresolvedCount` | Optional exact count of valid unmasked rows whose boxes were omitted by the per-row cap or numeric range. |
| `status.complete` | Optional certificate. One if settings are usable and the CSR carries all in-grid support boxes from valid unmasked rows. |

Each status is a one-row packed uint32 view and is rewritten on every submission.
`GPUSplatRayGridPort` also accepts externally supplied lists with optional diagnostics omitted,
including `candidateOverflow`. A supplied `complete = 0` indicates an incomplete grid, and an
omitted `complete` provides no certificate. The grid builder accepts
up to 8192 cells per axis, 33,554,431 cells in total, 8,388,608 scene rows, and 33,554,432
pairs. All packed data and scratch bindings must also fit the device. An empty scene and zero
pair capacity are valid shapes.

Raycast, LiDAR, sky-view factor, and solar exposure accept at most `2,097,152` allocated scene
rows through their shared walker (`GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS`), including masked rows.
The standalone builder accepts up to `8,388,608` rows. Use
`validateSplatRayGridQueryCompatibility(rowCount, id?)` to check the query row limit before
allocating scene buffers or constructing a grid. Each query still checks its batch shape and device
limits.

```ts
import {GPUSplatRayGrid, getGPUSplatRayGridParameterValues} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUSplatScene} from '@luma-contributors/analysis/splat-analysis';

declare const graph: GPUCommandGraph;
declare const scene: GPUSplatScene;
declare const parameterBuffer: import('@luma-contributors/analysis/analysis-core').GPUParameterBuffer<'float32'>;
declare const parameters: GraphDataView<'float32'>;
declare const cellOffsets: GraphDataView<'uint32'>;
declare const sceneRows: GraphDataView<'uint32'>;
declare const count: GraphDataView<'uint32'>;
declare const requiredCount: GraphDataView<'uint32'>;
declare const overflow: GraphDataView<'uint32'>;
declare const candidateOverflow: GraphDataView<'uint32'>;

// scene contains packed views on graph. parameterBuffer backs parameters,
// an eight-word float32 view at byte offset zero.
parameterBuffer.write(getGPUSplatRayGridParameterValues({origin: [0, 0, 0], cellSize: 2}));
const rayGrid = new GPUSplatRayGrid({
  scene,
  dimensions: [64, 64, 32],
  parameters,
  output: {
    cellOffsets, // 131073 uint32 words
    sceneRows,   // caller-chosen uint32 pair capacity
    status: {count, requiredCount, overflow, candidateOverflow}
  }
});
graph.add(rayGrid);
```

Pass `rayGrid.port` and the same scene to `GPUSplatRaycast`, `GPUSplatSimulateLiDAR`,
`GPUSplatSkyViewFactor`, or `GPUSplatSolarExposure`. The ray consumer evaluates intersections
and opacity. Pass resulting raster or point data from the chosen ray product to subsequent
analysis stages as needed.

{/* parameters: GPUSplatRayGrid generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatRayGrid` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatRayGrid`.

- Packer: `getGPUSplatRayGridParameterValues(settings, id?)`, writes `GPU_SPLAT_RAY_GRID_PARAMETER_LENGTH` (8) `float32` values.
  - `id` (`string`): Contributor ID for validation messages.

Parameter-buffer settings packed by `getGPUSplatRayGridParameterValues`:

| Field | Type | Description |
|---|---|---|
| `origin` | `readonly [number, number, number]` | Scene position of the minimum corner of cell `(0, 0, 0)`. |
| `cellSize` | `number` | Positive cell edge length in scene units. |
| `supportSigma` (optional) | `number` | Support of each splat in standard deviations. Defaults to `GPU_SPLAT_RAY_DEFAULT_SUPPORT_SIGMA`. |

{/* /parameters */}

### `GPUSplatRaycast`

Read an arbitrary segment through a 3D Gaussian scene. A ray response is `min(0.99, opacity ×
exp(−m²/2))` at the maximum of the Gaussian on the ray, where `m²` is its squared Mahalanobis
distance. Transparency multiplies the complements of eligible responses. Ordered surface estimates
composite nearest first with weight `T × alpha`, stop below `T = 1e-4`, and require final
ordered opacity at least `minimumOpacity`. All distances and integrals use the scene's length unit.

| Prop | Meaning |
| --- | --- |
| `scene`, `rayGrid` | Packed local Cartesian Gaussian properties and CSR cell lists of the same rows. Update the grid if scene geometry or masks change. The readable grid port accepts optional `candidateOverflow`, `unresolvedCount`, `complete`, and diagnostic `invalidCount` scalars. Unsupported bounded-result status fields are rejected at construction. |
| `rayForm` | Compile-time `'origin-direction'` (default) or `'segment-endpoints'`. |
| `origins` | Required packed float32×3 origins in scene units for both forms. |
| `directions`, `segments` | In origin-direction form, supply packed float32×3 directions. The kernel normalizes each vector. Optional packed float32×2 segments give inclusive distance bounds per ray. |
| `targets` | In segment-endpoints form, supply packed float32×3 targets in scene units and omit directions and distance segments. |
| `parameters` | Float32 buffer from `getGPUSplatRaycastParameterValues`. Words are `minimumAlpha`, `minimumOpacity`, `firstSurfaceOpacity`, `tMin`, and `tMax`. |
| Literal settings | Used when no parameter view is supplied. Alpha and opacity thresholds default to `1/255`, first-surface threshold to 0.5, and the distance interval to zero through the largest finite float32. Segment views override default bounds. |
| `hitMode` | Compile-time `'expected'` (default), `'median'`, `'first-surface'`, or `'maximum-weight'`. Median is the first response reaching 50% accumulated opacity. |
| `maximumRayCells`, `maximumCellSplats`, `maximumCellResponses` | Compile-time budgets. A ray requesting both response and density searches has a separate cell budget for each. Defaults are 1024, 256, and 32. Maxima are 24,576, 4,096, and 128. |
| `spatialContext`, `id` | Planar native scene coordinates and optional graph ID prefix. |
| `output` | Supply at least one result or aggregate status view. Inputs and outputs use disjoint buffers. |

| Output | Meaning |
| --- | --- |
| `transmittances`, `opacities` | Float32 `T` and `1 − T` over the walked segment, including responses after ordered hit compositing has stopped. |
| `hitDistances`, `hitPositions` | Float32 distance and float32×3 point. A missing hit uses NaN. |
| `hitRows`, `hitNormals` | Uint32 scene row and float32×3 shortest axis facing the ray origin. Expected mode uses the maximum-weight row. Missing hits use `0xffffffff` and NaNs. |
| `densityIntegrals` | Float32 Gaussian line integral over the original segment for rows discovered along the full line through the grid and within Mahalanobis support. Includes neither alpha clamping nor alpha thresholding. |
| `rowStatus` | Per-ray bits. Invalid ray 1, missed grid 2, missing ordered hit 4 (with no hit columns, the full segment has no positive response or falls short of the selected opacity criterion), truncated 8, identical finite endpoints 16. The values are available as `GPU_SPLAT_RAYCAST_STATUS`. |
| `status.candidateOverflow` | One if grid `overflow`, `candidateOverflow`, or `unresolvedCount` is nonzero, a supplied grid `complete` is zero, or any ray loses candidates. The scalar is rewritten on every submission, including an empty batch. If neither loss output is supplied, truncated rays publish missing values. |

The batch and scene each accept up to 2,097,152 rows. Individual axes may contain up to 8,192
cells and the grid may contain up to 33,554,432 cells under the port's shape limit. CSR and
scratch views must fit the device's aligned storage-binding limit. Rebase distant coordinates with
`GPUSplatTransform`. Subnormal cell sizes or splat scales and unresolved numerical work beyond the
traversal or density range produce truncation evidence. The upper grid face excludes parallel
rays.

For an orthographic frame with zero low pass, each row eligible in both walks has the same alpha.
A frame evaluates alpha throughout each tile where the row is listed, and the ray tests its
Mahalanobis support at the response. The frame sorts by centre depth and the ray sorts by peak
distance. Compare eligibility and ordering before expecting equal raycast and frame depth
products.

```ts
import {GPUSplatRaycast} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUSplatRayGrid, GPUSplatScene} from '@luma-contributors/analysis/splat-analysis';

declare const graph: GPUCommandGraph;
declare const scene: GPUSplatScene;
declare const grid: GPUSplatRayGrid;
declare const origins: GraphDataView<'float32x3'>;
declare const targets: GraphDataView<'float32x3'>;
declare const transmittances: GraphDataView<'float32'>;
declare const candidateOverflow: GraphDataView<'uint32'>;

graph.add(new GPUSplatRaycast({
  scene,
  rayGrid: grid.port,
  rayForm: 'segment-endpoints',
  origins,
  targets,
  output: {transmittances, status: {candidateOverflow}}
}));
```

Add the `GPUSplatRayGrid` producer to the graph before raycast. Use endpoint queries for
point-to-point visibility or direction batches to sample the scene on a ray lattice. Consumers can
map hit positions to point-cloud inputs after filtering missing hits, or supply distances and
status-derived validity to raster and terrain workflows when the ray batch follows a compatible
grid. LiDAR, sky-view and solar products share the underlying walker.

{/* parameters: GPUSplatRaycast generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatRaycast` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatRaycast`.

- Packer: `getGPUSplatRaycastParameterValues(settings?)`, writes `GPU_SPLAT_RAYCAST_PARAMETER_LENGTH` (5) `float32` values.

Parameter-buffer settings packed by `getGPUSplatRaycastParameterValues`:

| Field | Type | Description |
|---|---|---|
| `minimumAlpha` (optional) | `number` | Smallest accepted response alpha in [0, 1]. Defaults to 1 / 255. |
| `minimumOpacity` (optional) | `number` | Smallest opacity needed for a hit, in [0, 1]. Defaults to 1 / 255. |
| `firstSurfaceOpacity` (optional) | `number` | First-surface accumulated opacity threshold in [0, 1]. Defaults to 0.5. |
| `tMin` (optional) | `number` | Inclusive minimum distance in scene units. Defaults to zero. Used without a segment view. |
| `tMax` (optional) | `number` | Inclusive maximum distance. Defaults to the largest finite float32. Used without a segment view. |

{/* /parameters */}

### `GPUSplatDepthCamera`

Measure one radial range and acute incidence angle per caller-defined ray in a local Cartesian
scene. Use the same directions and pixel order as an origin-direction `GPUSplatRaycast`. Its
`first-surface` mode selects a hit when accumulated opacity reaches the configured threshold.
Other selected-hit modes also work when their distance and normal describe the same hit. Set the
raycast segment to the interval that should participate in hit selection. Camera clipping only
checks the selected hit and the measured range.

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSplatDepthCamera, GPUSplatRaycast, getGPUSplatDepthCameraParameterValues,
  type GPUSplatDepthCameraOutput, type GPUSplatDepthCameraRaycast, type GPUSplatRaycastProps
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';

declare const graph: GPUCommandGraph;
declare const rayInputs: Pick<GPUSplatRaycastProps, 'scene' | 'rayGrid' | 'origins'>;
declare const directions: GraphDataView<'float32x3'>;
declare const raycast: GPUSplatDepthCameraRaycast;
declare const output: GPUSplatDepthCameraOutput;

const values = getGPUSplatDepthCameraParameterValues({maximumRange: 50, seed: 42});
const settings = new GPUParameterBuffer(graph.device, {
  id: 'camera-settings', format: 'uint32', length: values.length, values
});
graph.add(new GPUSplatRaycast({
  ...rayInputs, directions, hitMode: 'first-surface', tMax: 50, output: raycast
}));
graph.add(new GPUSplatDepthCamera({
  directions, raycast, parameters: settings.importToGraph(graph), output
}));
```

| Prop | Contract |
| --- | --- |
| `cameraForward` | Optional one-row `float32x3` scene-space direction along camera +Z. Supply with `output.axialDepth`. Ray origins must share the camera origin’s axial coordinate. |
| `directions`, `raycast` | One packed `float32x3` direction per ray, with the same batch's `hitDistances`, `hitNormals`, `rowStatus` and one-row `status.candidateOverflow`. The adapter reads these buffers without modifying them. |
| `parameters` | Exactly seven packed `uint32` words. The seed uses its full 32 bits and the other words carry float32 encodings. Rewrite the settings to change clipping or noise between submissions. |
| `output` | Packed `float32` range and incidence in radians, plus one `uint32` validity word per ray. The two status destinations each contain one `uint32`. Use writable views that do not overlap each other or the inputs. |
| `spatialContext`, `id` | Optional local planar Cartesian context in native linear units and graph node ID prefix. |

Incidence uses the selected Gaussian's shortest axis. The splat normalizer supports finite, nonzero
directions and normals, including vectors with both normal and subnormal float32 components. The
closed range interval lies within approximately `[0.0001, 10,000,000]` in scene units. The far bound
must exceed the near bound after float32 encoding.

The Gaussian error has standard deviation `rangeSigmaIntercept + rangeSigmaSlope * cleanRange`.
Dropout probability is `incidenceDropout * (1 - cos(incidenceAngle))`. A positive `rangeResolution`
rounds to the nearest bin with half ties up. Positive resolution ranges from the float32
representation of `0.000001` to `10,000,000` scene units. `rangeSigmaIntercept` ranges from zero to
`10,000,000`. The same device, seed, pixel order and hit data reproduce the measurement. Noise,
dropout and quantization default to disabled, so accepted clean ranges pass through bit-for-bit.

Quantization applies after any Gaussian error and uses the represented float32 resolution.
The camera rounds the exact product of the selected bin index and that resolution to the
nearest float32 value, with ties to even. The encoded range is subject to inclusive clipping.

The optional `output.axialDepth` stores camera-axis Z, computed by multiplying measured radial
range by the cosine between each ray and camera +Z. For a world-to-camera extrinsic, the forward
direction is the third row's rotation vector. Axial depth uses its own buffer and writes NaN for
nonforward or unavailable returns. With camera-consistent rays, this band can feed calibrated
raster contributors. Use `getGPUSplatPerspectiveCameraCalibration` to pack a splat pinhole as
integer-centered row-major intrinsics and world-to-camera extrinsics. Use
`getGPUSplatPerspectiveCameraFromCalibration` for the reverse conversion with zero skew.

Validity is zero and range and incidence are NaN for misses, clipped ranges, rejected vectors,
truncated rays or simulated dropouts. `status.candidateOverflow` is one when the raycast reports
any candidate loss. `status.complete` is one when the settings are usable and candidate loss is
zero. Resolved rays can still yield valid measurements in a batch with candidate loss.
A subnormal `rangeResolution` written directly to the parameter buffer invalidates every
return and clears `status.complete`.

Each batch supports 0 through 2,097,152 rays in single packed views. The measurement and status
passes use eight and four storage bindings, respectively. The optional axial projection adds a
four-binding pass. Empty batches run the status pass only.
The adapter performs no traversal, scratch allocation or readback. `GPUSplatDepthCameraOperation`
accepts the same inputs by name in a mixed graph and uses `rayCount` to size the measurement columns.
The terrain camera supplies the single-return measurement equations. Real scanner calibration
remains open. `GPULidarNoiseModel` supports footprints, grouped returns and intensity when supplied
with the corresponding clean query inputs.

{/* lens:GPUSplatDepthCamera */}

Computation lens coverage is pending (GN-SENS-01).

{/* parameters: GPUSplatDepthCamera generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatDepthCamera` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatDepthCamera`.

- Packer: `getGPUSplatDepthCameraParameterValues(settings?)`, writes `GPU_SPLAT_DEPTH_CAMERA_PARAMETER_LENGTH` (7) `uint32` values.

Parameter-buffer settings packed by `getGPUSplatDepthCameraParameterValues`:

| Field | Type | Description |
|---|---|---|
| `minimumRange` (optional) | `number` | Inclusive near range. Defaults to approximately 0.0001. |
| `maximumRange` (optional) | `number` | Inclusive far range. Defaults to 10,000,000 and must exceed minimumRange. |
| `rangeSigmaIntercept` (optional) | `number` | Gaussian range standard deviation at range zero. Defaults to zero. |
| `rangeSigmaSlope` (optional) | `number` | Standard deviation added per unit of clean range, in [0, 1]. Defaults to zero. |
| `rangeResolution` (optional) | `number` | Round to the nearest multiple with half ties up. Zero disables rounding and is the default. |
| `incidenceDropout` (optional) | `number` | Dropout probability at grazing incidence, in [0, 1]. Defaults to zero. |
| `seed` (optional) | `number` | Full uint32 Philox seed. Defaults to zero. |

{/* /parameters */}

### `GPUSplatSimulateLiDAR`

Sample a Gaussian scene from a synthetic LiDAR pose. Each beam walks the scene's support grid and
composites splat responses by increasing peak distance. The first return marks the first positive
response at which accumulated opacity reaches `firstSurfaceOpacity`, evaluated from the walk's
two-word transparency. The last return marks the final response at or above the minimum blending
weight. The last-return and layer cutoffs compare both words of the blending weight. Points
retain their original beam index, including misses.

| Props | Meaning |
| --- | --- |
| `scene`, `rayGrid` | Packed Gaussian columns and the matching `GPUSplatRayGrid.port`. Update the grid when scene support changes. The readable port supports optional `candidateOverflow`, `unresolvedCount`, `complete`, and diagnostic `invalidCount` scalars. Unsupported bounded-result status fields are rejected at construction. |
| `pattern` | `spinning` uses `channelCount` and `azimuthStepCount`. `raster` uses `width` and `height`. `directions` uses a packed float32x3 `directions` view in the sensor frame. The shader preserves the supplied vector ratios before applying the pose and normalizes in the shared walk. |
| `parameters` | Float32 view packed by `getGPUSplatSimulateLiDARParameterValues`. It contains the rigid pose, angles, inclusive gate, `firstSurfaceOpacity` and other selection thresholds, optional falloff and noise settings. Rewrite this view to change frame settings without rebuilding. |
| `noise` | Compile-time switch enabling independent Gaussian range errors for first and last returns and a shared Bernoulli dropout. Defaults to false. |
| `maximumRayCells`, `maximumCellSplats`, `maximumCellResponses` | Walk bounds, defaulting to 1024, 256 and 32. |
| `spatialContext`, `id` | Optional local Cartesian context with native distance and node ID prefix. |
| `output` | Caller-owned destinations. Each output uses a separate buffer disjoint from every input. The status map accepts `firstReturnCount` and `candidateOverflow`. |

| Output | Meaning |
| --- | --- |
| `ranges`, `positions` | Float32 geometric or measured first range and float32x3 scene position. Missing values are NaN. |
| `intensities` | Float32 proxy `opacity * abs(dot(beamDirection, shortestAxis))`, with optional inverse-square falloff normalized at the reference range. Missing values are NaN. The proxy has no radiometric calibration. |
| `returnCounts` | Uint32 number of separated eligible response layers, capped at 255. Invalid rays and dropped beams report zero. |
| `validity` | Uint32 first-return flag, one for a finite returned point inside the range gate. |
| `lastRanges`, `lastPositions` | Optional last range and point. Each is NaN where the last response is absent, dropped or outside the gate. |
| `sourceRows`, `lastSourceRows` | Optional uint32 scene-row indices for first and last returns, with `0xffffffff` for an absent or dropped return. Use them to join to source splat attributes. |
| `status.firstReturnCount` | One uint32 tally of valid first returns across the full beam array, or zero for a zero-beam scan. Use the per-beam validity to locate those returns. |
| `status.candidateOverflow` | One uint32 flag. Set when grid `overflow`, supplied `candidateOverflow`, or supplied `unresolvedCount` is nonzero, a supplied `complete` is zero, or the walk detects candidate loss, an inconclusive layer gap, or an inconclusive generated single-distance gate. Omitted optional words add no loss evidence. Both output status words are rewritten on every run, including zero-beam scans. |

The scanner accepts up to 2,097,152 beams and scene rows. Call
`validateSplatRayGridQueryCompatibility(scene.positions.length)` to check the allocated scene
length before building a grid for LiDAR. The walk accepts up to 24,576 cell visits per beam, 4,096
candidates inspected per cell and 128 responses retained per cell. The readable grid port supports
up to 8,192 cells per axis and 33,554,432 cells overall. Bound packed views and scratch must fit
the device's binding limits. Geometry and reported positions use float32 in a local Cartesian
scene.

The pose maps sensor x forward, y left and z up into scene coordinates. Spinning beam index is
`azimuthStep * channelCount + channel`. Raster index is `row * width + column`. Use
`getGPUSplatLiDARRayCount` to size destination views and `getSplatLiDARRayOnCPU` to associate
observations with float64 beam geometry. The public settings and layout types are
`GPUSplatLiDARSettings`, `GPUSplatLiDARPatternProps`, `SplatLiDARRaySettings`, and
`SplatLiDARRay`.

`firstSurfaceOpacity` defaults to `GPU_SPLAT_DEFAULT_FIRST_SURFACE_OPACITY` (0.5), as in
first-surface Raycast. LiDAR uses the crossing itself as the opacity condition for an observation.
Raycast also applies a separate `minimumOpacity` gate that defaults to 1 / 255.

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSplatSimulateLiDAR,
  getGPUSplatSimulateLiDARParameterValues,
  GPU_SPLAT_SIMULATE_LIDAR_PARAMETER_LENGTH
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/api';
import type {GPUSplatRayGrid, GPUSplatScene} from '@luma-contributors/analysis/splat-analysis';

type Output = import('@luma-contributors/analysis/splat-analysis').GPUSplatSimulateLiDARProps['output'];
declare const graph: GPUCommandGraph;
declare const scene: GPUSplatScene;
declare const rayGrid: GPUSplatRayGrid;
declare const output: Output;

// scene, rayGrid, graph and separate writable outputs for 512 beams are already allocated.
const parameters = new GPUParameterBuffer(graph.device, {
  id: 'scanner-parameters',
  format: 'float32',
  length: GPU_SPLAT_SIMULATE_LIDAR_PARAMETER_LENGTH,
  values: getGPUSplatSimulateLiDARParameterValues({
    pattern: 'spinning',
    sensorToSceneMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 2, 1],
    minimumElevationDegrees: -30,
    maximumElevationDegrees: 10,
    azimuthStartDegrees: 0,
    azimuthEndDegrees: 360,
    minimumRange: 0.2,
    maximumRange: 80
  })
});
graph.add(new GPUSplatSimulateLiDAR({
  pattern: 'spinning',
  channelCount: 4,
  azimuthStepCount: 128,
  scene,
  rayGrid: rayGrid.port,
  parameters: parameters.importToGraph(graph),
  output
}));
```

Submit the graph, and destroy the application-owned parameter buffer when the graph is retired.
`GPUPointCloudNeighborhoods` accepts the packed scene positions and marks nonfinite queries
invalid. The positions can feed `GPUPointCloudSurfaces`, and its minimum surface and coverage can
feed `GPUPointCloudGround` with classifications. Use the validity column to select measured points
when compacting or exporting the scan.

{/* parameters: GPUSplatSimulateLiDAR generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatSimulateLiDAR` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatSimulateLiDAR`.

- Packer: `getGPUSplatSimulateLiDARParameterValues(settings)`, writes `GPU_SPLAT_SIMULATE_LIDAR_PARAMETER_LENGTH` (33) `float32` values.
- Packer: `getGPUSplatSimulateLiDARParameterValues(settings)`, writes `GPU_SPLAT_SIMULATE_LIDAR_PARAMETER_LENGTH` (33) `float32` values.
- Packer: `getGPUSplatSimulateLiDARParameterValues(settings)`, writes `GPU_SPLAT_SIMULATE_LIDAR_PARAMETER_LENGTH` (33) `float32` values.

Parameter-buffer settings packed by `getGPUSplatSimulateLiDARParameterValues(settings)` for `{ sensorToSceneMatrix: readonly number[]; minimumRange?: number | undefined; maximumRange?: number | undefined; minimumAlpha?: number | undefined; firstSurfaceOpacity?: number | undefined; lastReturnMinimumWeight?: number | undefined; layerGap?: number | undefined; layerMinimumWeight?: number | undefined; rangeFalloff?: boolean | undefined; referenceRange?: number | undefined; rangeNoiseStandardDeviation?: number | undefined; dropoutProbability?: number | undefined; seed?: number | undefined; } & { pattern: "spinning"; minimumElevationDegrees: number; maximumElevationDegrees: number; azimuthStartDegrees: number; azimuthEndDegrees: number; }`:

| Field | Type | Description |
|---|---|---|
| `sensorToSceneMatrix` | `readonly number[]` | Column-major rigid 4x4 transform from sensor (x forward, y left, z up) to scene. |
| `minimumRange` (optional) | `number` | Inclusive lower geometric and reported range, in scene units. Defaults to zero. |
| `maximumRange` (optional) | `number` | Inclusive upper geometric and reported range. Defaults to the largest finite float32. |
| `minimumAlpha` (optional) | `number` | Minimum contributing response alpha in [0, 1]. Defaults to 1 / 255. |
| `firstSurfaceOpacity` (optional) | `number` | First return's accumulated opacity threshold in [0, 1]. Defaults to 0.5. |
| `lastReturnMinimumWeight` (optional) | `number` | Minimum blending weight for the last return in [0, 1]. Defaults to 1 / 255. |
| `layerGap` (optional) | `number` | A strictly larger gap between consecutive eligible peaks starts a layer. Defaults to 0.25. |
| `layerMinimumWeight` (optional) | `number` | Minimum blending weight for counting layers in [0, 1]. Defaults to 1 / 255. |
| `rangeFalloff` (optional) | `boolean` | Enables squared inverse-distance scaling of intensity. Defaults to false. |
| `referenceRange` (optional) | `number` | Positive normal float32 distance where falloff is one. Defaults to one scene unit. |
| `rangeNoiseStandardDeviation` (optional) | `number` | Nonnegative Gaussian range noise standard deviation. Defaults to zero. |
| `dropoutProbability` (optional) | `number` | Independent per-beam dropout probability in [0, 1]. Defaults to zero. |
| `seed` (optional) | `number` | Unsigned 32-bit Philox seed. Defaults to zero. |
| `pattern` | `'spinning'` | Rotating scanner. |
| `minimumElevationDegrees` | `number` | Elevation in [-90, 90] of channel zero, including a one-channel scan. |
| `maximumElevationDegrees` | `number` | Elevation in [-90, 90] of the last channel for scans with at least two channels. |
| `azimuthStartDegrees` | `number` | Azimuth at step zero, in degrees from +x toward +y. |
| `azimuthEndDegrees` | `number` | Exclusive azimuth endpoint. The interval must span more than zero and at most 360 degrees. |

Parameter-buffer settings packed by `getGPUSplatSimulateLiDARParameterValues(settings)` for `{ sensorToSceneMatrix: readonly number[]; minimumRange?: number | undefined; maximumRange?: number | undefined; minimumAlpha?: number | undefined; firstSurfaceOpacity?: number | undefined; lastReturnMinimumWeight?: number | undefined; layerGap?: number | undefined; layerMinimumWeight?: number | undefined; rangeFalloff?: boolean | undefined; referenceRange?: number | undefined; rangeNoiseStandardDeviation?: number | undefined; dropoutProbability?: number | undefined; seed?: number | undefined; } & { pattern: "raster"; horizontalFieldOfViewDegrees: number; verticalFieldOfViewDegrees: number; }`:

| Field | Type | Description |
|---|---|---|
| `sensorToSceneMatrix` | `readonly number[]` | Column-major rigid 4x4 transform from sensor (x forward, y left, z up) to scene. |
| `minimumRange` (optional) | `number` | Inclusive lower geometric and reported range, in scene units. Defaults to zero. |
| `maximumRange` (optional) | `number` | Inclusive upper geometric and reported range. Defaults to the largest finite float32. |
| `minimumAlpha` (optional) | `number` | Minimum contributing response alpha in [0, 1]. Defaults to 1 / 255. |
| `firstSurfaceOpacity` (optional) | `number` | First return's accumulated opacity threshold in [0, 1]. Defaults to 0.5. |
| `lastReturnMinimumWeight` (optional) | `number` | Minimum blending weight for the last return in [0, 1]. Defaults to 1 / 255. |
| `layerGap` (optional) | `number` | A strictly larger gap between consecutive eligible peaks starts a layer. Defaults to 0.25. |
| `layerMinimumWeight` (optional) | `number` | Minimum blending weight for counting layers in [0, 1]. Defaults to 1 / 255. |
| `rangeFalloff` (optional) | `boolean` | Enables squared inverse-distance scaling of intensity. Defaults to false. |
| `referenceRange` (optional) | `number` | Positive normal float32 distance where falloff is one. Defaults to one scene unit. |
| `rangeNoiseStandardDeviation` (optional) | `number` | Nonnegative Gaussian range noise standard deviation. Defaults to zero. |
| `dropoutProbability` (optional) | `number` | Independent per-beam dropout probability in [0, 1]. Defaults to zero. |
| `seed` (optional) | `number` | Unsigned 32-bit Philox seed. Defaults to zero. |
| `pattern` | `'raster'` | Pinhole scanner. |
| `horizontalFieldOfViewDegrees` | `number` | Full horizontal field of view in degrees, in (0, 180). |
| `verticalFieldOfViewDegrees` | `number` | Full vertical field of view in degrees, in (0, 180). |

Parameter-buffer settings packed by `getGPUSplatSimulateLiDARParameterValues(settings)` for `{ sensorToSceneMatrix: readonly number[]; minimumRange?: number | undefined; maximumRange?: number | undefined; minimumAlpha?: number | undefined; firstSurfaceOpacity?: number | undefined; lastReturnMinimumWeight?: number | undefined; layerGap?: number | undefined; layerMinimumWeight?: number | undefined; rangeFalloff?: boolean | undefined; referenceRange?: number | undefined; rangeNoiseStandardDeviation?: number | undefined; dropoutProbability?: number | undefined; seed?: number | undefined; } & { pattern: "directions"; }`:

| Field | Type | Description |
|---|---|---|
| `sensorToSceneMatrix` | `readonly number[]` | Column-major rigid 4x4 transform from sensor (x forward, y left, z up) to scene. |
| `minimumRange` (optional) | `number` | Inclusive lower geometric and reported range, in scene units. Defaults to zero. |
| `maximumRange` (optional) | `number` | Inclusive upper geometric and reported range. Defaults to the largest finite float32. |
| `minimumAlpha` (optional) | `number` | Minimum contributing response alpha in [0, 1]. Defaults to 1 / 255. |
| `firstSurfaceOpacity` (optional) | `number` | First return's accumulated opacity threshold in [0, 1]. Defaults to 0.5. |
| `lastReturnMinimumWeight` (optional) | `number` | Minimum blending weight for the last return in [0, 1]. Defaults to 1 / 255. |
| `layerGap` (optional) | `number` | A strictly larger gap between consecutive eligible peaks starts a layer. Defaults to 0.25. |
| `layerMinimumWeight` (optional) | `number` | Minimum blending weight for counting layers in [0, 1]. Defaults to 1 / 255. |
| `rangeFalloff` (optional) | `boolean` | Enables squared inverse-distance scaling of intensity. Defaults to false. |
| `referenceRange` (optional) | `number` | Positive normal float32 distance where falloff is one. Defaults to one scene unit. |
| `rangeNoiseStandardDeviation` (optional) | `number` | Nonnegative Gaussian range noise standard deviation. Defaults to zero. |
| `dropoutProbability` (optional) | `number` | Independent per-beam dropout probability in [0, 1]. Defaults to zero. |
| `seed` (optional) | `number` | Unsigned 32-bit Philox seed. Defaults to zero. |
| `pattern` | `'directions'` | Caller-supplied directions; no numeric pattern controls. |

{/* /parameters */}

### `GPUSplatSkyViewFactor`

Estimate how much sky is visible at street, canopy or roof height in a local Gaussian scene. The
float32 result uses the product of `1 − alpha` along each ray, where alpha is the eligible
splat's capped maximum response. Uniform weighting estimates the visible solid angle divided
by `2π`. Cosine weighting estimates `∫ T max(0, n · d) dω / π` over the scene's upper
hemisphere. A clear horizontal surface has a sky-view factor of 1. A clear vertical surface
has a cosine-weighted factor of 0.5.

| Prop | Meaning |
| --- | --- |
| `scene`, `rayGrid` | Packed Gaussian columns and the matching `GPUSplatRayGrid.port`. Update the grid when its geometry or mask inputs change. Optional grid status views are read on every submission. |
| `targets`, `normals` | Packed float32×3 positions and optional surface normals. Supplied normals must be finite and nonzero. Normals default to +z. |
| `directionCount` | Compile-time hemisphere sample count from 1 through 8192. `getSplatSkyDirectionOnCPU(count, index)` returns the matching float64 unit direction. |
| `weighting` | Compile-time `'cosine'` by default, or `'uniform'` for a solid-angle fraction. |
| `sectorCount` | Compile-time sector count from 1 through 32 when `output.openness` is supplied. Defaults to 8. |
| `parameters` | Packed float32 `[startOffset, maximumDistance, minimumAlpha]` from `getGPUSplatSkyViewFactorParameterValues`. Rewrite the view for replay. |
| `startOffset`, `maximumDistance`, `minimumAlpha` | Values staged into the same packed layout when `parameters` is omitted. Defaults are 0, 1000 scene units, and `1/255`, respectively. Maximum distance is measured from the shifted origin. The encoded endpoint must be finite and strictly greater than the encoded `startOffset`. A live interval that fails this check sets the invalid-target bit and clears validity. |
| `maximumRayCells`, `maximumCellSplats` | Compile-time walk budgets. Defaults are 1024 cells and 256 candidates per cell. |
| `spatialContext`, `id` | Optional planar native scene context and graph ID prefix. Coordinates are local with +z up. |
| `output` | Caller-owned views. Each uses its own buffer, separate from all inputs. |

| Output | Meaning |
| --- | --- |
| `skyViewFactors` | Float32 fraction in `[0, 1]` per target. Unusable targets contain NaN. |
| `openness` | Optional float32 mean transmittance per target and sector, in target-major order. The first sector starts at +x and azimuth increases toward +y. Empty sectors and unusable targets contain NaN. |
| `validity` | Uint32 per target. One marks a usable, complete sample. |
| `targetStatus` | Uint32 per target. Bit 1 marks invalid target data or ray settings, bit 2 marks a target outside the grid's half-open bounds, and bit 4 marks a truncated walk or grid loss. The lower faces are included. `GPU_SPLAT_SKY_VIEW_STATUS` names the bits. |
| `status.candidateOverflow` | One uint32 word. Set for walk truncation or grid loss, including on an empty target batch. Grid loss is nonzero `overflow`, `candidateOverflow`, or `unresolvedCount`, or a supplied `complete` value of zero. |
| `status.invalidCount` | One uint32 word. Counts invalid unmasked scene rows, using the grid's `invalidCount` when supplied. Target errors appear in `targetStatus`. |
| `status.approximation` | Optional one-row uint32 set to 1 on every run to identify finite hemisphere quadrature. |

The ray budget is 2,097,152 target–direction pairs over at most 2,097,152 allocated splat rows,
including masked rows. Use `validateSplatRayGridQueryCompatibility(scene.positions.length)`
before building a grid for sky-view queries. The standalone grid has a separate, larger scene cap.
A ray walks at most 24,576 cells and at most 4,096 candidates per cell. The grid permits at
most 8,192 cells along one axis and 33,554,432 cells in total. Storage bindings and dispatches
must fit the device. Use `GPUSplatTransform` to rebase distant coordinates before indexing.

```ts
import {GPUSplatSkyViewFactor} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUSplatRayGrid, GPUSplatScene} from '@luma-contributors/analysis/splat-analysis';

declare const graph: GPUCommandGraph;
declare const scene: GPUSplatScene;
declare const rayGrid: GPUSplatRayGrid;
declare const targets: GraphDataView<'float32x3'>;
declare const skyViewFactors: GraphDataView<'float32'>;
declare const validity: GraphDataView<'uint32'>;
declare const targetStatus: GraphDataView<'uint32'>;
declare const candidateOverflow: GraphDataView<'uint32'>;
declare const invalidCount: GraphDataView<'uint32'>;

graph.add(new GPUSplatSkyViewFactor({
  scene,
  rayGrid: rayGrid.port,
  targets,
  directionCount: 512,
  startOffset: 0.02,
  output: {
    skyViewFactors,
    validity,
    targetStatus,
    status: {candidateOverflow, invalidCount}
  }
}));
```

Build the grid with `GPUSplatRayGrid`. The same target positions and grid can feed
`GPUSplatSolarExposure` for direct sun. For targets laid out in raster-cell order, wrap the
factor and validity views in a `GPURasterBand` with the original grid metadata and pass it to
`GPURasterZonalStatistics`.

{/* parameters: GPUSplatSkyViewFactor generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatSkyViewFactor` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatSkyViewFactor`.

- Packer: `getGPUSplatSkyViewFactorParameterValues(settings?)`, writes `GPU_SPLAT_SKY_VIEW_FACTOR_PARAMETER_LENGTH` (3) `float32` values.

Parameter-buffer settings packed by `getGPUSplatSkyViewFactorParameterValues`:

| Field | Type | Description |
|---|---|---|
| `startOffset` (optional) | `number` | Shift the origin this far toward the sky sample to avoid self-occlusion. Defaults to 0. |
| `maximumDistance` (optional) | `number` | Trace this far from the shifted origin. Defaults to 1000. Positive finite normal float32. The encoded endpoint must be finite and strictly greater than the encoded startOffset. |
| `minimumAlpha` (optional) | `number` | Ignore Gaussian responses below this alpha in [0, 1]. Defaults to 1/255. |

{/* /parameters */}

### `GPUSplatSolarExposure`

Estimates how much scheduled direct sun reaches each position through a Gaussian scene. Float32
exposure is `sum(weight * incidence * T)`, where `T` is the product of response complements within
the intersection of the ray segment and the supplied grid. The target belongs to the grid when
each coordinate is at or above the lower bound and strictly below the upper bound. Incidence is
one for beam availability or the positive cosine against a surface normal. Cover the relevant
occluders with the grid for full-scene exposure. Weight hours to measure potential sunlight
duration, or weight irradiance times duration to measure potential direct radiant exposure.

| Prop | Meaning |
| --- | --- |
| `scene`, `rayGrid` | Matching packed Gaussian scene and `GPUSplatRayGrid.port`, including any supplied status views |
| `targets` | Packed float32x3 positions in local scene units |
| `normals` | Optional packed float32x3 normals with one row per target |
| `sunDirections`, `directionCount` | Packed float32x4 direction and weight rows and their fixed count. A zero-row schedule gives zero exposure at valid targets. Zero-weight rows are inactive |
| `incidence` | `'surface'` or `'none'`. Defaults to surface with normals and none otherwise. Explicit surface mode without normals uses +z |
| `parameters` | Optional four-word float32 view from `getGPUSplatSolarExposureParameterValues` |
| `startOffset`, `maximumDistance`, `minimumAlpha`, `sunlitThreshold` | Constructor settings uploaded when no parameter view is given. Defaults are 0, 1000, 1/255 and 0.5. The ray uses the interval `[startOffset, startOffset + maximumDistance]` from the target. Its end must be finite and greater than its start in float32 |
| `maximumRayCells`, `maximumCellSplats` | Optional walk caps. Defaults are 1024 and 256 |
| `output` | Caller-owned writable buffers for target columns and status scalars |
| `id`, `spatialContext` | Optional node ID prefix and planar native-metric context |

| Output | Meaning |
| --- | --- |
| `output.exposures` | Exposure per target |
| `output.unobstructedExposures` | Optional exposure if every ray had transmittance one. Divide exposure by this value when positive to obtain the shading factor |
| `output.sunlitWeights` | Optional sum of daylight weights at or above the inclusive threshold, evaluated using the two-word transmittance before rounding for exposure |
| `output.validity` | One for a complete target result within the supplied grid and zero otherwise |
| `output.targetStatus` | Bit 1 invalid target, normal, settings or nonfinite sum. Bit 2 target outside the half-open grid. Bit 4 incomplete candidates from the grid or walk. Invalid or out-of-grid targets have NaN float outputs. Truncated targets can retain partial values |
| `output.status.candidateOverflow` | One when any walk truncates, or when the grid reports a nonzero `overflow`, `candidateOverflow`, or `unresolvedCount`, or a supplied `complete` is zero. Absent optional views add no loss evidence. Grid loss is reported for empty schedules and zero targets |
| `output.status.invalidCount` | Count of unmasked scene rows that fail scene validity. Target errors appear in `output.targetStatus` |

The direction cap is 8192 per batch. The product of target count and direction count is at most
2097152. An empty schedule accepts at most 2097152 targets for validation. Each ray visits at most
24576 cells and checks at most 4096 entries per cell. Scene and grid bounds are 2097152 rows, 8192
cells per axis and 33554432 cells in total. Use
`validateSplatRayGridQueryCompatibility(scene.positions.length)` to check the allocated row count
before building the grid. Storage views and dispatches also obey device limits.

```ts
import {GPUSplatSolarExposure} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUSplatRayGrid, GPUSplatScene} from '@luma-contributors/analysis/splat-analysis';

declare const graph: GPUCommandGraph;
declare const scene: GPUSplatScene;
declare const rayGridBuilder: GPUSplatRayGrid;
declare const targets: GraphDataView<'float32x3'>;
declare const sunDirections: GraphDataView<'float32x4'>;
declare const exposures: GraphDataView<'float32'>;
declare const validity: GraphDataView<'uint32'>;
declare const targetStatus: GraphDataView<'uint32'>;
declare const candidateOverflow: GraphDataView<'uint32'>;
declare const invalidCount: GraphDataView<'uint32'>;

const solar = new GPUSplatSolarExposure({
  scene,
  rayGrid: rayGridBuilder.port,
  targets,
  sunDirections,
  directionCount: sunDirections.length,
  incidence: 'none',
  output: {exposures, validity, targetStatus, status: {candidateOverflow, invalidCount}}
});
graph.add(solar);
```

Generate the schedule with `getSplatSunDirections` from UTC instants and upload it as float32x4.
Its vectors are east, north, up. Rotate them into the local scene axes where needed, with scene +z
aligned to up. Reuse the graph by writing new directions and parameter bytes before submission.
For a daily result, sample a 24-hour interval. With `incidence: 'none'`, `exposures` measures
transmittance-weighted hours, and `sunlitWeights` counts the hours meeting the sunlit threshold.
During polar night the schedule has zero rows and valid targets report zero hours.
Consumers with grid-ordered targets can use the result and validity as a raster band for raster
zonal statistics.

{/* parameters: GPUSplatSolarExposure generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUSplatSolarExposure` parameters

Import from `@luma-contributors/analysis/splat-analysis`: `GPUSplatSolarExposure`.

- Packer: `getGPUSplatSolarExposureParameterValues(settings?)`, writes `GPU_SPLAT_SOLAR_EXPOSURE_PARAMETER_LENGTH` (4) `float32` values.

Parameter-buffer settings packed by `getGPUSplatSolarExposureParameterValues`:

| Field | Type | Description |
|---|---|---|
| `startOffset` (optional) | `number` | Nonnegative distance from the target to the ray start along the sun direction. Default zero. |
| `maximumDistance` (optional) | `number` | Positive finite ray length from the offset origin, in scene units. Default 1000. |
| `minimumAlpha` (optional) | `number` | Smallest contributing Gaussian response, in [0, 1]. Default 1 / 255. |
| `sunlitThreshold` (optional) | `number` | Inclusive transmittance threshold for sunlit weight, in [0, 1]. Default 0.5. |

{/* /parameters */}

## Worked compositions

The [Gaussian Splat Analysis Lab](https://github.com/visgl/luma-contributors/blob/master/examples/splat/analysis-lab/README.md) compares
thirteen lenses on the same synthetic scene. The lenses cover RGB, expected depth, median
depth, their difference, first-surface depth, normals, depth ambiguity, anisotropy,
unprojected points, elevation, a vertical section, viewshed, and simulated LiDAR.
With dependencies installed and the root Node version selected, run this from the checkout
root and open the printed address in a WebGPU-enabled Chromium browser.

```sh
node node_modules/vite/bin/vite.js examples/splat/analysis-lab \
  --config examples/splat/analysis-lab/vite.config.ts --configLoader runner --host localhost
```

Use `?scene=worked&lens=difference&split=0.46&size=161` to compare the three-splat
calculation with the GPU readback. The lab README lists every lens and its contributors.

### Resident scene-to-scenario

Start the Lab as shown above and open `/resident-scene-scenario/` relative to the Lab server
root. The report compares stored water and optical-axis camera depth from the same initial
wet state, with and without rain. Expand **Packed GPU readback** to see the transfer layout
and per-stage diagnostics.

The graph uses caller-owned views to hand off one splat frame to two digital surface models
(DSMs), two runoff branches, one virtual depth ray per branch, and an ensemble fold of the
valid observations. See [`GPUSplatFrame`](#gpusplatframe), [`GPUSplatToDSM`](#gpusplattodsm),
[`GPUTerrainSurfaceRunoff`](./gpu-terrain/terrain-processing.md#gputerrainsurfacerunoff),
[`GPUVirtualDepthCamera`](./gpu-terrain/operators.md#gpuvirtualdepthcamera), and
[`GPUScenarioEnsemble`](./analysis-core/fitting-kernels.md#gpuscenarioensemble).

The scene contains seven synthetic Gaussians in a local metric east/north/up frame. A single
tile covers a 3 × 2 terrain grid on 1 m centres. One opaque ground splat sits at each grid
centre. Both DSMs use the same nadir frame. A 0.75-opacity roof crosses the first-surface
threshold and leaves transmittance 0.25. The compositor caps the ground splat's alpha at
0.99, so its blending weight is 0.2475 and clears the last-surface selection threshold of
1/255. Last-surface selection estimates ground where the visible samples provide ground
support.

The two runoff branches share the ground band and use separate wet-state buffers. Each takes
one fixed 0.125 s step with closed outer boundaries and no infiltration. The rain branch uses
an illustrative rate of 0.5 m/s. The observation surface is the ground plus the greater of
roof rise and water depth. The 2.5D roof affects camera visibility only. Each scenario casts
one noiseless camera ray with a budget of up to four patches. The fold summarizes valid
depths using a 2⁻¹² m moment unit, rounding exact half units to even. The two scenarios are
deterministic. A captured scene and out-of-core tiling remain future work.

The example-local `runResidentSceneScenario(device, options?)` borrows a WebGPU device,
allocates the buffers, submits the graph once, maps the report, and releases the graph and its
buffers. Set `pairCapacity` to an integer from 1 through 7 (default 7) to restrict the frame's
splat–tile pairs. Set `maximumIterations` to an integer from 0 through 4 (default 4) to limit
traversal per camera ray. Frame candidate loss propagates to the DSM status. The terrain
handoff mask is cleared on the GPU if either DSM reports candidate loss or lacks a cell, or
if the frame reports invalid splats. An incomplete or invalid runoff cell produces no
observation surface. Unresolved camera samples are masked before the fold. A camera can
complete with a resolved miss, and a fold can complete with zero accepted observations.
`report.complete` is the host verdict based on the frame and DSM diagnostics, both runoff
completion flags, both camera completion and acceptance flags, and a completed fold with
two accepted observations.

#### Host transfer inventory

The terminal graph node copies 62 little-endian 32-bit words into one mappable `COPY_DST`
buffer. The single `readAsync` maps the 248-byte span after the analysis submission.
`report.transfer.words` lists the name, byte offset, and format of each word in copy order.
Browser error scopes provide separate validation diagnostics.

| Source | Words | Float32 fields | Uint32 fields |
| --- | ---: | --- | --- |
| Splat frame | 5 | — | `count`, `requiredCount`, `overflow`, `invalidCount`, `precisionCullCount` |
| Last- and first-surface DSM | 4 total | — | `validCount`, `candidateOverflow` for each surface |
| Runoff | 13 per scenario | `simulatedTime`, `lastTimeStep`, `massBalance.initialStorage`, `massBalance.rainIn`, `massBalance.infiltrationLoss`, `massBalance.outflow`, `massBalance.stored`, `massBalance.residual` | `complete`, `approximation`, `iterationCount`, `validity`, `cflExceeded` |
| Virtual camera | 8 per scenario | `depth`, `incidenceAngle` | `validity`, `complete`, `iterationCount`, `converged`, `iterationLimitReached`, `acceptedValidity` |
| Ensemble comparison | 11 | `minimum`, `maximum`, `mean`, `variance`, `standardDeviation` | `validCount`, `validity`, `iterationCount`, `iterationLimitReached`, `complete`, `approximation` |

Compact counts and convergence indicators reach the host only in the terminal report.
The graph uses bounded resident views, a fixed runoff step budget, bounded in-kernel camera
traversal, and a fixed scenario count. This path makes zero intermediate payload reads,
CPU-dependent compaction reads, or `GPUIterationBatch` convergence reads. The headless specs
instrument the native submission and map, and use separate test-only transfers to compare
intermediate buffer words against isolated stages with identical inputs.

### Depth, normals and dispersion from one frame

Reuse the same pixel grid and alpha cutoff. Here normals use the typed camera-z depth port
and differences of unprojected neighbours. The variance measures weighted depth dispersion
within each pixel and carries its own validity and ambiguity flags.

```ts
import {
  GPUSplatDepth, GPUSplatDepthVariance, GPUSplatNormals,
  type GPUSplatDepthOutput, type GPUSplatDepthVarianceOutput,
  type GPUSplatFrame, type GPUSplatNormalsOutput
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/api';

declare const graph: GPUCommandGraph;
declare const frame: GPUSplatFrame;
declare const depthOutput: GPUSplatDepthOutput & Required<Pick<GPUSplatDepthOutput, 'expected'>>;
declare const normalsOutput: GPUSplatNormalsOutput & Required<Pick<GPUSplatNormalsOutput, 'status'>>;
declare const varianceOutput: GPUSplatDepthVarianceOutput;

const depth = new GPUSplatDepth({frame: frame.port, output: depthOutput});
graph.add(frame);
graph.add(depth);
graph.add(new GPUSplatNormals({
  method: 'depth',
  space: 'scene',
  depthRaster: depth.port.expected,
  output: normalsOutput
}));
graph.add(new GPUSplatDepthVariance({frame: frame.port, output: varianceOutput}));
```

Use the covariance method when you need normals from the splat shapes themselves. To also
measure opacity, pass the same `frame.port` to `GPUSplatCoverage` with independent output
buffers. Depth variance publishes `status.ambiguousCount` independently of raster validity.

### Orthomosaic and DSM on one grid

Build the shared frame with `getSplatNadirCamera`. Use one `GPUSplatRasterGrid` for both
products and carry its north-up affine to every raster consumer. The colour product needs
the original scene's RGBA. The default DSM evaluates ray-maximum depth on the same scene.

```ts
import {
  GPUSplatOrthomosaic, GPUSplatToDSM,
  type GPUSplatFrame, type GPUSplatScene, type GPUSplatRasterGrid,
  type GPUSplatOrthomosaicOutput
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/api';

declare const graph: GPUCommandGraph;
declare const scene: GPUSplatScene;
declare const frame: GPUSplatFrame; // Built over splatGrid with getSplatNadirCamera.
declare const splatGrid: GPUSplatRasterGrid;
declare const mosaicOutput: GPUSplatOrthomosaicOutput;
type DSMOutput = import('@luma-contributors/analysis/splat-analysis').GPUSplatToDSMProps['output'];
declare const dsmOutput: DSMOutput;

graph.add(frame);
graph.add(new GPUSplatOrthomosaic({frame: frame.port, scene, output: mosaicOutput}));
const dsm = new GPUSplatToDSM({
  frame: frame.port, scene,
  elevationRaster: {grid: splatGrid, bandId: 'visible-elevation'},
  output: dsmOutput
});
graph.add(dsm);
const elevation = dsm.outputElevation;
if (!elevation) throw new Error('DSM elevation raster is required');
const {grid, band: elevationBand} = elevation;
```

Pass the elevation band to `GPUTerrainDerivatives.elevation` for slope and aspect,
or to `GPURasterProfile.values` and `GPURasterZonalStatistics.values` for transect samples
and per-zone summaries. Keep each consumer's `grid` and grid-dependent packer aligned to
the DSM's dimensions and affine. For zonal summaries, align the zone IDs with the
DSM's row order and set `incompleteSources: [elevation.status.candidateOverflow]` with
`output.status.incomplete` allocated. To summarize orthomosaic channels, first extract a
scalar channel and retain the mosaic validity.

### Observer viewshed and directional shadows

Use a look-at perspective camera at the observer. For parallel light, orient a rigid
orthographic camera with its forward axis pointing along the incoming light rays, away from
the sun. Put its camera plane upstream of the occluders and cover the targets in its
rectangular image and depth range. Both frames can answer the same target queries.

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSplatFrame, GPUSplatViewshed, GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  getGPUSplatCameraParameterValues, getSplatLookAtCamera,
  type GPUSplatCamera, type GPUSplatFrameOutput, type GPUSplatOrthographicCamera,
  type GPUSplatScene, type GPUSplatViewshedOutput
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';

declare const graph: GPUCommandGraph;
declare const scene: GPUSplatScene;
declare const targets: GraphDataView<'float32x3'>;
declare const observerBuffers: GPUSplatFrameOutput;
declare const shadowBuffers: GPUSplatFrameOutput;
declare const visibilityOutput: GPUSplatViewshedOutput;
declare const shadowOutput: GPUSplatViewshedOutput;
declare const lightCamera: GPUSplatOrthographicCamera;

const width = 64;
const height = 64;
const observer = getSplatLookAtCamera({
  eye: [0, -10, 2], target: [0, 0, 1], verticalFieldOfViewDegrees: 55,
  width, height, near: 0.1, far: 80
});

function addVisibility(
  id: string, camera: GPUSplatCamera, output: GPUSplatFrameOutput,
  result: GPUSplatViewshedOutput
) {
  const cameraBuffer = new GPUParameterBuffer(graph.device, {
    id: `${id}-camera`, format: 'float32', length: GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
    values: getGPUSplatCameraParameterValues(camera)
  });
  const frame = new GPUSplatFrame({
    id: `${id}-frame`, scene, width, height, cameraKind: camera.kind,
    cameraParameters: cameraBuffer.importToGraph(graph), output
  });
  graph.add(frame);
  graph.add(new GPUSplatViewshed({
    id, frame: frame.port, targets, depthBias: 0.05, output: result
  }));
}
addVisibility('observer', observer, observerBuffers, visibilityOutput);
addVisibility('shadow', lightCamera, shadowBuffers, shadowOutput);
```

Inspect target codes, transmittance and candidate loss for both queries. For arbitrary
directions without a shared projection, use the ray-grid composition below.

### Vertical section along a transect

Sample a plane through the line from `start` to `end`. The helper computes the image
shape, and rows increase downward from `topElevation`. A pixel centre maps back to
the scene with `getGPUSplatCrossSectionPosition`. Pass the original scene's `colors`
and `semanticIds` columns when requesting the corresponding output rasters.

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSplatCrossSection, GPUSplatFrame, GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  getGPUSplatCameraParameterValues, getSplatVerticalSectionCamera,
  type GPUSplatCrossSectionOutput, type GPUSplatFrameOutput, type GPUSplatScene
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/api';

declare const graph: GPUCommandGraph;
declare const scene: GPUSplatScene;
declare const frameOutput: GPUSplatFrameOutput;
declare const sectionOutput: GPUSplatCrossSectionOutput;
const {camera, width, height} = getSplatVerticalSectionCamera({
  start: [0, 0], end: [20, 10], topElevation: 12, bottomElevation: -2, pixelSize: 0.25
});
const cameraBuffer = new GPUParameterBuffer(graph.device, {
  id: 'section-camera', format: 'float32', length: GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  values: getGPUSplatCameraParameterValues(camera)
});
const frame = new GPUSplatFrame({
  scene, width, height, cameraKind: camera.kind,
  cameraParameters: cameraBuffer.importToGraph(graph), output: frameOutput
});
graph.add(frame);
graph.add(new GPUSplatCrossSection({frame: frame.port, scene, output: sectionOutput}));
```

### Voxel fields and fused depth to meshes

Mesh a scene voxel field at a field-dependent isovalue. After TSDF fusion, mesh the
zero crossing with weights so unobserved voxels exclude their cells. For one depth
observation, pass the integration's capacity, precision and completeness views
to mesh extraction.

```ts
import {
  GPUSplatToMesh, GPUSplatToVoxelGrid, GPUSplatTSDFFusion,
  type GPUSplatDepthRasterPort, type GPUSplatScene, type GPUSplatToMeshOutput,
  type GPUSplatToVoxelGridOutput, type GPUSplatTSDFFusionOutput, type GPUSplatVoxelGrid
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/api';

declare const graph: GPUCommandGraph;
declare const scene: GPUSplatScene;
declare const grid: GPUSplatVoxelGrid;
declare const voxelOutput: GPUSplatToVoxelGridOutput & Required<Pick<GPUSplatToVoxelGridOutput, 'density'>>;
type MeshStatus = GPUSplatToMeshOutput['status'];
declare const densityMesh: GPUSplatToMeshOutput & {
  status: MeshStatus & Required<Pick<MeshStatus, 'approximation' | 'unresolvedCount' | 'complete'>>;
};
declare const depthRaster: GPUSplatDepthRasterPort;
type FusionStatus = GPUSplatTSDFFusionOutput['status'];
declare const fusedFields: GPUSplatTSDFFusionOutput & {
  status: FusionStatus & Required<Pick<FusionStatus, 'precisionCullCount'>>;
};
declare const fusedMesh: GPUSplatToMeshOutput & {
  status: MeshStatus & Required<Pick<MeshStatus, 'candidateOverflow' | 'precisionCullCount' | 'complete'>>;
};

graph.add(new GPUSplatToVoxelGrid({scene, grid, output: voxelOutput}));
const {approximation, unresolvedCount, complete} = voxelOutput.status;
graph.add(new GPUSplatToMesh({
  id: 'density-mesh', grid, field: voxelOutput.density, fieldStatus: {approximation, unresolvedCount, complete},
  isovalue: 0.15, output: densityMesh
}));

graph.add(new GPUSplatTSDFFusion({
  depthRaster, grid, truncation: 0.15, maximumWeight: 32, reset: true,
  output: fusedFields
}));
const {candidateOverflow, precisionCullCount, complete: fusionComplete} = fusedFields.status;
graph.add(new GPUSplatToMesh({
  id: 'fused-mesh', grid, field: fusedFields.distances, weights: fusedFields.weights,
  fieldStatus: {candidateOverflow, precisionCullCount, complete: fusionComplete},
  isovalue: 0, orientation: 'increasing', output: fusedMesh
}));
```

For multiple observations, integrate every camera-z view on the same lattice. Reset the
fields on the first submission and use `reset: false` on subsequent submissions. Each
fusion writes status for its own integration. Use separate status destinations for the
observations or read each result before reusing its buffers. Combine the words from every
observation submitted for the volume, including rejected observations.

```ts
type FusionStatusWords = {candidateOverflow: number; precisionCullCount: number; complete: number};

function combineFusionStatus(observations: readonly FusionStatusWords[]): FusionStatusWords {
  const combined = {candidateOverflow: 0, precisionCullCount: 0, complete: 1};
  for (const observation of observations) {
    if (observation.candidateOverflow !== 0) combined.candidateOverflow = 1;
    combined.precisionCullCount = Math.min(
      0xffffffff, combined.precisionCullCount + observation.precisionCullCount
    );
    if (observation.complete !== 1) combined.complete = 0;
  }
  return combined;
}
```

For a host reduction like this one, read back the three words per observation after fusion,
upload the combined words to three one-row uint32 views, and pass those views as `fieldStatus`
in the mesh submission. With `fieldStatus` omitted, mesh completeness covers extraction from
the field it received. Inspect the per-observation `invalidParameters` and `nonfiniteDepthCount`
words for additional detail on incomplete integration.
The mesh capacity counts triangles, with three packed vertex rows per triangle.

### Coarser scene by voxel merge

Merge on a common voxel grid and use the full-capacity output as the next frame's scene.
Repeat with larger cells to build other resolutions. Each graph uses the selected grid
and capacities, and every replay rewrites the scene mask and inactive positions.

```ts
import {
  GPUSplatFrame, GPUSplatVoxelMerge,
  type GPUSplatFrameProps, type GPUSplatScene, type GPUSplatVoxelGrid,
  type GPUSplatVoxelMergeOutput
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/api';

declare const graph: GPUCommandGraph;
declare const scene: GPUSplatScene;
declare const grid: GPUSplatVoxelGrid;
declare const coarseOutput: GPUSplatVoxelMergeOutput;
declare const frameProps: Omit<GPUSplatFrameProps, 'scene'>;

graph.add(new GPUSplatVoxelMerge({
  scene, grid, outputCapacity: coarseOutput.positions.length, output: coarseOutput
}));
graph.add(new GPUSplatFrame({...frameProps, scene: coarseOutput}));
```

Inspect the merge's count, capacity and approximation diagnostics separately from the
new frame's pair loss. Apply the same hand-off to `GPUSplatSimplify` output.
`GPUPointCloudNeighborhoods` can read either producer's full position view directly.
It skips the NaN tail before ranking source neighbours, so unused capacity cannot
displace a live neighbour even though search takes no scene mask.

### Registering two splat captures

Use ICP to align a moving capture to a reference capture in a shared local Cartesian coordinate
system with the same linear units. Apply the recovered transform to the full moving scene so each
Gaussian's centre and covariance move together. `GPUSplatTransform` applies `p′ = s R p + t` and
`Σ′ = s² R Σ Rᵀ`.

| Input | Meaning |
| --- | --- |
| `GPUPointCloudICP.source`, `target` | Moving and reference packed `float32x3` centres or sample positions. Use only eligible rows within the overlap. ICP has no splat mask input. |
| `initialTransform` | Coarse moving-to-reference rigid pose in column-major order. Use landmarks, survey poses, or another coarse alignment when starting error exceeds the useful correspondence distance. Pass a rounded pose through `getSplatICPInitialTransform` to reconstruct a proper rotation before solving. |
| `maximumDistance`, `maximumIterations` | Point match cutoff in scene units and compile-time round budget. When using a live `parameters` view, pack the initial pose, cutoff, and stopping tolerances with `getGPUPointCloudICPParameterValues`. |
| `getSplatSimilarityFromICPMatrix(matrix)` | Converts the 16 words of a checked ICP result to `{rotation: [w, x, y, z], scale: 1, translation}`, removing near-rigid drift before packing the transform. |
| `getSplatSimilarityFromMatrix(matrix)` | Decomposes a column-major matrix whose positive uniform scale is part of a calibrated transform. |
| `composeSplatSimilarities(first, second)`, `invertSplatSimilarity(similarity)` | Apply `first` then `second`, or reverse a similarity. All similarities use positive uniform scale, a finite translation, and a finite nonzero quaternion normalized by the helper. |
| `GPUSplatTransform.scene`, `parameters`, `output` | Moving scene, eight float32 similarity words packed by `getGPUSplatTransformParameterValues`, and disjoint caller-owned geometry and status views. The packer encodes the quaternion for GPU normalization. |

| Output or status | How to use it |
| --- | --- |
| ICP `transform` | Sixteen float32 words mapping source to target. Use it in the same frame as the point buffers. If ICP's optional `origin` was used, call `icp.getAbsoluteTransform` only when an absolute-frame matrix is needed. |
| ICP `inlierMask`, `history` | Final inliers in original source order and one packed triple per iteration containing pre-update inlier count, RMSE, and translation step length. Check overlap and residual size even when ICP converges. |
| ICP status `0` | Converged within translation and rotation step tolerances. Accept only if inlier support and residuals suit the survey. |
| ICP status `1` | Round budget reached. The transform is the last iterate. Inspect residuals and improve the initial pose or allow more rounds before accepting it. |
| ICP status `2`, `3`, `4` | Insufficient matches, degenerate geometry, or point-to-point eigensolve exhausted, respectively. The matrix contains the last good iterate, or the starting pose if no update succeeded. Withhold downstream change products until the alignment is accepted. |
| Transform geometry and `status.invalidCount` | Aligned `positions`, `scales`, and `rotations`. Reuse the moving scene's opacity, mask and optional attributes. Invalid and masked input rows are copied unchanged. The status counts only unmasked invalid scene rows. |

ICP fits rigid motion with unit scale. The host helpers accept known positive uniform scale for
composing or inverting separately calibrated transforms. Shear, reflections, non-uniform scale and
projective matrices are rejected. ICP allows 1–100 iterations and requires a `targetGrid` above
`GPU_POINT_CLOUD_MAXIMUM_UNINDEXED_WORK = 134217728` source-target pairs to bound unindexed
searches. `GPUSplatTransform` accepts up to 8,388,608 packed rows to keep its largest column
within a 128 MiB binding. The host helpers run in float64, while the solver and transformed
geometry use float32. Keep both captures near a local origin.

Gaussian centres describe where the capture placed its primitives. If independently fitted
Gaussians cover the same surfaces with different centre densities, consider `GPUSplatToPointCloud`
to sample their spatial support. If correspondence should follow visible surfaces, consider
back-projecting consistently defined depths via `GPUSplatDepthToPointCloud` and using its compact
live prefix.

For sampled Gaussians, bind the sampler's `output.positions` directly to ICP to reuse a
fixed-capacity graph as the scene mask changes. ICP skips the NaN xyz positions written in
fixed-layout holes and compact tails. Sample validity still identifies usable slots, and the
caller should inspect sampler loss and approximation before accepting the fit. The sampler's
optional `status.complete` certifies that all requested samples from eligible rows were written
without fallback. When capacity is much larger than the live point count, use `compact: true`,
submit the sampler first and bind only the prefix given by `output.status.count` to reduce ICP
search work. A fixed-layout count can include valid points scattered among holes.

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUPointCloudICP,
  GPU_POINT_CLOUD_ICP_STATUS_CONVERGED
} from '@luma-contributors/analysis/pointcloud-analysis';
import {
  GPUSplatTransform,
  GPU_SPLAT_TRANSFORM_PARAMETER_LENGTH,
  getGPUSplatTransformParameterValues,
  getSplatICPInitialTransform,
  getSplatSimilarityFromICPMatrix
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/api';
import type {Buffer, Device} from '@luma.gl/core';
import type {GPUSplatScene} from '@luma-contributors/analysis/splat-analysis';

type Output = import('@luma-contributors/analysis/splat-analysis').GPUSplatTransformProps['output'];
declare let device: Device;
declare const solveGraph: GPUCommandGraph;
declare const applyGraph: GPUCommandGraph;
declare const moving: GPUSplatScene;
declare const reference: GPUSplatScene;
declare const movingInApplyGraph: GPUSplatScene;
declare const alignedOutput: Output;
declare const icpOutput: import('@luma-contributors/analysis/pointcloud-analysis').GPUPointCloudICPProps['output'];
declare const coarseMovingToReference: Float32Array;
declare const icpStatusBuffer: Buffer;
declare const icpTransformBuffer: Buffer;
declare function submit(graph: GPUCommandGraph): Promise<void>;
declare function readUint32(buffer: Buffer): Promise<Uint32Array>;
declare function readFloat32(buffer: Buffer): Promise<Float32Array>;

// The app owns the buffers and creates graph views for each phase.
// moving and reference contain eligible decoded centres in the solve graph.
// icpOutput has transform (16 floats), history (20 vec3 rows), inlierMask
// (one word per source row), and status (one word).
solveGraph.add(new GPUPointCloudICP({
  source: moving.positions,
  target: reference.positions,
  initialTransform: getSplatICPInitialTransform(coarseMovingToReference),
  maximumDistance: 0.4,
  maximumIterations: 20,
  output: icpOutput
}));
await submit(solveGraph); // Application graph submission.
const [status] = await readUint32(icpStatusBuffer);
if (status !== GPU_POINT_CLOUD_ICP_STATUS_CONVERGED) {
  throw new Error(`Splat registration failed with ICP status ${status}`);
}
// Also check final inlier support and residuals against the survey's tolerances.
const matrix = await readFloat32(icpTransformBuffer);
const parameters = new GPUParameterBuffer(device, {
  id: 'capture-alignment',
  format: 'float32',
  length: GPU_SPLAT_TRANSFORM_PARAMETER_LENGTH,
  values: getGPUSplatTransformParameterValues(getSplatSimilarityFromICPMatrix(matrix))
});

// movingInApplyGraph borrows the moving scene buffers in the apply graph.
// alignedOutput has positions, scales, rotations, and status.invalidCount.
applyGraph.add(new GPUSplatTransform({
  scene: movingInApplyGraph,
  parameters: parameters.importToGraph(applyGraph),
  output: alignedOutput
}));
await submit(applyGraph);
const aligned = {
  ...movingInApplyGraph,
  positions: alignedOutput.positions,
  scales: alignedOutput.scales,
  rotations: alignedOutput.rotations
};
```

The application performs the status and matrix readback between solving and applying. For change
detection, build frames for the reference and aligned captures with the same camera and raster
grid. Use `GPUSplatToDSM` for elevation or `GPUSplatDepth` for camera depth. Pass each raster as
`before.surface` or `after.surface` to `GPUSplatChangeDetection` with its validity and upstream
candidate-loss status. Set `surfaceKind` to `'elevation'` or `'depth'` to match. Optionally use
`GPUSplatDepthVariance` for `variance` and `varianceValidity` and account for any loss reported by
those products as well. The DSM can also feed existing terrain and raster contributors on the
matching affine grid.

### Change between aligned surveys

Use a shared grid and match the depth sampling, alpha, opacity and walk settings on both
surveys. The default DSM uses ray-maximum sampling. Associate each epoch with a matching
variance, in squared scene units. Use the DSM surface validity and keep the loss status of
each epoch and band. The typed variance port carries its own validity and status.

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSplatChangeDetection, GPU_SPLAT_CHANGE_DETECTION_PARAMETER_LENGTH,
  getGPUSplatChangeDetectionParameterValues, type GPUSplatChangeDetectionOutput,
  type GPUSplatDepthVariancePort, type GPUSplatRasterGrid, type GPUSplatToDSMOutput
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';

declare const graph: GPUCommandGraph;
declare const grid: GPUSplatRasterGrid;
declare const beforeDSM: GPUSplatToDSMOutput;
declare const afterDSM: GPUSplatToDSMOutput;
declare const beforeVariance: GPUSplatDepthVariancePort;
declare const afterVariance: GPUSplatDepthVariancePort;
type VolumeStatus = Required<Pick<GPUSplatChangeDetectionOutput['status'],
  'gainVolume' | 'lossVolume' | 'candidateOverflow'>>;
declare const output: GPUSplatChangeDetectionOutput & {status: VolumeStatus};

function epoch(dsm: GPUSplatToDSMOutput, varianceRaster: GPUSplatDepthVariancePort) {
  return {
    surface: dsm.elevations, validity: dsm.validity, surfaceStatus: dsm.status,
    splatDepth: 'ray-maximum' as const, varianceRaster
  };
}
const settings = new GPUParameterBuffer(graph.device, {
  id: 'change-settings', format: 'float32', length: GPU_SPLAT_CHANGE_DETECTION_PARAMETER_LENGTH,
  values: getGPUSplatChangeDetectionParameterValues({
    confidenceMultiplier: 1.96, registrationError: 0.03, minimumLevelOfDetection: 0.02,
    cellArea: grid.cellSize ** 2
  })
});
graph.add(new GPUSplatChangeDetection({
  width: grid.width, height: grid.height, surfaceKind: 'elevation',
  before: epoch(beforeDSM, beforeVariance), after: epoch(afterDSM, afterVariance),
  parameters: settings.importToGraph(graph), output
}));
```

Configure the variance producers with `depthKind: 'z'` and `splatDepth: 'ray-maximum'` and
request the `variance` output, and give each its own scene and corresponding nadir frame.
With zero surface variances, a
vertical registration standard deviation of 0.03 m gives a detection level of 0.0588 m at
1.96. A rise of 0.02 m is within that level. For repeat-survey cut and fill read
`status.lossVolume` (negative cut) and `status.gainVolume` (positive fill) in cubic scene units.
Only significant comparable cells contribute. Compare against a design raster by giving it
the same grid, vertical datum, validity and a suitable uncertainty model.

For site grading, use the classified DTM as `before` and the co-registered design surface as
`after`. Set `cellArea` to the area of one grid cell in squared scene units. Pass the DTM's
ground-support validity so cells without ground contribute to neither volume. With zero
uncertainty and a zero detection floor, every comparable nonzero elevation difference contributes
to its signed cut or fill total.

### DSM to terrain derivatives

Configure `GPUSplatToDSM` with `elevationRaster: {grid: splatGrid}` using the same grid as the
nadir frame. Add the DSM producer to the graph, then pass `dsm.outputElevation.grid` and
`dsm.outputElevation.band` to `GPUTerrainDerivatives`. The grid uses the area-pixel affine
`[cellSize, 0, westEdge, 0, -cellSize, northEdge]`. Use that grid to pack derivative parameters.
Match horizontal and vertical units or supply a `zFactor`. Keep the camera on the same grid on replay.

The borrowed band carries the DSM's cell validity, including validity for an elevation of zero.
Check `dsm.outputElevation.status.candidateOverflow` before interpreting the derivatives. Cells can
be valid even when candidate loss affected the submission. The getter is undefined when
`elevationRaster` is omitted.

```ts
import {GPUTerrainDerivatives} from '@luma-contributors/analysis/gpu-terrain';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUSplatToDSM} from '@luma-contributors/analysis/splat-analysis';

declare const graph: GPUCommandGraph;
declare const dsm: GPUSplatToDSM;
declare const derivativeParameters: GraphDataView<'float32'>;
declare const slope: GraphDataView<'float32'>;
declare const aspect: GraphDataView<'float32'>;
declare const hillshade: GraphDataView<'float32'>;
declare const validity: GraphDataView<'uint32'>;

const elevation = dsm.outputElevation;
if (!elevation) throw new Error('DSM elevation raster is required');
graph.add(new GPUTerrainDerivatives({
  grid: elevation.grid,
  elevation: elevation.band,
  parameters: derivativeParameters,
  output: {slope, aspect, hillshade, validity}
}));
```

Slope and clockwise-from-north aspect are in degrees. Hillshade is unitless and ranges from 0
to 1. Invalid support produces NaN derivatives and zero output validity.

### DSM and direct splat profiles

Give `GPURasterProfile.values` the DSM band and the same grid metadata. Pack spacing in scene
units. Bilinear sampling with the `propagate` policy preserves no-data. Pass
`rasterOutput.samplePositions` to `GPUSplatElevationProfile.stations`, `rasterOutput.status.count`
to `stationCount`, and the raster status map to `stationStatus`. Set `localOrigin: [0, 0]` for
scene-frame XY or translate a nonzero-origin result back into the scene frame before handing it
off.

Use the same nadir `frame.port` and scene for both splat products. Match `splatDepth`, the surface
selector, `firstSurfaceOpacity`, `minimumAlpha` and `minimumOpacity`. DSM and direct profiles
default to ray-maximum first surface, `firstSurfaceOpacity = 0.5` and `minimumOpacity = 1 / 255`.
Supply `getGPUSplatElevationProfileGridBounds(splatGrid)` in the direct profile’s `gridBounds` to
preserve the authored extent. For comparable samples use `west <= x < east` and `south < y <=
north`. The raster sampler clamps at all outer edges. The direct profile reports `OUTSIDE` at the
east and south edges.

The raster still emits stations where its sampled value is NaN. The direct profile writes zero
elevation with nonzero `output.rowStatus` when there is no usable surface, and marks rows beyond
the live count `INACTIVE`. `output.status.validCount` counts usable stations.
`output.status.candidateOverflow` includes station producer loss and frame or tile loss. Request
`output.status.stationOverflow` to identify station loss separately. Inspect DSM candidate loss
separately for the raster values.

```ts
import {GPURasterProfile, type GPURasterProfileProps} from '@luma-contributors/analysis/raster-analysis';
import {
  GPUSplatElevationProfile,
  type GPUSplatElevationProfileOutput, type GPUSplatFrame, type GPUSplatScene
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';

declare const graph: GPUCommandGraph;
declare const frame: GPUSplatFrame;
declare const scene: GPUSplatScene;
// Includes the DSM band and grid, and parameters packed with localOrigin: [0, 0].
declare const rasterProps: GPURasterProfileProps & {
  output: GPURasterProfileProps['output'] & {samplePositions: GraphDataView<'float32x2'>}
};
declare const gridBounds: GraphDataView<'float32'>;
declare const output: GPUSplatElevationProfileOutput;

graph.add(new GPURasterProfile(rasterProps));
graph.add(new GPUSplatElevationProfile({
  frame: frame.port, scene, gridBounds, stations: rasterProps.output.samplePositions,
  stationCount: rasterProps.output.status.count, stationStatus: rasterProps.output.status, output
}));
```

### Neighbourhoods, shape and cleanup

Start with one scene-aligned list of nearby centres. Use a search radius at least as large as
the distances you want clustering to consider. This example uses the same radius for the
neighbour query and the density normalization. Pass the density port to the outlier
detector with self contributions disabled, and the unweighted overlap column to clustering.
Set the search grid to cover the scene's centres within its half-open extent. The grid
avoids the unindexed limit of 134,217,728 query–position pairs. One query per row
exceeds that limit starting at 11,586 rows.

```ts
import {
  GPUPointCloudNeighborhoods,
  type GPUPointCloudNeighborhoodsOutput,
  type GPUPointCloudNeighborhoodsProps
} from '@luma-contributors/analysis/pointcloud-analysis';
import {
  GPUSplatClustering, GPUSplatDensity, GPUSplatFrame, GPUSplatOutlierDetection,
  GPUSplatOverlap, GPUSplatPrincipalAxes, GPUSplatShapeStatistics, GPUSplatSimplify,
  type GPUSplatClusteringOutput, type GPUSplatDensityOutput, type GPUSplatFrameProps,
  type GPUSplatOutlierDetectionOutput, type GPUSplatOverlapOutput, type GPUSplatPrincipalAxesOutput,
  type GPUSplatScene, type GPUSplatShapeStatisticsOutput, type GPUSplatSimplifyOutput
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/api';

declare const graph: GPUCommandGraph;
declare const scene: GPUSplatScene;
declare const searchGrid: NonNullable<GPUPointCloudNeighborhoodsProps['grid']>;
declare const neighborhoodOutput: GPUPointCloudNeighborhoodsOutput;
declare const shapes: GPUSplatShapeStatisticsOutput;
declare const axes: GPUSplatPrincipalAxesOutput;
declare const overlap: GPUSplatOverlapOutput & Required<Pick<GPUSplatOverlapOutput, 'overlaps'>>;
declare const density: GPUSplatDensityOutput;
declare const outliers: GPUSplatOutlierDetectionOutput;
declare const clusters: GPUSplatClusteringOutput;
declare const simplified: GPUSplatSimplifyOutput;
declare const frameProps: Omit<GPUSplatFrameProps, 'scene'>;

const radius = 0.75;
const capacity = 16;
const neighborhood = new GPUPointCloudNeighborhoods({
  positions: scene.positions, radius, capacity, grid: searchGrid, output: neighborhoodOutput
});
graph.add(neighborhood);
const neighbors = neighborhood.outputNeighbors;
graph.add(new GPUSplatShapeStatistics({scene, output: shapes}));
graph.add(new GPUSplatPrincipalAxes({scene, output: axes}));
graph.add(new GPUSplatOverlap({scene, neighbors, weightedBy: 'none', output: overlap}));
graph.add(new GPUSplatDensity({scene, neighbors, includeSelf: false, output: density}));
graph.add(new GPUSplatOutlierDetection({
  scene, neighbors, density, criteria: {isolated: true, unsupported: true}, output: outliers
}));
graph.add(new GPUSplatClustering({
  scene, neighbors, overlaps: overlap.overlaps, linkDistance: radius, output: clusters
}));
graph.add(new GPUSplatFrame({...frameProps, scene: {...scene, mask: outliers.mask}}));

// Use the original clustering scene with these labels and source status.
graph.add(new GPUSplatSimplify({
  scene, groupIds: clusters.labels, groupStatus: clusters.status,
  outputCapacity: simplified.positions.length, output: simplified
}));
```

Use separate, packed views for each producer. Allocate the neighbour producer's
per-query status so an invalid or outside-grid query remains distinguishable from an
empty valid list. If you use explicit query rows in a different order, restore the order
of every column and diagnostic before passing the list. The splat port rejects a
`queryRows` field and cannot infer a query map from the output views. Inspect outlier
loss status alongside the mask. Undecidable rows are retained, and the mask itself
contains only keep/drop values. In the example clustering uses the original
scene. To cluster after outlier removal, use the cleaned scene for clustering,
recompute matching overlap on that scene and apply the labels to that scene.

Searching a full-capacity compact scene can still produce invalid-query diagnostics for
queries in the NaN tail. Clustering folds those diagnostics into its aggregate candidate
loss even when every live row has a complete list. Keep the queries scene-aligned and
inspect the original query status and the compact prefix when interpreting that flag.

### One ray grid for visibility, a scanner, sky and sun

Build the support grid over the scene and reuse its port on all four queries. Choose bounds
that cover the relevant occluders, check query compatibility at allocation, and pack the
grid origin, cell size and support sigma with `getGPUSplatRayGridParameterValues`. Rebuild
the grid lists when the Gaussian geometry changes.

```ts
import {Buffer} from '@luma.gl/core';
import {
  GPUSplatRayGrid, GPUSplatRaycast, GPUSplatSimulateLiDAR, GPUSplatSkyViewFactor,
  GPUSplatSolarExposure, getSplatSunDirections, validateSplatRayGridQueryCompatibility,
  type GPUSplatRayGridProps, type GPUSplatRaycastOutput, type GPUSplatScene,
  type GPUSplatSimulateLiDAROutput, type GPUSplatSkyViewFactorOutput, type GPUSplatSolarExposureOutput
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';

declare const graph: GPUCommandGraph;
declare const scene: GPUSplatScene;
declare const gridProps: Omit<GPUSplatRayGridProps, 'scene'>;
declare const origins: GraphDataView<'float32x3'>;
declare const targets: GraphDataView<'float32x3'>;
declare const scanDirections: GraphDataView<'float32x3'>;
declare const scanParameters: GraphDataView<'float32'>;
declare const rayOutput: GPUSplatRaycastOutput;
declare const scanOutput: GPUSplatSimulateLiDAROutput;
declare const skyOutput: GPUSplatSkyViewFactorOutput;
declare const solarOutput: GPUSplatSolarExposureOutput;

validateSplatRayGridQueryCompatibility(scene.positions.length);
const grid = new GPUSplatRayGrid({...gridProps, scene});
graph.add(grid);
const inputs = {scene, rayGrid: grid.port};

graph.add(new GPUSplatRaycast({
  ...inputs, rayForm: 'segment-endpoints', origins, targets, output: rayOutput
}));
graph.add(new GPUSplatSimulateLiDAR({
  ...inputs, pattern: 'directions', directions: scanDirections,
  parameters: scanParameters, output: scanOutput
}));
graph.add(new GPUSplatSkyViewFactor({
  ...inputs, targets, directionCount: 128, output: skyOutput
}));

// The scene axes in this example are east, north and up.
const schedule = getSplatSunDirections({
  latitudeDegrees: 40, longitudeDegrees: -105, stepMinutes: 15,
  start: new Date('2026-06-21T17:00:00Z'), end: new Date('2026-06-21T19:00:00Z')
});
const sunBuffer = graph.device.createBuffer({data: schedule, usage: Buffer.STORAGE | Buffer.COPY_DST});
const sunHandle = graph.importBuffer(
  {id: 'sun-directions', byteLength: sunBuffer.byteLength, usage: sunBuffer.usage}, sunBuffer
);
const directionCount = schedule.length / 4;
const sunDirections = graph.createDataView(sunHandle, {format: 'float32x4', length: directionCount});
graph.add(new GPUSplatSolarExposure({
  ...inputs, targets, sunDirections, directionCount, incidence: 'none', output: solarOutput
}));
```

Pack the scanner's pose and range gate with `getGPUSplatSimulateLiDARParameterValues` for
the `'directions'` pattern. Use `getSplatSunDirection` for a single geometric direction from
a UTC instant, or the schedule helper for midpoint daylight samples weighted by hours.
Rotate the vectors into your scene axes when needed. To approximate direct radiant
exposure, weight the schedule by irradiance times duration and supply surface normals.
Keep the grid and per-query loss evidence when comparing results.

## Raster and point-cloud hand-offs

### Nadir depth to a point-cloud surface

Pass the real `depthProducer.port.firstSurface` to `GPUSplatDepthToPointCloud.depthRaster`. The
descriptor shares depth, validity, width, height, camera parameters, sampling mode and loss. The
extractor accepts camera z (`depthKind: 'z'`). For a DSM comparison use `splatDepth:
'ray-maximum'` and the same scene and first-surface settings as the DSM. The extractor publishes
`status.invalidDepthCount` for unusable depth observations and forwards source loss through
`status.candidateOverflow`.

Pass packed `output.positions` directly to `GPUPointCloudSurfaces.positions` and provide a
classification for each row. Invalid fixed rows and unused compact rows are NaN XYZ on every
submission, which the point-cloud index excludes. Use `output.validity` for fixed-layout callers
that consume it. Surface coverage uses bits 1 for any point and 2 for classified ground. Construct
the matching north-up `PointCloudRasterGrid` with the same size, `origin: [westEdge, northEdge -
height * cellSize]` and `rowDirection: 'south'`. `getRasterMetadataFromPointCloudGrid` describes
the kernel’s float32-rounded affine. Use the authored DSM affine for DSM products and compare
decimal grid cell centres within float32 coordinate tolerance.

For viewshed, use the same XYZ as `targets` and fixed-layout `output.validity` as
`targetValidity`. For compact targets, pass `output.status.count` as `targetCount`. Pass the
extractor's status map as `targetStatus` to carry candidate loss and compact overflow. The
viewshed emits per-target `output.targetStatus` and scalar `output.status.visibleCount`.

### Slice density to isolines and zonal means

Use `getSplatSliceCamera` on the horizontal plane with east columns and north-increasing rows.
Wrap `GPUSplatCrossSection.output.fieldDensity` as a float32 buffer band with `output.validity`.
Pass that band to `GPUIsolines.values` and `GPURasterZonalStatistics.values`, with the same width,
height and cell size. For isolines, pack the parameters from the slice's own grid with
`getGPUIsolinesParameterValues({levelCount}, grid)` and pass density, validity and zones in their
native row order. Do not reverse rows. The grid affine places every sample: an area-pixel grid
adds half a step along both affine axes, a point-pixel grid uses the integer sample indices
directly, and a negative row step (north-up DSM) or positive row step (north-increasing slice)
both place contours correctly. The zonal `zones` view must index cells in the same order as density, with `0xffffffff`
for no zone. Pass the slice `output.status.candidateOverflow` to `producerOverflow` and allocate
`output.status.incomplete` to suppress incomplete zonal means. An empty complete zone yields count
zero and NaN mean. The segment output has a count and an output-capacity overflow flag, with slice
candidate loss checked separately.

### Dominant semantic IDs to class areas

Use north-up metadata from the nadir grid for `GPURasterFractionalCoverage.grid` and
`GPURasterFractionalCategoricalStatistics.grid`. Give the categorical statistics `input` a uint32
buffer band with `storage.values = attributeOutput.dominantSemanticIds`, `validity =
attributeOutput.validity`, and `noDataValue: 0xffffffff`. Keep the class IDs dense in `[0,
categoryCapacity)`. The semantic product can produce a valid observed pixel with no class, so
validity alone does not preserve missing area. The no-class sentinel is necessary. Pass
`GPURasterFractionalCoverage.output` to `coverage` and share its georeference parameters so cell
area follows the affine determinant. In the uniform planar mode, fully covered square cells
contribute `cellSize²` each. The categorical output reports covered, valid and missing area
separately. This API receives coverage-producer diagnostics in the coverage port. Check the
independent attribute `candidateOverflow` before using the result.

### Voxel occupancy to D8 cost distance

For a one-layer voxel grid, pass `GPUSplatToVoxelGrid.output.occupancy` directly to
`GPURasterConditional.conditionValues`. Voxel rows increase toward positive scene y, so declare
the area-pixel affine `[cellSize, 0, originX, 0, cellSize, originY]`. Keep column and row counts
identical and use that same grid for the cost parameter packer. With `comparison: '>='`,
`threshold: 0.5`, `constantA: -1`, and `constantB: 1`, use the conditional output values as the
float32 `GPUCostDistance.friction` band. Zero voxel occupancy means free space. Negative friction
means a barrier and yields infinite accumulated cost. Sources are row-major indices with the same
orientation. Test the voxel `complete` and `candidateOverflow` words as well as the cost
`converged` and `iterationLimitReached` words. A multi-layer field needs an appropriately sized
view at the selected z layer. A verified source-field completeness flag is separate from cost
relaxation convergence.

### Numeric attributes to zonal measurements

Pass `attributeOutput.values` as the float32 band values and `attributeOutput.valueValidity` as
its validity. With `GPURasterZonalStatistics`, pass `attributeOutput.status.candidateOverflow` to
`producerOverflow` and request `output.status.incomplete`. An observed pixel can have a zero
numeric placeholder and no usable value. Use the binary value mask for statistics and retain the
separate diagnostic `attributeOutput.validity` and dominance fields. A measured zero contributes
to the count and mean.

## Limits, validity and loss

| Where | What to check |
| --- | --- |
| Scene rows | The mask is applied first. Unmasked nonfinite positions, scales, rotations or opacities, nonpositive scales, zero quaternions and out-of-range opacity are invalid. Contributors that write `status.invalidCount` document the domain they count. Numeric failures specific to an output use its own diagnostics. |
| Frame pairs | `frame.port.status.count` is the readable pair prefix, bounded by the length of `sceneRows`. `requiredCount` is the need before the capacity clamp for representable projections. Keep `overflow` for pair capacity and `precisionCullCount` for projections that could not be represented. |
| Tile walks | `GPU_SPLAT_DEFAULT_MAXIMUM_TILE_SPLATS` is 4096. The construction cap `GPU_SPLAT_MAXIMUM_TILE_SPLATS` is 65,536. An over-cap tile can produce a bounded result and sets `candidateOverflow`, as does pair capacity loss in the frame. Depth and coverage report projection precision separately. Other frame tile walks also set `candidateOverflow` for precision culls. The tile edge is at most 64 pixels and each frame axis at most 8192 pixels. |
| Ray candidates | Check grid pair overflow, per-row box limits and any completeness evidence, then the query's cell, candidate and response budgets. A sparse grid or short segment can keep the query small even in a larger scene. |
| Compact outputs | Consume the prefix `[0, status.count)` when a class documents compact output. `status.requiredCount` describes eligible work that reached the compact stage. Candidate loss can make it a lower bound. Compact scene producers reset the full-capacity mask and write NaN xyz in the suffix. Point extractors also write NaN xyz in fixed-layout holes. |
| Fixed-layout tallies currently named `status.count` | `GPUSplatTSDFFusion` counts updated voxels and `GPUSplatToPointCloud` counts valid points in fixed layout. Keep the full grid or row domain and use voxel weights or point validity. These tallies do not bound a live prefix. |
| DSM | Read the full `GPUSplatToDSM` validity raster. Its `status.validCount` tallies valid cells anywhere in that raster. |
| Selection | Read the full `GPUSplatSelection` mask to locate the kept rows. Its `status.keptCount` is a tally. With mask `[0, 1]` it reports one kept row at index 1. |
| Change and LiDAR | In `GPUSplatChangeDetection`, `status.changedCount` tallies classes 1–4 anywhere in the raster and `status.nonfinitePixelCount` diagnoses nonfinite inputs. In `GPUSplatSimulateLiDAR`, `status.firstReturnCount` tallies valid first returns anywhere in the beam array. |
| Consumer rules | Pass supported loss inputs by view identity. Where the next API has no completeness input, retain the upstream status alongside its results. Per-row validity describes usable written values. A bounded result may have valid rows and still report loss. |
| Physical limits | Packed views and working buffers must fit the device's binding and allocation limits even when the shape is within named caps. For example, an 8192 × 8192 scalar float32 raster occupies 256 MiB. |

Consumers check upstream status field names before reading their values. They reject unsupported
loss or certificate fields at construction, including fields with value `undefined`.
A frame consumer requires `frame.status.overflow` and `frame.status.precisionCullCount`.
[Meshing](#gpusplattomesh) forwards field capacity, precision, approximation, unresolved work
and completeness. [Fusion](#gpusplattsdffusion) reads `overflow`, `candidateOverflow`,
`precisionCullCount` and `complete` as raster loss evidence. Keep
the producer's full status for interpretation whenever a hand-off cannot carry every field.
View-valued diagnostics, including custom tallies, still participate in buffer ownership and
alias checks. Change Detection, fusion, and depth unprojection read a shared status map once
per construction when multiple inputs use it.

### Numerical limits

Keep the scene, grids, camera poses and query positions near a common local origin. Use
[`GPUSplatTransform`](#gpusplattransform) to rebase the scene and apply the same origin shift
to camera, grid and query coordinates before packing their float32 views.

- **Camera inversion and small pixels.** Large translations can erase small offsets in
  [depth unprojection](#gpusplatdepthtopointcloud), and very fine pixels amplify errors in
  the packed rotation's transpose. Keep the inverse error well below one pixel. Unprojection
  omits points outside finite float32 arithmetic. [TSDF fusion](#gpusplattsdffusion) can
  recover a voxel whose perspective depth rounds to zero only when its centre can be
  reconstructed exactly in float32. In orthographic [depth](#gpusplatdepth) and
  [depth variance](#gpusplatdepthvariance), the camera translation sum can round away a small
  centre-to-ray displacement before the pixel offset is subtracted, even when the two offsets
  cancel. Use a camera-local origin when the displacement is below the precision of that sum.
  [Change detection](#gpusplatchangedetection) compares camera z. Convert perspective range
  to camera z before comparison.
- **Thin Gaussians.** [Overlap](#gpusplatoverlap) and [clustering](#gpusplatclustering) need
  centre differences that preserve separation along thin axes. An unresolved coefficient
  sets candidate loss. Overlap marks the row maximum unavailable, and clustering applies
  its cutoff rule.
  [Depth](#gpusplatdepth) and [DSM](#gpusplattodsm) fall back to centre depth when their ray
  correction is unrepresentable. [Depth variance](#gpusplatdepthvariance) and
  [profiles](#gpusplatelevationprofile) flag numerical failure when a required correction
  cannot be resolved. In DSM and profiles, the original quaternion must prove that an axis
  with a subnormal scale is perpendicular to the ray. A zero in the rounded rotation
  matrix alone is insufficient. Re-encoding a quaternion in [transform](#gpusplattransform),
  [voxel merge](#gpusplatvoxelmerge), or [simplify](#gpusplatsimplify) can shift a very
  thin axis. [Voxel sampling](#gpusplattovoxelgrid) compensates some rotated offsets and can
  report reach loss conservatively. When a sample offset exceeds 4,096 times the thinnest
  scale, the compensated rotation can move a density by up to two float32 steps and can
  exclude a sample that lies exactly on the support boundary.
- **Tangency and exact ties.** [Covariance normals](#gpusplatnormals) can flip at a nearly
  tangent perspective eye. [Frame](#gpusplatframe) support on an integer tile boundary can
  depend on projection rounding. Very small off-centre falloff can round to the same alpha
  as the centre at an exact cutoff in [image compositing](#gpusplatcoverage) and
  [raycast](#gpusplatraycast). General ray peaks that are nearly equal can tie in ordering
  or at segment endpoints. An oblique peak within projection uncertainty of an outer grid
  face can land on the wrong side if the walk cannot resolve it from the centre.
  [LiDAR](#gpusplatsimulatelidar) can miss a hit exactly at either inclusive range bound on
  an oblique generated beam. With unequal bounds, `candidateOverflow` can stay zero.
  A [raycast](#gpusplatraycast) segment that ends exactly on an excluded upper face of the
  walk, with a peak centred on that face, can report a hit.
  For exact range-boundary tests, supply scene-frame directions with an identity sensor
  rotation. LiDAR reports loss when a layer-gap decision is inconclusive or a generated
  oblique beam has a single-distance gate.
- **Extreme magnitudes.** [Raycast](#gpusplatraycast) treats subnormal normalized direction
  components as parallel. Very distant density tails and extremely small ordered weights
  can round to zero before their final use. Hit positions generally use rounded distances,
  so distant origins can erase small offsets. Keep spatial offsets and scales within the
  domains in the class sections when these distinctions matter.
- **Long sums.** [Coverage](#gpusplatcoverage) `alphaSum` over thousands of capped visits
  in one pixel is accurate to one float32 step.
- **Status maps.** Pass upstream status maps as plain objects whose properties do not
  change while a contributor is constructed. A property that disappears during
  construction, or a wrapper that hides the producer's property names, is refused.
  [Contribution](#gpusplatcontribution), [viewshed](#gpusplatviewshed) and
  [profiles](#gpusplatelevationprofile) read a status map once per input, so a map shared
  between two inputs is read twice.

Measurement accepts resident prepared pages. The individual product sections describe their
supported scene layouts and colour inputs. Compressed-format decoding and out-of-core
rendering remain open.
The website catalog includes 33 splat entries. Recorded graph coverage is a separate deliverable.
Rendering uses the prepared batches in `@luma.gl/engine/splats`.
