# Monocular metric image geometry

## `GPUImageGeometryEstimate`

`GPUImageGeometryEstimate` from `@luma-contributors/analysis/raster-analysis` estimates metric
depth, 3D points, normals and camera field of view from one RGB image using caller-supplied
MoGe-2 weights. Add it with `graph.add(new GPUImageGeometryEstimate(props))`.

### Image and settings

Set `grid.width` and `grid.height` to the original image dimensions. Supply red, green and blue
as three planar `float32` buffer bands with identity scale and offset and `width * height` rows
each. Each band may carry a packed `uint32` validity mask of the same length. Global attention
makes each result depend on the full image. A masked, nonfinite or out-of-range RGB sample
invalidates the image. RGB values must be in [0, 1].

| Prop | Default | Meaning |
| --- | --- | --- |
| `model` | `IMAGE_GEOMETRY_SMALL_MODEL` | MoGe-2 ViT-S normal topology. Match this to the supplied weights. |
| `tokenBudget` | `1200` | Target encoder patch count from 1 to 3600. Aspect-ratio rounding limits the realized count to 4096 before the class token. |
| `maximumIterations` | `28` | Maximum ternary camera refinements after the fixed coarse search, from 0 to 64. |
| `executionMode` | `'reference'` | Use `'optimized'` to fuse projection epilogues, use Winograd decoder convolutions where their scratch fits, and compute final head logits directly. Both modes use float32. |

Each axis accepts 1 to 1024 pixels. Device limits can lower the usable dimensions, model size or
token budget. Grid, device, model, budgets, execution mode, weight layout and view topology are fixed at
construction. RGB, masks and weight buffer contents can change between submissions.

### Output views

Allocate the following caller-owned views. The image grid preserves the input's top-to-bottom,
row-major pixel order. XYZ uses a local camera frame with X right, Y down and Z forward.

| Port | Layout and meaning |
| --- | --- |
| `output.pointMap` | `float32x3` per pixel. The model estimates a metric scale for the image. |
| `output.depth` | `float32` per pixel. The Z component of `pointMap`. |
| `output.normals` (optional) | `float32x3` per pixel. Unit camera-space normals on valid pixels, zero otherwise. Omit this view to skip the normal decoder and its intermediate allocations. |
| `output.validity` | `uint32` per pixel. One for finite, positive-depth geometry that passes the learned mask. When normals are requested, valid pixels also require a finite learned normal of length at least `1e-12`. |
| `output.fieldOfView` | One `float32x2` row with horizontal and vertical angles in degrees for a centered, undistorted pinhole camera. |
| `output.cameraBoundary` | One `uint32` row. One when a settled camera fit selects a shift-domain endpoint. |
| `output.status.complete` | One when the camera converges within its bounds, at least one pixel is usable and publication has no numerical failure. |
| `output.status.approximation` | One when the bounded search publishes a camera fit. |
| `output.status.converged` | One when the fit lies in the domain interior and the log-distance bracket meets the tolerance. |
| `output.status.iterationCount` | Executed ternary refinements. Initial and fallback probes are excluded. Invalid RGB yields zero. |
| `output.status.iterationLimitReached` | One when a best-effort fit exhausts the refinement budget before the bracket reaches the tolerance. |

Each status view holds one `uint32`. Missing XYZ and depth are NaN, missing normals are zero,
and both field-of-view angles are NaN when the camera cannot be identified. Every submission
rewrites all supplied views. When normals are requested, nonfinite normals count as numerical
failures, as do normals shorter than `1e-12` on mask-passing pixels. A numerical failure makes
that pixel's XYZ and depth missing and clears `complete`. Omitting normals allows otherwise
usable geometry to be published at those pixels. A best-effort fit remains readable at a domain
endpoint or when the refinement limit is reached. Consumers can require `complete` before using
the geometry.

### Encoder and camera recovery

The encoder resizes the image with half-pixel antialiased bilinear sampling onto a patch grid
chosen from the token budget and image aspect ratio. DINOv2 uses bicubic position interpolation
with a 0.1 offset on nonnative grids. The default encoder uses 12 blocks with width 384 and six
heads. The decoder combines projected features from blocks 6 and 12 with normalized view-plane
coordinates. It has separate point, normal and mask heads. The class token supplies a log metric
scale. The heads are resized before geometry remapping.

`'reference'` uses the float32 blocked convolution, matrix and transposed-convolution kernels
that preceded the optimized path. In the transposed convolution, the matrix kernel adds bias
after accumulation. `'optimized'` changes the order of float32 arithmetic. It shares key and
value tiles across attention queries when the head shape and workgroup storage permit. It also
uses 4 × 4 Winograd tiles for eligible 3 × 3 decoder layers and folds each head's final 1 × 1
projection into the two preceding linear branches. The high-resolution branches then compute one
mask or three geometry channels per location. Selected encoder projections use wider tiles with
float32 accumulators. Decoder matrices use the 32 × 32 blocked kernel. The final head convolutions
fold the half-pixel bilinear taps into four filters on
the lower-resolution grid and apply the final learned bias after adding the two branches. Both modes retain the
same interpolation grid, camera fit and buffer layout. The optimized checkpoint regression test
requires the same validity mask and at most 0.5% relative depth error per valid pixel on its
256 × 192 input at token budgets of 300 and 400. Other inputs can put logits closer to the mask threshold or
make camera recovery more sensitive to rounding. Use `'reference'` to reproduce its float32 results.
Winograd combinations can overflow float32 for unusually large custom weights or activations even
when direct convolution is representable. Use `'reference'` for that numerical range.

Camera recovery uses a fixed 64 × 64 nearest sample on the GPU with source index
`floor(sampleIndex * inputSize / 64)` on each axis. The camera fit and publication share the
binary32 sigmoid mask predicate. The first accepted float32 logit has bit pattern `0x33c00001`.
Optimized mode stages the normalized samples once and scores the 25 coarse trial distances in
parallel. It retains the order for selecting a probe, the fallback search and the refinement bounds.

The fitter minimizes pinhole reprojection error. A fixed 64-lane reduction solves focal length
for each trial shift. The positive-depth domain spans normalized distances from `1e-6` to `128`
past the nearest sampled depth. If none of the 25 logarithmic probes yields a feasible focal
length, the fitter checks seven evenly spaced log-distance probes per coarse interval. It
then refines the best feasible probe with a log-distance bracket tolerance of `1e-4`. The squared relative orthogonal
component of the projection Jacobian must exceed `1e-10`, using centered moments weighted by
lateral projection strength. The GPU search uses the reference objective with a bounded
positive-depth domain. The reference implementation solves it on the CPU using
Levenberg–Marquardt. Publication reconstructs fitted depth as `(rawDepth - nearestRawDepth) + nearestFittedDepth`
and uses exponent-scaled arithmetic for metric depth and lateral coordinates.

For point-cloud analysis, compact XYZ and normals using `validity` and preserve source pixel
indices. `GPUPointCloudNeighborhoods` and `GPUPointCloudFeatures` can then compute local
descriptors. To build an image mesh, tessellate the valid pixels in the image plane with
`GPUDelaunayTessellation`, then lift triangle indices into the corresponding XYZ rows. Filter
triangles that cross depth discontinuities and keep the camera and validity status with the result.

{/* lens:GPUImageGeometryEstimate */}

## `GPUImageGeometryEstimateOperation`

Use `GPUImageGeometryEstimateOperation` when composing a `GPUGraph` with named values. Supply
the same grid, model, budgets, execution mode and shard layout. Each RGB entry names its `values` and optional
`validity` input. `weights.buffers` lists graph value names in layout order. Name the required
output and status ports with the same nesting as the contributor. Supply `output.normals` to
declare the optional normal output. The operation uses the formats and row counts listed above.

### Weights and resource limits

Use `getImageGeometryWeightLayout(model, maximumShardBytes)` to compute shard sizes and each
tensor's slot. The default shard limit is 16 MiB. Tensors start on 256-byte boundaries. Dense
matrices use [input, output] order, convolution retains OIHW and transposed convolution retains
IOHW. The default nine shards use 140,417,536 packed bytes, including alignment padding. The
weight layout is the same when `output.normals` is omitted.

The offline converter packs the [MoGe-2 ViT-S normal checkpoint](https://huggingface.co/Ruicheng/moge-2-vits-normal)
for the [Microsoft MoGe implementation](https://github.com/microsoft/MoGe). Both declare MIT.
The converter reads tensor storage without executing pickled code. It writes shards into a new
generation directory before atomically publishing the JSON layout. Load its `shardFiles` in
order and verify their `sha256` digests. Upload each shard to a packed `float32` storage view and
pass the views and layout together. The library and website require no bundled checkpoint.

```sh
python3 -I modules/analysis/test/gpu-raster/image-geometry/extract-moge-weights.py \
  path/to/moge-2-vits-normal.pt path/to/packed-moge
```

Construction preflights tensor shapes, aligned nonoverlapping ranges, binding sizes, launch
dimensions and peak logical live activation bytes. The peak excludes weights, caller ports and
allocator slack. The GPU spec compares intermediate stages and outputs with an independent
NumPy reference. Set `VITE_MOGE_WEIGHTS` to the extracted directory to opt in to its checkpoint
comparison. With the same setting, `yarn test-benchmarks gpu-image-geometry-estimate-bench.spec.ts`
runs `MOGETIME` at 256 × 192 with a token budget of 300. It compares the reference and optimized
modes with and without normals and isolates the selected encoder matrix tiles and camera fit for the no-normal
case. It interleaves configurations and reports median and range across warmed submissions. GPU
timestamps, when available, come from separate submissions. Decoder categories cover every pass
in each profile, including an `other` category for passes such as generating neck inputs.

To exercise mask agreement on camera imagery, place an optional `held-out-camera.jpg` next to the
local weight layout. The browser spec decodes the 1550 × 2048 frame to 384 × 512 and applies
the perception demo's centered crop and bilinear sampling to its 192 × 256 working grid.
It requires both valid and invalid pixels. The local validation frame is Argoverse 2 Sensor
validation log `02678d04-cc9f-3148-9f95-1ba66347dff9`, camera `ring_front_center`, timestamp
`315969908349927213`. The dataset is CC BY-NC-SA 4.0. The frame is a local test input and is excluded
from the package. [Argoverse 2 Sensor](https://www.argoverse.org/av2.html)

## `GPUImageHeightSurface`

Import `GPUImageHeightSurface` from `@luma-contributors/analysis/raster-analysis`. Add it with
`graph.add(new GPUImageHeightSurface(props))`. Choose `mode: 'nadir'` for a georeferenced height
regression band or `mode: 'oblique'` for a posed depth image and a bare-earth DEM. In both modes
the affine of `grid` governs placement and row order.

### Nadir predictions and band calibration

Supply a packed float32 `prediction` band with one score per cell, already aligned to `grid`.
The contributor converts the supplied scores to metres. Several canopy-height model releases
use non-commercial terms. Supply predictions from a model licensed for the intended use.
The package bundles no checkpoints or weights.

Each prediction, depth and DEM band accepts an optional packed `uint32` validity mask and
a float32 `calibration` view. Nonzero validity keeps a sample. Pack the three calibration words
with `getGPUImageHeightSurfaceBandParameterValues({scale, offset, noDataValue})`. The shader
compares the raw sample with the float32 nodata sentinel before applying scale and offset.
The defaults are one, zero and NaN respectively. A NaN sentinel disables finite sentinel
matching. Without `calibration`, supply calibrated samples and mark missing cells with
the validity mask or NaN. Use the calibration view for scale, offset and raw nodata.
Static band fields for these settings are rejected.

### Oblique depth and terrain

Supply `imageGrid` for the undistorted depth image and `terrain` in metres on `grid`. Pack
the perspective camera and inverse DEM affine with
`getGPUImageHeightSurfaceParameterValues(camera, grid)`. Use the actual image intrinsics after
any crop or resize. Camera axes are x right, y down and z forward. Use a right-handed planar
metre frame with world z up and the same vertical datum for camera and DEM. When the DEM
declares a CRS, its units must be metres and its authority must agree with the declared
camera frame authority. Camera rotation is scene-to-camera and uses the shared splat
correction for accepted nonorthonormal poses. Camera translation is localized before float32
packing. Rotated and sheared DEM affines are supported. Point pixels have footprints
centered on the sample.

Choose `depthKind: 'relative-inverse-z'` for a near-is-large `GPURasterMonocularDepth` prediction.
Supply 2–32 packed `uint32x2` rows as `anchors`, or set `groundControls` to discover them.
Each supplied pair is a row-major `[imagePixel, terrainCell]` correspondence for visible bare
ground. At least two supplied controls must survive masks, camera clipping and the check that
each ray meets its declared cell at positive depth. The fit is equal-weight affine least squares
in inverse optical-axis depth. The solver subtracts the minimum control prediction and scales by
the control span. That span must be finite, positive and normal in float32. The fitted slope and
each recovered inverse depth must be positive.

Choose `depthKind: 'metric-z'` for a band already calibrated to optical-axis depth in metres.
`GPUImageGeometryEstimate` can supply metric depth when its estimated intrinsics and depth
agree with the posed camera. Convert any upstream terrain-anchored Euclidean range to
optical-axis depth before using this route. Pass the upstream validity view with its band.
Set `inputComplete` to the upstream completeness port when available.

The oblique route samples pixel centers, assigns each usable projected point to a containing
DEM cell and subtracts that cell's terrain elevation. It keeps the largest height in the
cell. Cells without usable depth and terrain support are nodata. Terrain is piecewise constant.
Oblique projection leaves gaps and applies neither visibility filtering to the height scatter
nor interpolation. Terrain visibility is evaluated when discovering ground controls.

### Discover ground controls for relative inverse depth

Set `groundControls` on the oblique `relative-inverse-z` route. The explicit `anchors` input and
discovery are mutually exclusive. Supply an image-aligned packed `uint32` mask and packed
`float32` confidence plane, each with one value per pixel. A nonzero mask marks eligible ground.
Confidence must be finite and in `[0, 1]`. Depth and terrain use their usual validity and
calibration checks. Pack the two live float32 threshold words in `groundControls.parameters` with
`getGPUImageHeightSurfaceControlParameterValues`. `minimumConfidence` defaults to `0.5` and is
inclusive. `relativeDepthTolerance` defaults to `0.02` and accepts `2^-16` through `0.5`, inclusive.
It bounds `abs(fitted inverse camera z / DEM inverse camera z - 1)`.

Discovery traces eligible descending rays through the piecewise-constant DEM from the camera,
including terrain in front of the near plane. A control comes from the first visible cell top
within the camera depth interval. A higher cell entered from below blocks the ray. Visibility
is modelled within the DEM footprint. The walk evaluates positive-length cell intervals and
uses the half-open DEM cell convention to assign top intersections. It checks the owner of the
inclusive far-plane point when needed. A DEM hole, ambiguous or invalid traversal arithmetic,
or an exhausted `maximumSteps` budget can leave visibility unresolved. Float32 crossing ambiguity
can include an exact interior corner.

Set `tileColumns` and `tileRows` to partition DEM columns and rows. Each dimension is at most
its corresponding DEM axis and the product is 3–32. Each tile retains its two highest-confidence
visible pixels, breaking confidence ties by lower row-major image index. Discovery scores the
positive least-squares fit of the primary pixels and positive lines through pairs of candidates
from different tiles. A hypothesis uses the highest-confidence inlier from each tile and wins by
number of supported tiles, then by 16-bit quality
`floor(65535 * clamp(1 - mean((relativeResidual / tolerance)^2), 0, 1))`. A quality tie favours the
pooled fit, then pair order by ascending second candidate index and first candidate index.
Candidate indices list primaries by tile, then backups by tile. The winner is refitted by least
squares and controls outside tolerance are removed until stable. A fit requires at least three
controls and a strict majority of populated tiles. This bounded search can miss feasible fits
outside its candidate set and hypotheses.

Allocate one packed `uint32x2` row per tile in `groundControls.output.anchors`, ordered by tile row
then column. Accepted rows contain `[imagePixel, terrainCell]` in the supplied-anchor layout. Empty
and rejected rows contain `0xffffffff` in both words. Allocate one packed `uint32` word for
`groundControls.output.status.unresolvedCount`. It counts eligible rays whose visibility was
unresolved. A valid discovery fit can still write heights with a nonzero count, in which case
`output.status.complete` is zero and `output.status.approximation` is one. A failed fit writes
missing anchor pairs and nodata heights with both height status words zero. An input certificate
other than one also writes zero unresolved rays.

`maximumSteps` accepts 1–4096 and defaults to 512 terrain intervals per eligible ray, with one
possible additional far-plane owner check. The tile lattice, budget and view layouts are fixed
at construction. Rewrite the mask, confidence and threshold words between submissions, along
with the other live oblique inputs. Discovery uses 12 bytes per image pixel for candidate records
and four bytes per pixel for visibility flags, plus scratch for up to 64 tile candidates,
2,017 hypothesis keys and hierarchical reductions. Packed candidate addressing caps discovery
at `floor(2^32 / 3)` image pixels. Device storage binding, dispatch and 256-thread reduction
limits apply. `estimatedCommandNodeCount` includes the selected bands' normalization passes
and both discovery reduction hierarchies.

### Outputs and limits

Allocate distinct packed buffers for the outputs, disjoint from the inputs.

| Port | Layout and meaning |
| --- | --- |
| `output.heights` | One float32 height in metres per cell. Finite negative heights clamp to zero. Nodata is NaN. |
| `output.validity` | One uint32 per cell. One marks a usable height, including zero. |
| `output.status.complete` | One uint32. One when frame preparation succeeds, the optional input certificate equals one when supplied, and discovery reports zero unresolved rays when enabled. Coverage may be partial or empty. |
| `output.status.approximation` | One uint32. One on a successful oblique frame. |

Failed frame preparation or an input certificate other than one produces nodata in every
cell and zeroes both status words. Grid shapes, route and view topology are fixed at
construction. Rewrite input views, calibration words, camera parameters, anchors and the
optional completeness word between submissions. The camera record is checked on replay.
Each packed ray basis vector needs a normal, nonzero maximum component magnitude. The
absolute determinant after scaling each vector by that magnitude must exceed `2^-20`.

Each axis allows up to `2^23` samples and each grid has at most `2^32 - 1` cells before
device limits. Every packed data and scratch buffer must fit the device's storage binding
limit. An uncalibrated band with inferred validity also needs the raster neighborhood's
8 × 8 workgroup and two-dimensional dispatch to fit.

{/* lens:GPUImageHeightSurface */}

{/* parameters: GPUImageHeightSurface generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUImageHeightSurface` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUImageHeightSurface`.

- Packer: `getGPUImageHeightSurfaceBandParameterValues({
  scale = 1,
  offset = 0,
  noDataValue = NaN
}?)`, writes `GPU_IMAGE_HEIGHT_SURFACE_BAND_PARAMETER_LENGTH` (3) `float32` values.
- Packer: `getGPUImageHeightSurfaceControlParameterValues({
  minimumConfidence = 0.5,
  relativeDepthTolerance = 0.02
}?)`, writes `GPU_IMAGE_HEIGHT_SURFACE_CONTROL_PARAMETER_LENGTH` (2) `float32` values.
- Packer: `getGPUImageHeightSurfaceParameterValues(camera, grid)`, writes `GPU_IMAGE_HEIGHT_SURFACE_PARAMETER_LENGTH` (16) `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges

Parameter-buffer settings packed by `getGPUImageHeightSurfaceBandParameterValues({
  scale = 1,
  offset = 0,
  noDataValue = NaN
}?)`:

| Field | Type | Description |
|---|---|---|
| `scale` (optional) | `number` | - |
| `offset` (optional) | `number` | - |
| `noDataValue` (optional) | `number` | - |

Parameter-buffer settings packed by `getGPUImageHeightSurfaceControlParameterValues({
  minimumConfidence = 0.5,
  relativeDepthTolerance = 0.02
}?)`:

| Field | Type | Description |
|---|---|---|
| `minimumConfidence` (optional) | `number` | Minimum input confidence in [0, 1], inclusive. |
| `relativeDepthTolerance` (optional) | `number` | Threshold for abs(fitted inverse z / DEM inverse z - 1), in [2^-16, 0.5], inclusive. |

Parameter-buffer settings packed by `getGPUImageHeightSurfaceParameterValues`:

| Field | Type | Description |
|---|---|---|
| `viewMatrix` | `readonly number[]` | Column-major 4x4 rigid transform from the scene frame to camera space (x right, y down, z forward). Sixteen numbers. The upper 3x3 block must be a proper rotation within the validation tolerance. Packing corrects excess Gram error before float32 encoding. |
| `principalPoint` | `readonly [number, number]` | Pixel coordinates `[cx, cy]` of the camera-space origin, with half-integer pixel centers. |
| `kind` | `'perspective'` | - |
| `focalLength` | `readonly [number, number]` | Focal lengths `[fx, fy]` in pixels. |
| `near` | `number` | Nearest accepted centre depth; positive. |
| `far` | `number` | Farthest accepted centre depth. |

{/* /parameters */}

## `GPURasterSpatialSuperResolution`

Import `GPURasterSpatialSuperResolution` from `@luma-contributors/analysis/raster-analysis`.
Size the caller-owned output views with `getGPURasterSpatialSuperResolutionGrid(grid)`, pack
the live settings with `getGPURasterSpatialSuperResolutionParameterValues`, and add the
contributor with `graph.add(contributor)`. The contributor exposes the refined `outputGrid`
and a borrowed `outputBand` backed by `output.values` and `output.validity`.

Supply one packed float32 buffer band in physical units with scale one and offset zero.
`source.validity` and a raw `source.noDataValue` are optional. Nonfinite, masked and
raw-sentinel source samples are nodata. Use separate, disjoint destinations for the refined
float32 `values`, uint32 `validity` and `synthesized`, and one-row uint32 status ports.

### Refined grid and source centers

An area raster has refined dimensions `3 × width` and `3 × height`. Its source centers land at
`(3 × column + 1, 3 × row + 1)`. A point raster has dimensions `3 × (width − 1) + 1` and
`3 × (height − 1) + 1`, with source centers at `(3 × column, 3 × row)`. Divide both affine axis
vectors by three and keep the origin and CRS. This supports shear and either row direction.
Both input and refined affine determinants must be finite and nonzero. The refined grid omits
source overview and tile metadata. The output is bounded to 4,294,967,232 cells before device
storage and dispatch limits.

Every source center retains its original float32 word, including masked values, sentinels,
nonfinite values and NaN payloads. Its validity is evaluated separately and its synthesized
flag is zero. A usable inserted cell has synthesized one, including a bilinear-only value.
An invalid inserted cell carries a quiet NaN, with validity and synthesized both zero. Read
validity alongside the raw values.

### Bounded residual and replay

The bilinear baseline clamps to the source-center extent and requires valid samples at every
positive-weight tap. For an inserted cell, use the nearest source center and its corresponding
gain for the fine-cell phase. The eight phases are in row-major order over the 3 × 3 offsets
`(-1, 0, +1)` on each fine axis, omitting the center. Each axis contributes its centered second
difference `before + after − 2 × center` when both neighbors are in bounds and usable. Sum the
available axes and divide by eight. The GPU multiplies by the phase gain, clamps to the absolute
residual cap and adds the result to the baseline with finite float32 saturation. Constant fields
and affine ramps have zero curvature in exact arithmetic. Beyond the outer source centers, the
baseline clamps to the edge.

Pack eight gains in `[-1, 1]` and one nonnegative absolute cap in source units. Each packed
value must be zero or normal float32, with nonzero magnitude at least `2^-126`. A zero cap
selects bilinear interpolation. Replay can change the values, validity and packed parameters
while the grid, band metadata and view topology stay fixed.

`output.status.complete` reports whether the packed settings allowed evaluation of every cell.
Nodata coverage is carried by `output.validity`. Invalid live settings preserve the source-center
words and invalidate every inserted cell. `output.status.approximation` is one when the
settings are usable and the lattice has inserted locations. `output.synthesized` identifies
which inserted cells are usable on that replay.

### Optional reference comparison

Supply `reference.grid` with the refined dimensions, pixel interpretation, affine and CRS,
plus a co-registered fine band, its own packed parameters and report destinations. The
[raster reconstruction error report](./representation-error.md#gpurepresentationerrorreport)
accepts a tile side of 1–64 cells and applies its own tile, device and numerical limits. It
publishes per-tile and global maximum absolute error, RMSE, PSNR, signed bias, tolerance
exceedance counts and validity agreement. Replay can change the reference samples, any
reference validity values and the packed report parameters.

Inspect refinement and report completeness separately, along with the report's validity
and coverage. The report can fully classify the delivered band and its nodata regardless
of the refinement completeness word. Synthesized samples keep their provenance when a
reference is supplied. Learned model selection and real-image evaluation remain open.

{/* lens:GPURasterSpatialSuperResolution */}

{/* parameters: GPURasterSpatialSuperResolution generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterSpatialSuperResolution` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterSpatialSuperResolution`.

- Packer: `getGPURasterSpatialSuperResolutionParameterValues({
  coefficients,
  maximumAbsoluteResidual
})`, writes `GPU_RASTER_SPATIAL_SUPER_RESOLUTION_PARAMETER_LENGTH` (9) `float32` values.

Parameter-buffer settings packed by `getGPURasterSpatialSuperResolutionParameterValues({
  coefficients,
  maximumAbsoluteResidual
})`:

| Field | Type | Description |
|---|---|---|
| `coefficients` | `ArrayLike<number>` | Eight signed gains in [-1, 1], each encoded as zero or a normal float32. Read the 3 by 3 phase grid in row-major order, skipping its center. Phase coordinates are (-1, 0, +1) fine cells from the nearest source center. |
| `maximumAbsoluteResidual` | `number` | Maximum absolute correction in source units. Zero selects the bilinear baseline. |

{/* /parameters */}
