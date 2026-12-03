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

Each axis accepts 1 to 1024 pixels. Device limits can lower the usable dimensions, model size or
token budget. Grid, device, model, budgets, weight layout and view topology are fixed at
construction. RGB, masks and weight buffer contents can change between submissions.

### Output views

Allocate the following caller-owned views. The image grid preserves the input's top-to-bottom,
row-major pixel order. XYZ uses a local camera frame with X right, Y down and Z forward.

| Port | Layout and meaning |
| --- | --- |
| `output.pointMap` | `float32x3` per pixel. The model estimates a metric scale for the image. |
| `output.depth` | `float32` per pixel. The Z component of `pointMap`. |
| `output.normals` | `float32x3` per pixel. Unit camera-space normals on valid pixels, zero otherwise. |
| `output.validity` | `uint32` per pixel. One for finite, positive-depth geometry that passes the learned mask and has a finite learned normal of length at least `1e-12`. |
| `output.fieldOfView` | One `float32x2` row with horizontal and vertical angles in degrees for a centered, undistorted pinhole camera. |
| `output.cameraBoundary` | One `uint32` row. One when a settled camera fit selects a shift-domain endpoint. |
| `output.status.complete` | One when the camera converges within its bounds, at least one pixel is usable and publication has no numerical failure. |
| `output.status.approximation` | One when the bounded search publishes a camera fit. |
| `output.status.converged` | One when the fit lies in the domain interior and the log-distance bracket meets the tolerance. |
| `output.status.iterationCount` | Executed ternary refinements. Initial and fallback probes are excluded. Invalid RGB yields zero. |
| `output.status.iterationLimitReached` | One when a best-effort fit exhausts the refinement budget before the bracket reaches the tolerance. |

Each status view holds one `uint32`. Missing XYZ and depth are NaN, missing normals are zero,
and both field-of-view angles are NaN when the camera cannot be identified. Every submission
rewrites all views. A mask-passing pixel with a shorter normal yields missing XYZ and depth and
a zero normal, and clears `complete`. A best-effort fit remains readable at a domain endpoint or when the
refinement limit is reached. Consumers can require `complete` before using the geometry.

### Encoder and camera recovery

The encoder resizes the image with half-pixel antialiased bilinear sampling onto a patch grid
chosen from the token budget and image aspect ratio. DINOv2 uses bicubic position interpolation
with a 0.1 offset on nonnative grids. The default encoder uses 12 blocks with width 384 and six
heads. The decoder combines projected features from blocks 6 and 12 with normalized view-plane
coordinates. It has separate point, normal and mask heads. The class token supplies a log metric
scale. The heads are resized before geometry remapping.

Camera recovery uses a fixed 64 × 64 nearest sample on the GPU with source index
`floor(sampleIndex * inputSize / 64)` on each axis. The camera fit and publication share the
binary32 sigmoid mask predicate. The first accepted float32 logit has bit pattern `0x33c00001`.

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
the same grid, model, budgets and shard layout. Each RGB entry names its `values` and optional
`validity` input. `weights.buffers` lists graph value names in layout order. Name all output and
status ports with the same nesting as the contributor. The operation declares the formats and
row counts listed above.

### Weights and resource limits

Use `getImageGeometryWeightLayout(model, maximumShardBytes)` to compute shard sizes and each
tensor's slot. The default shard limit is 16 MiB. Tensors start on 256-byte boundaries. Dense
matrices use [input, output] order, convolution retains OIHW and transposed convolution retains
IOHW. The default nine shards use 140,417,536 packed bytes, including alignment padding.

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
comparison.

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
Supply 2–32 packed `uint32x2` rows as `anchors`. Each pair is a row-major
`[imagePixel, terrainCell]` correspondence for visible bare ground. At least two controls
must survive masks, camera clipping and the check that each ray meets its declared cell
at positive depth. The fit is equal-weight affine least squares in inverse optical-axis depth.
The solver subtracts the minimum control prediction and scales by the control span. That
span must be finite, positive and normal in float32. The fitted slope and each recovered
inverse depth must be positive.

Choose `depthKind: 'metric-z'` for a band already calibrated to optical-axis depth in metres.
`GPUImageGeometryEstimate` can supply metric depth when its estimated intrinsics and depth
agree with the posed camera. Convert any upstream terrain-anchored Euclidean range to
optical-axis depth before using this route. Pass the upstream validity view with its band.
Set `inputComplete` to the upstream completeness port when available.

The oblique route samples pixel centers, assigns each usable projected point to a containing
DEM cell and subtracts that cell's terrain elevation. It keeps the largest height in the
cell. Cells without usable depth and terrain support are nodata. Terrain is piecewise constant.
Oblique projection leaves gaps and performs no terrain occlusion or interpolation.

### Outputs and limits

Allocate distinct packed buffers for the outputs, disjoint from the inputs.

| Port | Layout and meaning |
| --- | --- |
| `output.heights` | One float32 height in metres per cell. Finite negative heights clamp to zero. Nodata is NaN. |
| `output.validity` | One uint32 per cell. One marks a usable height, including zero. |
| `output.status.complete` | One uint32. One when frame preparation succeeds and the optional input certificate equals one. Coverage may be partial or empty. |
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
8 × 8 workgroup and two-dimensional dispatch to fit. The oblique fit has a fixed control
cap and no iteration budget.

{/* lens:GPUImageHeightSurface */}

{/* parameters: GPUImageHeightSurface generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUImageHeightSurface` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUImageHeightSurface`.

- Packer: `getGPUImageHeightSurfaceBandParameterValues({
  scale = 1,
  offset = 0,
  noDataValue = NaN
}?)`, writes `GPU_IMAGE_HEIGHT_SURFACE_BAND_PARAMETER_LENGTH` (3) `float32` values.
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

Parameter-buffer settings packed by `getGPUImageHeightSurfaceParameterValues`:

| Field | Type | Description |
|---|---|---|
| `viewMatrix` | `readonly number[]` | Column-major 4x4 rigid transform from the scene frame to camera space (x right, y down, z forward). Sixteen numbers. The upper 3x3 block must be a proper rotation within the validation tolerance. Packing corrects excess Gram error before float32 encoding. |
| `principalPoint` | `readonly [number, number]` | Pixel coordinates `[cx, cy]` of the camera-space origin. |
| `kind` | `'perspective'` | - |
| `focalLength` | `readonly [number, number]` | Focal lengths `[fx, fy]` in pixels. |
| `near` | `number` | Nearest accepted centre depth; positive. |
| `far` | `number` | Farthest accepted centre depth. |

{/* /parameters */}
