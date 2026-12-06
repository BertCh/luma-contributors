# Depth TSDF fusion and distance fields

Fuse depth into a bounded TSDF volume and derive surface or signed-distance outputs.

Import the public API from `@luma-contributors/analysis/raster-analysis`.

## `GPUDepthTSDFFusion`

`GPUDepthTSDFFusion` consumes a `GPURasterBufferBand<'float32'>` with row-major depths. Supply
`image: {width, height}` and intrinsics whose integer coordinates address pixel centres. Camera axes
are right, down and forward. Supply `cameraToWorld` as the shared 12-word row-major `[R | t]` and
`intrinsics` as the shared four-word `[fx, fy, cx, cy]`. Both accept packed GPU views or host
records. The shared pose tolerance applies. The top-left centre is (0, 0). Convert edge-origin
principal points with the shared `pixelEdgeToCentre` helper before binding them. Supply `depth` for
camera Z or `range` for ray lengths. Range is converted to Z through the sampled pixel's centre.
Optional band calibration and a raw nodata sentinel apply before using the band. Zero band validity
and NaN mark missing depth. Pass a producer's one-row `complete` as `inputComplete` to require
exactly `1` before fusion or reset. Omit the view when there is no upstream certificate to check.

Use `getGPUVolumeVoxelizationParameterValues` for the minimum-corner grid. The centre of voxel
`[column, row, layer]` is `origin + voxelSize * ([column, row, layer] + 0.5)`, addressed at `column
+ width * (row + height * layer)`. Use a local origin and keep grid placement and truncation fixed
through accumulation. Independently of pose and intrinsics, supply static `truncation` and
`maximumWeight`, or update their two-word `parameters` view with
`getGPUDepthTSDFFusionParameterValues({truncation, maximumWeight})` between submissions. Focal
lengths are in [2^-20, 2^20] pixels, principal-point magnitude is bounded by 2^20 pixels, and scene
origins and lengths used by the parameter validation are bounded by 2^60 metres. Both contributors
reject a frame that declares a non-metre scale.

Import persistent distance and weight views and optionally a packed float32x4 colour view `[red,
green, blue, colourWeight]`. Initialize weights to zero or submit with `reset: true` before reusing
the volume for another scene. Reserve `reset: true` for a graph that starts a fresh volume each time
it submits. Supply registered, pixel-aligned linear RGB as packed float32x3 rows when fusing colour.
The distance and colour averages apply the cap after the new measurement, so both still adapt at
saturation.

A cell beyond the measured surface by more than truncation gains no evidence. A front cell can gain
positive free-space evidence. Colour accumulates within the truncation band. The projected voxel
selects the nearest pixel centre, with half ties toward the increasing index and a half-open image
footprint. Near a pixel boundary, a truncation edge or zero signed residual, the shader
recomputes the relevant voxel geometry from the original grid corner, camera origin and
voxel index using the dyadic arithmetic shared with splat projection. Close to zero, the
published residual can use this recovery for axial depth and for range rays with both
normalized lateral slopes at most `2^-12` in magnitude. Other range rays use the ordinary
float32 range-to-axial conversion.
`output.validity` is derived from the persistent geometry. `status.count` records geometrical
updates and `status.invalidCount` counts eligible per-voxel lookups rejected for a malformed depth
or unusable prior. `status.complete` certifies the latest update under these rules. It does not
certify coverage of the whole scene. Bad settings or an incomplete input preserve prior state and
publish zero counts, including on reset submissions. `GPUSplatTSDFFusion` clears its voxel fields on
reset with valid settings even when its observation is incomplete.

### Relationship to splat TSDF fusion

Both classes perform projective axial TSDF fusion with capped weights. The raster contributor uses
the shared `cameraToWorld` pose, integer pixel centres, the live volume voxelization grid, and unit
observation weights. It adds band calibration, range and colour. The splat contributor consumes
world-to-camera, uses edge-origin pixel coordinates and its own voxel grid descriptor, supports
perspective and orthographic projection, and accepts splat raster products and per-pixel observation
weights. The headless fixture uses `pixelCentreToEdge` at the splat boundary and distinguishes the
two conventions at an off-axis pixel lookup.

### Surface and distance handoff

Add fusion to a `GPUCommandGraph`, then add `GPUVolumeIsosurface` with `grid:
getGPUDepthTSDFSurfaceGrid(volumeGrid.dimensions, placement)`, `values: fusionOutput.distances`,
`validity: fusionOutput.validity` and caller-owned mesh views. The adapter shifts the voxel corner
to its centre. The mesh branch needs at least two voxels on every axis and follows the existing mesh
status/overflow contract. The half-voxel shift must be exactly representable in float32. For other
placements, supply a rebased local origin and retain its scene translation separately. For live
placement, supply the isosurface parameter view packed by `getGPUVolumeIsosurfaceParameterValues`
from the same mapped placement. Cube eligibility requires all eight validity words, so partial scans
can leave open edges.

{/* parameters: GPUDepthTSDFFusion generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUDepthTSDFFusion` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUDepthTSDFFusion`.

- Packer: `getGPUDepthTSDFFusionParameterValues(settings)`, writes `GPU_DEPTH_TSDF_FUSION_PARAMETER_LENGTH` (2) `float32` values.

Parameter-buffer settings packed by `getGPUDepthTSDFFusionParameterValues`:

| Field | Type | Description |
|---|---|---|
| `truncation` | `number` | Positive truncation distance in metres along camera Z. |
| `maximumWeight` | `number` | Cap on the stored geometric and colour weights, applied after each average. At least one. |

{/* /parameters */}

## `GPUTSDFESDF`

Add `GPUTSDFESDF` after fusion with the same grid and its distance and validity views. It enumerates
zero centres and interpolates crossings between valid adjacent centres of opposite sign, using the
nearer endpoint to preserve small crossing offsets. The three crossing orientations are minimized
separately. Each uses a subvoxel search on its edge axis and two further one-dimensional
squared-distance passes. The integer squared distance and fractional remainder stay separate through
the inclusive radius check. This gives the Euclidean minimum within the selected band to the
discrete seeds, in float32 arithmetic. The sign comes from the fused TSDF at the query. Unknown
queries and observed queries without a seed in range publish NaN and zero validity. Distances below
2^-63 voxel units can underflow when squared. If squaring or scaling to metres collapses a nonzero
distance to zero, the query also publishes NaN and zero validity. The transform may cross unknown
cells, and its `approximation` flag identifies sampling of the continuous zero surface. A complete
bounded result can have zero valid rows. Bind `inputComplete: fusionOutput.status.complete` if a
failed latest integration should suppress ESDF output. With that view supplied, ESDF requires
exactly `1`. Omitting the view lets ESDF process the prior resident state.
