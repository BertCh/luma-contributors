# Splat analysis family: design and contract

Status date: 2026-11-27. A new family, `@luma-contributors/analysis/splat-analysis`, of analysis
contributors over 3D Gaussian splat scenes. Roadmap rows: SPL-01 to SPL-09 in
[roadmap.md](../../roadmap.md). This file is the contract every contributor in the family follows;
the [contributor contract](../../contributor-contract.md) still applies in full.

## 1. Why a family, and what luma.gl already has

Published `@luma.gl/engine/splats` (10.0.0-alpha.16) renders splats: `GPUSplatData` (decoded GPU
columns), `GPUSplatGraphRenderer`, picking, hierarchy and residency managers. It has no analysis
products: no depth, normal, dispersion, coverage, extraction or geospatial output. This family adds
only those. It does not render to a canvas, load files, decode formats or manage level of detail.

`@luma.gl/engine` may be imported by tests and examples only (AGENTS.md), so source files do not
import `GPUSplatData`. Instead the scene port below has exactly the decoded column layout of
`GPUSplatData`, so a test or application passes its columns straight in.

## 2. Scene port (`operations/splat-scene.ts`)

| Column | Format | Meaning |
| --- | --- | --- |
| `positions` | `float32x3` | Gaussian centres in the scene frame |
| `scales` | `float32x3` | Linear one-sigma lengths along the local axes (not log scales) |
| `rotations` | `float32x4` | Quaternion in `[w, x, y, z]` order, local to scene; normalized in the kernel |
| `opacities` | `float32` | Linear opacity in `[0, 1]` (not a logit) |
| `colors` | `float32x4` or `unorm8x4`, optional | RGBA; only the contributors that say so read it |
| `semanticIds` | `uint32`, optional | Class per splat; `0xffffffff` is "no class" |
| `mask` | `uint32`, optional | Input row filter, nonzero keeps the row (contract section 7) |

The covariance is `Sigma = R diag(s)^2 R^T` with `R` the rotation matrix of the normalized
quaternion. Each column is one packed view of the same row count (no chunked input in this version;
the class documentation says so). A row is **invalid** when a position, scale, rotation or opacity
is not finite, a scale is not positive, the quaternion has zero length, or the opacity is outside
`[0, 1]`. Invalid rows contribute nothing and are counted in `status.invalidCount`.

The scene frame is a local Cartesian frame in one length unit (for geospatial use: metres, east,
north, up, relative to a local origin so float32 keeps centimetre precision). Contributors take
`spatialContext` where the contract requires it and reject geographic degrees.

## 3. Camera (`operations/splat-camera.ts`)

Camera space is **x right, y down, z forward**. `viewMatrix` is column-major, scene to camera, and
must be a rigid transform. Pixel `(column, row)` covers `[column, column + 1) x [row, row + 1)`;
its centre is at `(column + 0.5, row + 0.5)`; row 0 is the top row.

| Kind | Projection of camera point `(x, y, z)` | Depth |
| --- | --- | --- |
| `perspective` | `u = fx x / z + cx`, `v = fy y / z + cy` | `z` |
| `orthographic` | `u = x / sx + cx`, `v = y / sy + cy` | `z` |
| `slice` | as orthographic, but the Gaussian is restricted to the plane `z = 0`, not projected | signed centre distance `z` |

The kind, `width` and `height` are compile-time. Everything numeric is per-frame, packed by
`getGPUSplatCameraParameterValues` into `GPU_SPLAT_CAMERA_PARAMETER_LENGTH` float32 words.

`getSplatNadirCamera(grid, {topElevation, bottomElevation})` returns the orthographic camera that
looks straight down on a north-up grid (`GPUSplatRasterGrid`: west and north edge, square cell size,
width, height; row 0 is the northern row): camera x is east, camera y is south, camera z is down,
pixel `(column, row)` is grid cell `(column, row)`, and `elevation = topElevation - depth`.

## 4. Frame (`GPUSplatFrame`): projection and tile binning

One contributor turns a scene and a camera into the two things every image-space product reads.

**Records**, `GPU_SPLAT_FRAME_RECORD_STRIDE = 8` float32 words per splat row:

| Word | Value |
| --- | --- |
| 0, 1 | 2D mean in pixels |
| 2 | depth (camera `z` of the centre; signed plane distance for a slice) |
| 3, 4, 5 | conic `A, B, C`: `Q(d) = A dx^2 + 2 B dx dy + C dy^2` for pixel offset `d` from the mean |
| 6 | amplitude: the opacity (times `exp(-z^2 / (2 Sigma_zz))` for a slice) |
| 7 | support radius in pixels; `0` means the row is culled |

Projection (perspective): `t = V mu` is the centre in camera space, `W` the rotation block of `V`,
`J = [[fx/tz, 0, -fx tx/tz^2], [0, fy/tz, -fy ty/tz^2]]`,
`Sigma2 = J W Sigma W^T J^T + lowPassVariance I`, conic `= Sigma2^-1`. Orthographic: `Sigma2` is the
upper-left 2x2 block of the camera-space covariance divided by the pixel sizes, plus the low pass.
Slice: with `P` the inverse camera-space covariance, the conic is the 2x2 block `P_xy` (in pixel
units, no low pass), the mean moves to `m_xy + P_xy^-1 P_xz m_z`, and the amplitude is multiplied by
`exp(-m_z^2 / (2 Sigma_zz))`. The support radius is `ceil(supportSigma sqrt(lambda_max(Sigma2)))`.
Defaults: `lowPassVariance = 0.3`, `supportSigma = 3`. A row is culled when it is masked, invalid,
outside `[near, far]` (not for a slice), has a non-positive determinant, or its support misses the
image.

The **alpha of a splat at a pixel position** `p` is
`alpha = min(GPU_SPLAT_MAXIMUM_ALPHA, amplitude exp(-Q(p - mean) / 2))` with
`GPU_SPLAT_MAXIMUM_ALPHA = 0.99`; a splat with `alpha < minimumAlpha` (default `1 / 255`) at that
position does not contribute. This is the published 3D Gaussian splatting compositing rule.

**Tile lists**: the image is cut into `tileSize` (default 16) pixel tiles, row-major.
`tileOffsets` (`tileCount + 1` words) and `pairRows` (`pairCapacity` words) form a CSR: tile `t`
lists the splat rows whose support touches it, in ascending depth, ties by ascending row. A row with
mean `(mx, my)` and radius `r > 0` is listed in tile columns
`floor(max(mx - r, 0) / tileSize)` to `min(floor((mx + r) / tileSize), tileColumns - 1)` and the
same range of tile rows from `my`; it is culled when `mx + r < 0`, `mx - r >= width`,
`my + r < 0` or `my - r >= height`. The list is conservative: a listed row may have no pixel in
the tile where its alpha reaches `minimumAlpha`.
`status.count` is the number of pairs written, `status.requiredCount` the number needed,
`status.overflow` is one when pairs were dropped. Every consumer of a frame takes the frame status
and reports the loss as `candidateOverflow` in its own status (contract section 9).

## 5. Compositing (`operations/splat-composite-nodes.ts`, internal)

One internal node builder runs one invocation per pixel (or per query position), walks the tile's
list in order and calls product WGSL:

```
T = 1
for each listed row with alpha >= minimumAlpha at this position:
  weight = T * alpha          // blending weight of this splat
  visit(row, alpha, weight, T, depth)
  T = T * (1 - alpha)
  stop when T < GPU_SPLAT_TRANSMITTANCE_FLOOR (1e-4)
opacity = 1 - T
```

The walk is bounded by a named per-tile cap; a tile whose list is longer sets the product's
`candidateOverflow`. Slice products use the same builder without ordering or termination.
A product is "valid" at a pixel when `opacity >= minimumOpacity` (per-frame, product default
documented per class).

## 6. Products

Image-space (take a frame; raster outputs are packed `width * height` views, row-major, row 0 on
top, each with a `validity` raster):

| Class | Result |
| --- | --- |
| `GPUSplatCoverage` | accumulated opacity `1 - T`, transmittance `T`, projected density `sum alpha`, contributing count |
| `GPUSplatDepth` | expected `sum w d / sum w`; median (depth of the splat where `T` first falls to `0.5` or below); first surface (where accumulated opacity first reaches `firstSurfaceOpacity`); maximum-weight depth. Per-splat depth is the centre depth or the ray-maximum depth `t* = d^T P (mu - o) / (d^T P d)` |
| `GPUSplatNormals` | from covariance (shortest axis, turned toward the camera, blended by weight) or from a depth raster (differences of unprojected neighbours); camera or scene space |
| `GPUSplatDepthVariance` | weighted depth variance and standard deviation, the 16 to 84 percent depth interval, surface layer count, and a per-pixel ambiguity word (low opacity, floater in front, several surfaces, high dispersion) |
| `GPUSplatAttributeRaster` | weight-blended value of any per-splat attribute, the dominant contributing row, and its semantic class |
| `GPUSplatContribution` | per splat: summed blending weight, visible pixel count, maximum weight; a prune mask |
| `GPUSplatOrthomosaic` | georeferenced RGBA from a nadir frame |
| `GPUSplatToDSM` | elevation raster from a nadir frame (`topElevation - depth`), surface choice as for depth |
| `GPUSplatViewshed` | per target position: transmittance from the frame's viewpoint (or direction, for an orthographic frame, which makes it a shadow test) and a status code |
| `GPUSplatElevationProfile` | per station along a path: elevation, opacity and dispersion from a nadir frame, evaluated at the exact station position |
| `GPUSplatCrossSection` | field on a plane from a slice frame: density, occupancy `1 - prod (1 - alpha)`, blended colour |

Raster and scene space (no frame):

| Class | Result |
| --- | --- |
| `GPUSplatDepthToPointCloud` | unprojects a depth raster to compact scene-space points |
| `GPUSplatToPointCloud` | draws points from the Gaussians (Philox, registered purpose) |
| `GPUSplatToVoxelGrid` | density, occupancy and count on a regular 3D grid |
| `GPUSplatTSDFFusion` | integrates one depth raster into a truncated signed distance grid |
| `GPUSplatToMesh` | isosurface triangles of a voxel field, capacity-bounded |
| `GPUSplatVoxelMerge` | one moment-matched Gaussian per occupied voxel (level of detail) |
| `GPUSplatChangeDetection` | difference of two aligned captures' rasters with a level of detection from both dispersions |
| `GPUSplatTransform` | similarity transform of a scene (georeferencing) |
| `GPUSplatSelection` | row mask from a box, sphere, opacity, size and class filter |
| `GPUSplatShapeStatistics` | per splat: normal, sorted scales, planarity, linearity, sphericity, volume, flags |

Not built here because existing contributors already consume the outputs: slope, aspect, curvature,
flow and terrain viewshed over the DSM (`gpu-terrain`), raster profile and zonal statistics
(`raster-analysis`), ground filtering and registration of centres or extracted points
(`pointcloud-analysis`). The API page shows these as worked compositions.

### Gaussian-space analysis (no rendering)

These read the Gaussian parameters themselves. Neighbour lists are not rebuilt here: the existing
`GPUPointCloudNeighborhoods` takes `scene.positions` unchanged, and its output is the
`GPUSplatNeighborsPort` (`operations/splat-neighbors-port.ts`) the classes below read.

| Class | Result |
| --- | --- |
| `GPUSplatShapeStatistics` | elongation and flattening (linearity, planarity, sphericity), normal, volume, flags (listed above) |
| `GPUSplatPrincipalAxes` | covariance eigenvalues (the squared scales, sorted), the three principal axes in the scene frame, and the six unique covariance entries, as plain columns for the matrix and dataframe contributors |
| `GPUSplatOverlap` | per neighbour pair: the Bhattacharyya coefficient of the two Gaussians; per splat: its largest overlap and summed overlap (redundancy) |
| `GPUSplatDensity` | per splat: the field of the other Gaussians at its centre, `sum_j opacity_j exp(-0.5 (mu_i - mu_j)^T Sigma_j^-1 (mu_i - mu_j))`, and the neighbour count per unit volume |
| `GPUSplatOutlierDetection` | per splat: a floater or isolated-splat flag with its reasons (far from neighbours by a robust distance score, low surrounding field, no overlap, oversized, near-transparent) |
| `GPUSplatClustering` | connected components of the neighbour graph under a link rule (distance, overlap, and optional colour, class and normal agreement), with a minimum cluster size |
| `GPUSplatSimplify` | merges splats that share a key (cluster labels, or voxel and quantized colour and normal) into one moment-matched Gaussian |

The Bhattacharyya coefficient of Gaussians `(mu_1, Sigma_1)` and `(mu_2, Sigma_2)`, with
`Sigma = (Sigma_1 + Sigma_2) / 2`, is
`exp(-1/8 (mu_1 - mu_2)^T Sigma^-1 (mu_1 - mu_2)) * sqrt(sqrt(det Sigma_1 det Sigma_2) / det Sigma)`:
1 for identical Gaussians, falling to 0 as they separate or differ in shape.

Registration of two captures is a composition, not a new solver: `GPUPointCloudICP` on centres (or
on points from `GPUSplatToPointCloud`) gives the rigid transform, `getSplatSimilarityFromMatrix`
converts it, and `GPUSplatTransform` applies it to positions, scales and rotations.

### Ray queries (arbitrary rays, not one camera)

A frame answers questions along the rays of one camera. Arbitrary rays (two positions anywhere, a
scanner, a hemisphere of directions per point) walk a 3D grid of splat lists instead.

`GPUSplatRayGrid` builds the lists (`operations/splat-ray-grid-port.ts`): cell `c` lists, in
ascending row order, the rows whose support box touches it. The support box of a row is its centre
plus and minus `supportSigma sqrt(Sigma_kk)` on each axis `k` (the bounding box of its
`supportSigma` ellipsoid); cell ranges use the same floor and clamp rule as tiles.

A ray is `r(t) = o + t d` with unit `d`, on `[tMin, tMax]`. With `P = Sigma^-1`,
`a = d^T P d`, `b = d^T P (mu - o)`, `c = (mu - o)^T P (mu - o)`:

- the ray is closest to the Gaussian, in its own metric, at `t* = b / a`, where the squared
  Mahalanobis distance is `m2 = c - b^2 / a`;
- the splat's **response** on the ray is `alpha = min(0.99, opacity exp(-m2 / 2))`, placed at `t*`.
  It contributes when `tMin <= t* <= tMax`, `m2 <= supportSigma^2` and `alpha >= minimumAlpha`.
  This is the maximum-response model of 3D Gaussian ray tracing; for an orthographic frame without
  low pass it equals the frame's alpha, because minimizing the quadratic along the ray is the same
  as projecting the Gaussian;
- ordered products composite the responses in ascending `t*` (ties by row) with the rule of
  section 5; transmittance `prod (1 - alpha)` does not depend on order;
- the **density integral** along the ray is
  `sum_i opacity_i exp(-m2_i / 2) sqrt(pi / (2 a_i)) (erf((tMax - t*_i) sqrt(a_i / 2)) - erf((tMin - t*_i) sqrt(a_i / 2)))`.

The walk visits the cells the ray crosses in order of `t`, and in each cell considers the listed
rows whose `t*` lies in that cell's parameter interval, so every row is seen once, in the cell that
contains its response point (which lies inside its support box whenever it contributes).

| Class | Result |
| --- | --- |
| `GPUSplatRayGrid` | the 3D cell lists |
| `GPUSplatRaycast` | per ray, any of: surface hit distance (expected, median, first surface, maximum weight), hit row, opacity and transmittance over the segment, density integral. Covers ray intersection, ray integral, transmittance between two positions, and batches of thousands of rays |
| `GPUSplatSimulateLiDAR` | a scanner model: rays from a sensor pose and scan pattern, range with noise and dropout, first and last returns, as a point cloud |
| `GPUSplatSkyViewFactor` | per position: the cosine-weighted fraction of the upper hemisphere not blocked by the scene |
| `GPUSplatSolarExposure` | per position: summed transmittance toward a list of sun directions with weights (sunlit time or irradiance), with a host helper for sun directions |

## 7. Rules particular to this family

- Float32 only. Positions are local; a scene far from its origin is the caller's error to fix with
  `GPUSplatTransform`, and the class documentation says so.
- No contributor reads back. Counts come from published `GPUReduction`, `GPUScan`, `GPUCompaction`
  and `GPUSort`, or the `analysis-core` helpers built on them.
- Sums that many threads write (per-splat contribution, voxel scatter) use the fixed-point
  accumulator, so results do not depend on thread order.
- Every loop over a tile list, a footprint or a neighbourhood has a named cap, validated at
  construction, and reports truncation in status.
- Shared quaternion and covariance WGSL lives in `operations/splat-covariance-wgsl.ts`; do not copy
  it into a contributor.
- A product never certifies a result built from a truncated frame: frame overflow and tile-cap
  overflow both reach the product's `candidateOverflow`.

## 8. Tests

Tests live in `modules/analysis/test/gpu-splat/`. The reference is
`reference/splat-reference.ts`: a float64, brute-force (no tiles, global depth sort) implementation
of sections 2 to 6, written from this document and not from the GPU code. Each contributor has:

- a headless spec comparing GPU output with the reference on small fixed scenes, with stated
  tolerances, including one edge case (empty scene, culled splat, overflow, or invalid row);
- at least one hand-derived closed form that a plausible wrong implementation fails. Examples: one
  isotropic Gaussian facing the camera has centre alpha equal to its opacity and expected depth
  equal to its centre depth; two opaque parallel sheets at depths 2 and 5 with opacities 0.4 and
  0.9 have expected depth `(0.4*2 + 0.6*0.9*5) / (0.4 + 0.54)` and median depth 5; an anisotropic
  splat rotated 90 degrees about z swaps its conic `A` and `C`;
- a node spec for construction: named limits, wrong formats, aliasing, snapshot of props;
- a kernel-audit case at its maximum shape, with rejection companions.

## 9. Decisions taken during the implementation pass

The sections above are the design the streams started from. Two cross-stream reviews (six reviewers
each, reading between files of different authors) changed the following. Where this section and an
earlier one disagree, this section and the code win.

**Camera and frame**

- The packed camera has two more meaningful words: word 22 is one when a nadir camera carries a scene
  elevation cutoff and word 23 is that bottom elevation. The frame culls on scene elevation
  (inclusive at the bottom plane), not on rounded camera depth, so a row at the bottom elevation of a
  grid far from the origin is neither lost nor admitted from below. The nadir camera also carries the
  residuals of the principal point so that cell edges are exact at large grid coordinates (the first
  version placed rows up to 0.8 of a cell off at UTM-scale coordinates).
- The frame exposes a compensated scene-to-camera point transform and a numerator-first pixel
  coordinate; viewshed, normals, fusion and unprojection use them instead of private copies.
- One rotation matrix, `getSplatRotationMatrix` in `operations/splat-covariance-wgsl.ts`, with a host
  twin. A diagonal lane inside the cancellation band (unequal pairs of squares that cancel exactly,
  for example `[w, x, y, z] = (1, 5, 5, 7)`) is computed from the original words; every other lane
  keeps the plain expression bit for bit.
- A consumer validates the frame's original status map, not a narrowed copy. The helper that does
  this is internal.

**Compositing**

- The walk carries remaining transparency as two float32 words and exposes to product hooks: the
  two-word transparency after the visit, the two-word visit weight with one ordering predicate, and
  one predicate for "accumulated opacity has reached threshold t". Every product decides validity,
  first-surface and median crossings and maximum-weight winners with these and nothing else.
- The alpha cap is decimal 0.99 in the image walk and the ray walk: the capped alpha and its
  complement 0.01 are one two-word pair, a packed threshold equal to `float32(0.99)` means decimal
  0.99, and a threshold of one or more is unreachable by a finite list.
- A visit with zero weight is never a surface. A nonpositive perspective depth is not an observation.
- `firstSurfaceOpacity` is the one name for the first-surface threshold and defaults to 0.5
  (`GPU_SPLAT_DEFAULT_FIRST_SURFACE_OPACITY`) in every class. `minimumOpacity` defaults to 1/255 and
  is the final validity gate of every selected depth, elevation and ordered ray result.

**Status and hand-offs**

- Scalars live in `output.status`; per-row words are `rowStatus` or `targetStatus`. `count` is a live
  prefix length and nothing else; other tallies have semantic names (`validCount`, `keptCount`,
  `clusterCount`, `changedCount`, `invalidDepthCount`, `firstReturnCount`, ...). `invalidCount` counts
  unmasked scene rows that fail the row validity rule.
- A public status type promises only fields the class writes; a writable status map with any other
  field is refused at construction. An upstream status map supplied to a consumer is read once per
  property; every loss or certificate field on it is either bound and read on the GPU or refused at
  construction, never dropped.
- Loss travels through optional inputs on the consumer: group status into simplification, density row
  flags into outlier detection, field status into meshing, validity and loss companions of normal,
  colour and weight rasters, target validity and status into the viewshed, station count and status
  into the profile, per-band status into change detection.
- `GPUSplatDepth` has a typed port: each raster carries its depth kind (camera z, range, elevation),
  its statistic, sampling mode, camera, validity and loss status, and consumers check what they need
  (change detection refuses two different statistics).
- Masks are conservative and carry no provenance; a mask output is named `mask`. Compact scene outputs
  write a full-capacity `mask` and NaN positions outside the live prefix; point outputs write NaN for
  invalid rows and the tail, so a replay with fewer rows cannot resurrect old ones and existing
  point-cloud contributors skip the holes.
- Per-frame numbers are parameter data. No threshold, pose or count that can change between
  submissions is compiled into a shader.

**Scope added during the pass**

- Gaussian-space analysis and ray queries (section 6) were added after the first wave, with two
  lead-written ports: the neighbour list port (`operations/splat-neighbors-port.ts`, written by the
  existing `GPUPointCloudNeighborhoods` on `scene.positions`) and the ray grid port
  (`operations/splat-ray-grid-port.ts`), whose status carries `candidateOverflow`, `unresolvedCount`
  and `complete`.
- Registration of two captures is a composition, not a class: `GPUPointCloudICP` on sampled points,
  host helpers, then `GPUSplatTransform`.

**Float32 limits that are documented, not fixed**

Fixes for extreme magnitudes had to leave ordinary results bit-identical; where that was not possible
the class reports loss or documents its domain. The classes' TSDoc and the roadmap (SPL-14) list them:
the inverse of a packed camera with sub-epsilon shear at very small pixel sizes, unprojection far from
the origin, exact tangency of an eye with a covariance plane, thin Gaussians whose scale ratio
approaches float32 resolution in overlap, density and voxel support, nearly axis-parallel rays below
`2^-126`, and density tails at scales near `2^100`.

## 10. References

- Kerbl, Kopanas, Leimkühler, Drettakis (2023), 3D Gaussian Splatting for Real-Time Radiance Field
  Rendering: projection, tile binning, compositing rule, `0.3` low pass, `0.99` alpha cap.
- Zwicker, Pfister, van Baar, Gross (2001), EWA Volume Splatting: the Jacobian approximation.
- Huang et al. (2024), 2D Gaussian Splatting; Zhang et al. (2024), RaDe-GS; Yu et al. (2024),
  Gaussian Opacity Fields: expected and median depth, ray-maximum depth, normals from the shortest
  axis, opacity-field extraction.
- Curless and Levoy (1996), A Volumetric Method for Building Complex Models from Range Images:
  truncated signed distance fusion. Lorensen and Cline (1987), Marching Cubes.
- Wheaton, Brasington, Darby, Sear (2010), Accounting for uncertainty in DEMs from repeat
  topographic surveys: level of detection for a difference of surfaces.
