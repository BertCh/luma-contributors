# Representation conversion matrix

GN-REP source audit for the 2026-12-02 staging checkout. Rows marked **staged** describe source
visible in a concurrent stream. Their exports and central verification may still be pending.
The matrix covers operations that materialize a different spatial representation, plus adjacent
routes whose intermediate layout is needed to use a conversion. It groups wrappers, recipes,
and CPU twins with their underlying routes. Same-representation measurements, classification,
rendering, and ordinary band arithmetic are outside the matrix.

## Reading the layouts

- `f32`, `u32`, and `i32` are packed 4-byte rows. `f32x2` / `u32x2` are 8 bytes, `f32x3` /
  `u32x3` are 12, `f32x4` / `u32x4` are 16, and `unorm8x4` is 4. These are storage strides,
  distinct from WGSL's alignment for an array of `vec3`. Offsets count logical rows in their
  named plane and include terminal entries when the port is an offset list.
- A raster buffer uses `column + width * row`. For area pixels, evaluate the pixel-to-world
  affine at `(column + 0.5, row + 0.5)` for a cell center. For point pixels, the integer indices
  already denote centers. Keep the raster's own row direction. A regular volume uses
  `x + nx * (y + ny * z)` and must specify whether its origin is a cell corner or lattice point.
- CRS metadata describes the coordinates already stored. Local scene XYZ, camera-relative XYZ,
  and projected XYZ require distinct frame identities. Keep the vertical datum and payload
  unit separately from horizontal coordinates. Carry camera sampling, model normalization,
  and other operation-specific parameters with the port.
- The readable prefix of a compact port is given by its count, with separate counts for each
  independent row domain. Carry any `requiredCount`, `overflow`, `candidateOverflow`,
  `approximation`, and `complete` evidence supplied by the producer. A validity flag is per row
  and has nonzero polarity. A coverage bitfield, no-data key, or zero count needs the adapter
  prescribed by its producer. Apply both rules when a result has a sentinel and a validity view.
- **Exact** means the declared discrete rule or storage transfer is preserved, conditional on
  eligible inputs, sufficient capacity, and the operation's documented numeric precision.
  **Bounded** means a stated geometric or numeric budget applies to the conversion.
  **Lossy** includes sampling, fitting, aggregation, or interpolation with no general inverse
  or error guarantee. Fidelity is about the stated conversion, independent of completeness.

## Gaussian splats, image products and point samples

The common `GPUSplatScene` input has one row per Gaussian, with `f32x3` centers and linear
one-sigma lengths, `f32x4` rotations **WXYZ**, `f32` linear opacity, and optional `f32x4` or
`unorm8x4` colors and `u32` mask and semantic IDs. A mask zero excludes a row. Invalid unmasked
geometry is excluded, and `0xffffffff` means no semantic ID. XYZ uses a common linear scene unit.
`GPUSplatFrame` projects or restricts this scene into camera pixels and emits per-tile offsets,
source row lists and packed projected conics. Consumers need the camera parameters, frame size,
and tile/projection loss diagnostics. See the [splat analysis API](../docs/api/splat-analysis.md).

| Converter | Input → output and empty values | Frame and units | Fidelity |
| --- | --- | --- | --- |
| `GPUSplatToPointCloud` | Scene → `f32x3` positions with `u32` source rows and validity, optional color in the original format and `f32` weight. Fixed slots and compact tails hold NaN XYZ, `0xffffffff` source row and zero validity/attributes. | Same scene XYZ and units. Weight is opacity divided by samples per splat. | Lossy truncated-Gaussian sampling. Center-only mode copies eligible centers. |
| `GPUSplatDepth` | Frame → one or more row-major `f32` depth products, each with `u32` validity. Invalid depth is zero. | Camera sampling and depth statistic travel in the raster port. Camera-axis Z and ray range are different quantities, both in scene length units. | Lossy visible-surface statistic. |
| `GPUSplatToDSM` | Nadir frame and source splats → row-major `f32` elevation and optional opacity/height range, `u32` validity. Unsupported cells are zero with validity zero. May expose a `GPUElevationRaster` with caller-supplied grid and datum. | Scene XY on a north-up nadir grid. Height and range are scene Z lengths. | Lossy. Projects visible surfaces and occludes hidden ones. |
| `GPUSplatOrthomosaic` | Nadir frame plus source RGBA → `f32x4` linear colors, optional packed `u32` color, `u32` validity. Missing colors are zero-filled. | Nadir pixel centers on the caller's grid, local scene XY. Color is unitless. | Lossy compositing and optional 8-bit packing. |
| `GPUSplatCrossSection` | Slice frame → `f32` field density/occupancy, optional `f32x4` color, `u32` validity, source/class IDs and count. Empty density/occupancy and count are zero. Missing IDs are `0xffffffff`. | Slice pixels map into a plane in local XYZ. A vertical section uses distance along the transect and elevation. | Lossy sampled section. |
| `GPUSplatCoverage` | Frame → pixel `f32` opacity, optional transmittance/alpha sum and `u32` count/validity. Empty walks have unit transmittance and zero opacity, alpha sum and count. | Camera pixel lattice. The optical quantities are unitless. | Lossy compositing. |
| `GPUSplatAttributeRaster` | Frame plus row-aligned `f32` through `f32x4` attributes and optional source classes → same-format values, `u32` diagnostic flags, optional value-validity, `u32` dominant IDs and `f32` class weight. Missing values are zero and missing IDs `0xffffffff`. Use the separate `valueValidity` as a raster mask. | Camera pixel lattice. The attribute unit comes from the source. | Lossy blending and dominant-row selection. |
| `GPUSplatDepthVariance` | Frame → `f32` variance, standard deviation and depth interval as requested, optional `u32` layer count and ambiguity flags, with `u32` validity. Invalid pixels have validity zero and may still carry ambiguity flags. | Camera pixel lattice and matching depth sampling. Variance uses squared scene lengths; standard deviation and interval use scene lengths. | Lossy reduction of contributing depths. |
| `GPUSplatNormals` | Frame plus scene covariances, or `f32` depth / `u32` validity and camera → `f32x3` unit normals with `u32` validity. Invalid normals are zero. | Camera pixel lattice. Normals are in caller-selected scene XYZ or camera right/down/forward axes. | Lossy covariance blend or depth derivative. |
| `GPUSplatDepthToPointCloud` | Row-major `f32` **camera-Z** depth, `u32` input validity, and camera → packed `f32x3` scene positions. Fixed mode requires `u32` `validity` and omits `ids`. Compact mode requires `u32` `ids` containing original row-major pixel indices and omits `validity`. Read compact IDs through `status.count`. XYZ holes and compact tails contain NaN. Both modes can gather `f32x3` normals and `f32x4` RGBA, with zero-filled absent attributes and optional per-attribute validity. | Perspective input uses positive camera Z, and orthographic input can use signed camera Z. Output is scene XYZ in scene length units. | Exact declared back-projection of usable samples to float32 precision. A depth image already omits occluded surfaces. |
| `GPUSplatSimulateLiDAR` | Scene plus rays or a ray grid → fixed `f32` ranges/intensities, `f32x3` hit positions, `u32` return counts/validity, and optional last-return or source rows. Missing float results are NaN. | Input pose, direction and output positions share a scene frame. Ranges use its linear unit. | Lossy simulated observations. |
| `GPUSplatRaycast` | Scene, `f32x3` ray origins and directions or targets, optional `f32x2` ray intervals → fixed per-ray `f32` distance and optical products, `f32x3` positions and normals, and `u32` source rows/status. Absent hit distance/XYZ/normal use NaN and source row `0xffffffff`. | Local scene XYZ and scene lengths. Transmittance and normals are unitless. | Lossy thresholded or weighted hit selection. |
| `GPUSplatElevationProfile` | Scene surface queried at packed `f32x2` stations or selected raster stations → packed `f32` elevation, opacity and dispersion, and `u32` row status. Elevation and dispersion are zero for a nonzero row status. | Local scene XY station frame and scene Z values. | Lossy sampled surface profile. |
| `GPUSplatToVoxelGrid` | Scene → optional dense `f32` density, `f32` occupancy and `u32` count at voxel centers. Empty fields are zero. Consume field loss/precision status with the values. | A cubic local grid whose origin is the minimum corner, spacing in scene units. Density sums Gaussian responses, occupancy is a product-of-complements probability proxy. | Lossy support-truncated sampling. |
| `GPUSplatTSDFFusion` | Camera-Z depth and `u32` validity, optional `f32` observation weights → dense `f32` distances and `f32` weights. Reset is distance `+1`, weight zero. Weight zero means unobserved, while a signed distance of zero is valid at an observed surface. | Voxel-center grid in scene units. Distances are normalized by truncation length in `[-1,1]`, positive in front of the measured surface. | Lossy projective fusion. A submission's status covers that observation. |
| `GPUSplatToMesh` | Dense `f32` voxel-center field, optional field status and `f32` weights → non-indexed `f32x3` positions with three rows per triangle, optional same-stride normals and `u32` extraction-cell rows. Triangle count determines the live prefix. | Same cubic grid and local frame as `GPUSplatToVoxelGrid` or `GPUSplatTSDFFusion`. Normals are unitless. | Lossy classic marching cubes. Ambiguous cases lack a topology guarantee. |
| `GPUSplatVoxelMerge`, `GPUSplatSimplify` | Scene → fewer Gaussians in scene-column formats with explicit counts, provenance and mask. Read live scene rows by the compact count and mask. | Same scene CRS and length units. Voxel/bin assignment is frame-dependent. | Lossy representative moment fitting. |

## Point clouds, volumes, signed fields and meshes

| Converter | Input → output and empty values | Frame and units | Fidelity |
| --- | --- | --- | --- |
| `GPUPointCloudSurfaces` | `f32x3` positions and `u32` classifications → row-major `f32` terrain, surface and canopy, `u32` coverage. Unsupported values are zero. Coverage bit 1 supports surface, bit 2 supports terrain and canopy. | Planar XY minimum-corner grid, caller controls row direction. Z and the DEM share the caller's vertical datum and units. | Lossy class-filtered minimum/maximum binning. |
| `GPUPointCloudRasterize` **staged** | `f32x3` positions, optional `f32` payload and `u32` mask → `u32` point count and `f32` minimum, maximum, mean, population standard deviation and IDW, plus common `u32` validity. Empty count/validity zero with configurable float fill, default `-9999`. | Raster affine defines XY storage orientation. Payload retains its unit, using Z by default. | Lossy aggregation. Bins use half-open boundaries. Radius mode measures from cell centers. |
| `GPUPointCloudGround` | `f32x3` positions, `u32` original classifications, `f32` **pre-classification cell minima** and `u32` coverage → point-aligned `u32` classifications, ground mask and row status. Supply a nonzero coverage flag exactly where the minimum has support. A mask with nonzero status is provisional or unsupported. | Cloud grid XY and original Z units. Use the same placement to prepare and sample the minima. | Lossy progressive ground classification. |
| `GPUPointCloudHeight` | `f32x3` points, `f32` terrain and `u32` coverage → point-aligned signed `f32` height and `u32` status. Unsupported height is zero with nonzero status. For classified-ground `GPUPointCloudSurfaces.terrain`, pass `coverageBit: 2` or supply a ground-only binary coverage plane. | Same XY grid, Z units and vertical datum as the terrain. Height is point Z minus sampled ground. | Lossy raster sampling. |
| `GPUPointCloudSMRF` | `f32x3` points, `u32` original classifications and optional mask → row-major `f32` provisional ground surface and point-aligned `u32` mask, classifications and status. Unsupported surface cells use zero. Per-point status separates missing terrain, exclusion and inpainted or marginal support. | Cloud grid XY, with the original Z units used for ground elevation. | Lossy morphological filtering and interpolation. |
| `GPUPointCloudVoxelDownsample` (published graph primitive) | Packed `f32x3` positions → voxel-aligned `f32x3` **positions of the lowest-index members**, with `u32` `representatives` and `counts`. Empty position is zero, representative `0xffffffff`, count zero. | Same local XYZ frame, cubic grid with minimum-corner origin and x-fastest indexing. | Lossy selection of one original sample per occupied voxel. |
| `GPUPointCloudVoxelMerge` | Disjoint voxel-aligned `u32` counts, `f32x3` **arithmetic centroids** and `u32` representatives with source-row offsets → merged planes in the same formats, optional attribute means/counts and `u32` row status. Empty centroids/counts are zero and representatives `0xffffffff`. `computePointCloudVoxelMeans` can prepare the part centroids on the host using the original owned rows and the same grid. | Identical local XYZ frame, grid and units for all parts. | Lossy voxel aggregate. The count-weighted merge preserves the arithmetic mean, subject to rounding. |
| `GPUVolumeVoxelization`, point route **staged** | `f32x3` points → `u32` occupancy words and `u32` density/count per voxel. Bit `i & 31` of word `i >> 5` is voxel `i`. Empty count, unused bits and unoccupied bits are zero. Reuses published voxel downsample for counting. | Same local XYZ frame, cubic cells with minimum corner origin and half-open bounds. | Exact discrete binned counts under the stated eligibility and limits. Positions within each cell are discarded. |
| `GPUVolumeVoxelization`, mesh and extrusion routes **staged** | `f32x3` triangle soup or indexed `u32x3` faces, or polygon XY `f32x2`, three `u32` offset planes and `f32x2` base/top per feature → the same bitset and dense `u32` 0/1 occupancy. Preserve overflow/complete. | Shared local XYZ frame with cubic cells. Surface mode uses closed voxel boxes. Solid mesh mode uses +Z center parity. Extrusions combine XY center coverage with half-open height intervals. | Exact specified surface overlap or center rule under documented geometry assumptions. The rasterized geometry is lossy. |
| `GPUVolumeIsosurface` | Dense `f32` samples, optional `u32` validity → indexed mesh (`f32x3` positions/normals, `u32x3` triangles, `u32` source extraction cells). Any missing corner suppresses the extraction cube. Use live vertex and triangle counts. | Grid origin is the **first sample**, with independent positive XYZ spacing in the local linear frame. Normals follow increasing scalar values. Isovalue uses the sampled field's unit. | Lossy marching cubes with a face asymptotic decider. Shared-face consistency does not certify interior or manifold topology. |
| `GPULabelSurfaceNets` | Dense `u32` labels and optional `u32` validity → `f32x3` indexed positions, `u32x3` triangles, `u32x2` label pairs and `u32` source cell rows. Invalid samples suppress incident contributions. Two compact counts delimit output. | X-fastest unit lattice, sample `(0,0,0)` at local zero. Apply an explicit transform to recover physical units. | Lossy surface-net positions, optionally relaxed inside originating cells. |
| `GPUSignedDistanceField` | Polygon `f32x2` ring vertices and single `u32` ring-offset plane → dense `f32` signed distance and `u32` validity. Empty input `[0]` offsets yields NaN and zero validity throughout. | Planar grid affine, optionally relative to `localOrigin`. Negative inside even–odd fill, positive outside, zero on the segment. Units are the native planar lengths. | Exact segment-distance rule at raster centers, subject to float32 rounding and an optional magnitude clamp. |
| `GPUDistanceField` | `f32x2` seed positions, optional `u32` IDs/count/mask, or seed mask alone → dense `f32` unsigned distance, optional `u32` seed IDs, nearest-cell rows and within-distance flags, optional `r32float` texture. No hit is `+Infinity`, `0xffffffff` and zero flag. | Axis-aligned affine in native grid units. Seeds snap to cells; distances are between cell centers. | Exact nearest-seed selection in `'exact'` mode with equal packed cell sizes. Anisotropic float32 keys can collapse near-ties. Jump flooding is approximate. |
| `GPUTerrainAdaptiveMesh` | Area/point DEM (`f32` band and optional `u32` validity) → `f32x3` vertices, `u32` source sample rows, `u32x3` triangles. Any invalid sample refuses the tile. Read only vertex/triangle prefixes. | XY maps through the affine and Z copies elevation units. Keep the vertical datum externally. | Bounded by the declared vertical error at DEM samples. |

## Vector and raster handoffs

| Converter | Input → output and empty values | Frame and units | Fidelity |
| --- | --- | --- | --- |
| `GPUPolygonRasterization` | `f32x2` polygon XY and `u32` feature/polygon/ring offsets → `u32` feature-row zones and optional `u32` boundary bits. Outside and crossing-cap refusal use `0xffffffff` zones. Boundary marks closed-cell edge contact. | Input polygon XY matches the raster grid CRS and native units. Affine determines cell centers. | Exact center classification over eligible polygons, with smallest feature row taking overlaps. Subcell geometry is lost. |
| `GPURasterJoin` | `u32` zone raster, optional `u32` boundary raster and `f32x2` points → per-point `u32` zones and optional `u32` boundary flags and zonal summaries. Missing zone is `0xffffffff`. Use a separate `GPUPointInPolygonJoin` and merge results to refine flagged rows. | Points and rasters share the affine CRS and grid placement. | Approximate cell lookup. With complete matching polygon rasterization, unflagged cells agree with the exact join inside the raster. |
| `GPURasterFractionalCoverage` | `f32x2` polygon vertices and `u32` feature/polygon/ring offsets → compact `u32` zone rows and row-major cell IDs paired with `f32` covered fractions. Zero overlaps emit no tuple. `u32` `zoneValidity` is source-feature aligned. `status.count` bounds all three tuple planes, with loss reported separately. | Vertices use the raster's planar affine frame. Fractions are unitless; multiply by the absolute affine determinant for area in squared frame units. | Direct triangle–pixel clipping with float32 tolerance and candidate/output budgets. Tiny boundary slivers may change tuple membership. |
| `GPUIsolines` and `GPUIsolinesOperation` | `f32` band, optional validity/mask and `f32` levels → compact `f32x4` XYXY segments and `u32` level rows, optional `u32x2` edge topology. Optional packed polylines use `f32x2` vertices and `u32` offsets, level rows, closed flags and counts. | Positions are in the raster's affine coordinates or declared local-origin frame. Levels have the band value unit. | Lossy marching-squares interpolation. Skip invalid cells, respect segment and polyline counts. |
| `GPUTerrainContours` | Scalar band (buffer or texture) → two packed `f32x2` endpoints per live segment, per-level `u32` count and optional indirect draw record. Uses upstream `GPURasterContours`. | Local pixel coordinates; convert through the affine with the correct pixel interpretation to get world positions. | Lossy contours. Capacity clips the segment prefix. |
| `GPUIsobands`, `GPUIsobandRings` | Scalar band with validity/mask and `f32` breakpoints → optional dense `u32` band IDs, packed `f32x2` triangle corners or `f32x4` boundary edges with `u32` band IDs. Ring assembly adds `u32` offsets and shell groups. Use the appropriate count and overflow for each stream. | Affine XY or declared relative origin. Breaks use calibrated band units. | Lossy interpolated level sets. Missing band classes use `0xffffffff`. |
| `GPURasterConnectedComponents` **staged** | Packed `u32`/`i32` categories → `u32` labels/validity and compact component table with class, counts and pixel bounds. Excluded cells have label `0xffffffff` and validity zero. Labels can stay valid when table capacity overflows. | Same affine grid; table bounds are integer row/column indices. Class units are categorical. | Exact connected components for the declared 4/8 adjacency, subject to completion. |
| `GPURasterRegionGraph` | Packed row-major `u32` dense region labels and `f32` cell values → dense symmetric `u32` shared-edge counts and `f32` mean-difference weights, plus a `u32` region mapping. Labels outside the dense range are background. Absent or undefined edge weights are NaN. | Four-neighbor raster adjacency. Edge count is dimensionless and edge weight has the cell value unit. | Exact discrete contact counts. Mapping adds a bounded, threshold-driven merge. |
| `GPURasterMaskPolygons` **staged** | `u32` classes with optional validity and explicit raw nodata → `f32x2` closed rings, `u32` ring/polygon offsets, class and source-cell rows, `f32` area. Capacities retain whole polygons. The host GeoArrow materializer can provide float64 XY from grid placement. | Affine coordinates and units. Polygon area is in squared native units. Four/eight connectivity determines components. | Exact cell-footprint polygonization under the declared connectivity, subject to coordinate precision. |
| `GPURasterSkeletonNetwork` **staged** | Binary `u32` band and optional validity → compact `f32x2` nodes and polyline vertices, `u32x2` endpoints, `u32` offsets and source cells, `f32` edge lengths. Different counts delimit nodes, edges and vertices. | Affine cell centers relative to `localOrigin`. Lengths are native units or ground meters with the selected size mode. | Lossy thinning, contraction and pruning. Keep convergence and budget flags. |
| `GPURasterSampling`, `GPURasterProfile` | Band plus packed `f32x2` points or offset polylines → `f32` samples with optional validity, or compact `f32x2` sample positions, `f32` values/distances and `u32` line IDs. Missing sample is NaN and inactive line ID is `0xffffffff`. | Raster affine and matching query frame. Values retain calibrated band units. Profile length uses its declared metric. | Exact nearest-cell read by its boundary rule. Interpolated and spaced profile samples are lossy. |
| `GPUStreamlines`, `GPUVectorFieldTopology` | Packed `f32x2` velocity field or scalar component bands → `f32x2` streamline vertices with `u32` offsets/count, or compact `f32x2` critical points with `u32` IDs/classes. Untraced fixed streamline slots are NaN. | Streamlines use the declared grid extent and normalize direction before applying world-length steps. Critical points use the input affine coordinates. | Lossy numerical tracing / critical-point extraction. |
| `GPUFlowPathlines`, `GPUTensorFieldStreetTracing` **staged** | Time-sliced `f32` velocity components → fixed per-seed `f32x2` XY (or `f32x4` ribbon edges), `f32x2` times and `u32` validity. Tensor tracing uses elevation/water/basis inputs, compact `f32x2` polylines and `u32` offsets, plus noded topology. Skip invalid trajectory slots and read only live compact geometry. | Same planar affine frame. Advection input is world units per declared time tick. Road tracing uses native Euclidean planar length. | Lossy fixed-step tracing; tensor route also applies separation and noding. |
| `GPUPolygonTriangulation`, `GPUConstrainedDelaunayTriangulation` | `f32x2` vertices and `u32` feature/polygon/ring offsets → scalar `u32` indices into input vertices, three words per triangle in each polygon's own slice. `valid` is per polygon. Request `triangleOffsets` (terminal included) and `triangleCount` to read live words beginning at `3 * triangleOffsets[p]`. Padding within a slice is degenerate and can precede later polygons. The constrained route also reports per-polygon `status.converged`. | Same planar XY. The slice unit is triangles, while the index storage stride is one `u32` word. | Polygon tiling under the documented predicates and work limits. Constrained convergence certifies the additional flip stage. |
| `GPUDelaunayTessellation` | `f32x2` sites and optional `u32` grouping → compact `u32x3` input-site index triples, live on `[0, status.count)`. Optional group offsets/counts describe required ranges, so intersect them with the live prefix. | Same planar XY. One 12-byte triangle row. | Delaunay topology for supported coordinates and completed work, with documented predicate limits. |
| `GPUVoronoiDiagram` | Planar `f32x2` sites and clipping bounds → compact `f32x4` XYXY segments, read through the published segment count. Retain solver and segment capacity status. | Clipped to the supplied bounds in the source planar frame. | Float32 construction of the clipped Voronoi edges. |
| `GPUPolygonize` | Offset planar linework with optional `u32` group IDs → noded lines and generated polygons. Use the saved source-group IDs, compact row counts and `u32` offset terminals. Capacity and uncertainty evidence accompany the result. | Same native planar XY. Optional explicit snap rounding changes coordinates to the topology lattice. | Exact bounded-face rule for the declared precision policy and eligible complete input. |
| `GPUPointToCell`, `GPUCellCover` | Planar or lon/lat `f32x2` points/polygon boundaries as supported by the cell family → `u32x2` low/high key words. Point indexing has point-aligned validity; polygon cover has compact source feature IDs, count and loss status. | Retain the discrete grid family and resolution with every key. | Lossy spatial quantization or cell coverage. |
| `GPUCellGeometry`, `GPUCellSetOutline` | Discrete `u32x2` cell IDs → packed `f32x2` centers/boundaries with `u32` vertex counts and row validity, or compact `f32x4` outline endpoints with `u32` source row and edge index. Exclude invalid cell rows and compact tails. | Cell-family-specific encoding. The outline outputs longitude, latitude in degrees. | Exact declared grid geometry up to coordinate precision and any selected boundary approximation. |
| `GPUPointDensity`, `GPUKernelDensity`, `GPUAdaptiveBandwidthKernelDensity`, `GPULineDensity` | Packed point or line XY with row weights/offsets → dense grid counts/sums, density, or per-cell line measure. Empty counts or additive fields are zero under the route's input semantics. | Same raster or explicit grid frame. Density uses the selected area metric and source weight unit. | Lossy binning, kernel smoothing or length aggregation. |
| `GPUInverseDistanceWeighting` | `f32x2` point samples, `f32` values and optional `u32` mask → row-major `f32` interpolated raster and optional `u32` contributing counts after the neighbor limit. Output is NaN without an exact hit when support falls below `max(minimumNeighborCount, 1)`. | Samples and axis-aligned output grid share coordinates. Native planar radius uses frame units. For great-circle search, coordinates stay in degrees and radius is in the declared meters or kilometers. Values retain the sample unit. | Lossy radius or nearest-neighbor-limited interpolation. |
| `GPUWeightedVoronoiField` **staged** | `f32x2` seed positions, `f32` weights and optional `u32` cell mask → dense `u32` seed rows, `f32` weighted scores and `u32` validity, plus a `u32` cell count per seed. Missing cells use `0xffffffff`, NaN and zero validity. A valid multiplicative score can overflow to `+Infinity`. | Planar affine cell centers, in the same local frame as seed positions. Scores are `d - w`, `d / w`, or `d² - w` with metric-specific units. | Exact-mode candidate search with documented float32 score limits, or approximate jump flooding. |

## Neural, camera and storage routes

| Converter | Input → output and empty values | Frame and units | Fidelity |
| --- | --- | --- | --- |
| `GPURasterNeuralField` fit / decode | Fit consumes raster bands with joint valid/finite samples and publishes packed `f32` weights and loss history. Decode consumes the model, controls, frequencies if applicable, and fit certificate if supplied. Output is packed `f32` with band fastest inside row-major cells. Failed decode writes NaN. | Fit normalizes into a declared planar training frame. Decode must retain that frame/grid reference, feature basis and model layout. Each output band retains its value unit. | Lossy SIREN or Fourier field fit and evaluation. |
| `GPURasterMonocularDepth` | Three planar `f32` RGB bands and model weights → row-major `f32` nonnegative relative inverse-depth values, optional `u32` validity, and `complete`. A failed image certificate clears validity for the whole image. | Original input pixel grid. The values have no declared metric scale or scene pose. | Lossy learned depth estimate. |
| `GPUImageGeometryEstimate` | Three packed `f32` image bands plus caller model weights → per-pixel `f32x3` XYZ and normals, `f32` depth and `u32` validity. Missing normals are zero. Camera field of view is one `f32x2` row. | Camera right/down/forward, with predicted metric Z in meters and field of view in degrees. A separate pose is needed to georeference XYZ. | Lossy learned reconstruction. |
| `GPUImageHeightSurface` **staged** | Nadir `f32` prediction, or oblique depth + DEM and optional `u32x2` image/terrain anchors → row-major `f32` height and `u32` validity. Missing height is NaN. | Planar metric grid. Oblique mode uses calibrated camera/DEM placement and compatible vertical datum. Output is height above ground in meters. | Lossy on oblique placement. Matched-grid nadir copies calibrated predictions under its defined constraints. |
| `addPromptExtractionRecipe`, `addInstanceSegmentationRecipe`, `addRoadExtractionRecipe` **staged** | Promptable masks or road-probability `f32` raster → `u32` mask/labels and polygons, or skeleton and CSR. Prompt masks use zero background and a separate validity plane. Instance labels use `0xffffffff` background and carry per-prompt provenance and `f32` scores. Road CSR uses `u32` offsets/neighbors and `f32` edge lengths with status-delimited live edges. | Input affine determines polygon/skeleton positions. Preserve the recipe's declared local origin and any common-grid tile offsets. | Lossy model thresholding, cross-tile deduplication or skeleton extraction. Mask polygonization preserves the retained cell footprint. |
| `GPURasterTextureToBuffer`, `GPURasterBufferToTexture` (published), and packed band construction | A texture mip/layer/channel ↔ packed scalar raster plane plus its validity and calibration metadata. A texture channel by itself has no validity bitfield. | Same grid, affine, axis order and unit. | Exact for supported matching scalar formats and view geometry. |
| `GPURasterReprojection`, `GPURasterTileReprojection`, `GPURasterConservativeRemapping` | Source raster band(s), source/target metadata and projection or cell-overlap plan → destination scalar band(s) with validity/status. Inspect invalid-target flags and the chosen no-data policy before reading fills. | CRS or lattice changes explicitly. A cell total, an intensive sample and a categorical ID need different resampling semantics. | Lossy resampling. Conservative overlap preserves the specified aggregate under valid coverage and tolerance. |
| `GPURasterBlockCodec` | Packed scalar raster → four `u32` words per 4×4 block and a separate `f32` maximum-error word per block → decoded `f32` and `u32` validity. Decoded no-data is NaN with validity zero. | Same source raster grid and value units on decode. | Bounded by the reported (rounded-up) valid-cell error of each block. |
| `GPURasterEmbeddingDequantize` | Packed `u32` payload containing four signed bytes or two binary16 components per word → interleaved `f32` raster vectors with bands fastest, optional `u32` validity. Invalid output pixels contain NaN in all bands. AlphaEarth reserves signed code `-128`; TESSERA uses a separate `f32` per-pixel scale. | Same input pixel lattice and embedding axes. Optional normalization produces unit vectors. | Exact layout decoding to float32 precision under the selected format; quantization already discarded precision. |

### Family inventory cross-check

The raster and spatial-interpolation families also expose per-zone summaries and predictions at
caller-supplied query rows. Those are attribute tables. IDW publishes a dense raster directly,
while fractional coverage publishes a sparse raster representation indexed by zone and cell. The
voxel and terrain families include per-row measurements and filters alongside the layout-changing
routes above. During an integration pass, compare new exports to the source inventories and
extend this matrix for new spatial layout handoffs.
[Raster API inventory](../modules/analysis/src/raster-analysis/index.ts) ·
[Spatial interpolation inventory](../modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/index.ts) ·
[Point-cloud API inventory](../modules/analysis/src/pointcloud-analysis/operations/index.ts) ·
[Terrain API inventory](../modules/analysis/src/gpu-terrain/index.ts) ·
[Splat API inventory](../modules/analysis/src/splat-analysis/operations/index.ts)

## Composition checks and remaining conversions

1. **Voxel centers to lattice samples.** For a volume with corner origin `[10,20,30]` and edge
   length `2`, sample `(0,0,0)` is `[11,21,31]`. Feed `[11,21,31]` to `GPUVolumeIsosurface` for
   the same physical samples. Bit-packed occupancy also needs unpacking, a scalar/isovalue rule,
   and any required outside border. For a TSDF, use a positive-weight mask. Its unobserved
   `+1` cannot substitute for that mask. Carry per-observation completeness separately when
   an extractor lacks matching status inputs.
2. **Cloud surfaces to terrain rasters.** For a 2×2 southward cloud grid with minimum XY
   `[100,200]` and edge length `10`, use raster affine `[10,0,100,0,-10,220]`. Derive ground
   validity from `(coverage & 2) != 0`. A valid zero elevation passes, and surface-only
   `coverage = 1` provides no ground. Verify assignment of points on exact boundary lines
   when composing grids from different producers. Ground classification first needs all-point
   cell minima. For example, a cell with only an unclassified point at Z=10 supplies minimum 10
   and nonzero support. You can prepare that surface with `GPUPointCloudSurfaces` by passing a
   temporary all-equal classification plane and matching `groundClass`, while giving `Ground`
   the original classifications and the corresponding support plane.
3. **Perspective range to camera Z.** Forward a `GPUSplatDepth` port only when `depthKind` is `'z'`.
   For range `r`, evaluate `q = ((u - cx) / fx, (v - cy) / fy, 1)` at the same pixel center and
   use `z = r / ||q||`. For `q = (1,0,1)` and `r = 10 * sqrt(2)`, the camera point is
   `(10,0,10)`. Pass the converted camera-Z plane through the raw input route, preserving input
   validity, the camera parameters, and supported upstream loss fields. Range ports are refused
   at construction. [Existing depth construction spec](../modules/analysis/test/gpu-splat/gpu-splat-depth-to-point-cloud.node.spec.ts)
4. **Voxel representatives and centroids.** Points `(0,0,0)` and `(2,0,0)` in one voxel of edge 4
   produce representative row 0 and its XYZ `(0,0,0)` from the published downsampler, with count 2.
   A merge part for that voxel needs centroid `(1,0,0)`. Keep the representative for identity and
   prepare the mean from all owned rows. [Existing merge spec](../modules/analysis/test/gpu-pointcloud/gpu-pointcloud-advanced.spec.ts)
5. **Hybrid raster/vector point join.** A polygon covering the left quarter of a unit cell
   contains `(0.1, 0.5)` even though the cell center is outside. Raster lookup returns the missing
   zone and sets `pointBoundaryMask`. Gather flagged points with their original row mapping, run
   `GPUPointInPolygonJoin` on the polygon geometry, then scatter `pointFeatureRows` into those
   rows of the raster assignment, including exact misses. Keep unflagged in-grid results from a
   complete rasterization, and aggregate after the merge. Handle out-of-grid points separately if
   the result must cover them. [Existing raster join specs](../modules/analysis/test/gpu-raster/polygon-rasterization/gpu-raster-join.spec.ts)
6. **Polygon triangle slices.** With triangle offsets `[0, 3, 5]` and counts `[1, 2]`, valid slices
   use scalar index words `[0, 3)` and `[9, 15)`. Reading `[0, 9)` includes six padding words and
   loses the second polygon. [Existing triangulation spec](../modules/analysis/test/gpu-spatial-analysis/polygon-triangulation/gpu-polygon-triangulation.spec.ts)
7. **Anisotropic distance ties.** For grid steps `(4096, 1)`, cell `(1,0)` has squared distances
   `2^24` and `2^24 + 1` to seeds `(0,0)` and `(2,1)`. Both keys round to the same float32
   value. The smaller seed ID can win even when its seed is farther.
   [Existing distance field spec](../modules/analysis/test/gpu-raster/distance-field/gpu-distance-field.spec.ts)
8. **Roadmap candidates.** Point-cloud → fitted splats with scale, covariance, opacity and
   semantic provenance. Mesh → metric signed distance with an explicit sign rule for non-watertight
   surfaces. Voxel/SDF → manifold mesh with interior ambiguity handling and LOD seams. Common GPU
   adapters for packed occupancy, sample validity, extraction origins and completeness. A tiled
   categorical-raster → polygons route with seam reconciliation and stable source IDs. Sparse and
   time-varying volume and neural-field conversions with explicit units and error criteria.
9. **Concurrent work to revisit at landing.** The wave also schedules depth-camera simulation,
   splat walkability, volume-to-splat fitting, and further field codecs. Audit their final ports
   when their files and contracts settle, and recheck the staged handoffs above at landing.

The [GN roadmap](roadmap.md) records the geometric/model intentions and the
[findings](findings.md#fields-and-conversions-gn-rep-gn-fld-gn-sim-0105) record oracle and licence
research. The matrix uses the checked-out implementations as the source of layout facts.
