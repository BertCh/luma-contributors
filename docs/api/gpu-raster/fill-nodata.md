# Nodata filling

`GPURasterFillNoData` prepares a continuous raster from original valid donors, entirely on the GPU.
The default `inverse-distance` method weights every original donor in the bounded pixel disk.
`nearest` selects one donor; equal distances retain row-major search order.

Set `method: 'gdal-four-quadrant'` for the separately implemented GDAL inverse-distance selection.
It selects at most one nearest original donor per quadrant, with weight `1 / distance`, and uses
an inclusive Euclidean pixel distance limit. `maximumDistance` must be an integer from 1 through
256. Distances ignore the grid affine. No smoothing is performed (GDAL `smoothing_iterations=0`).
This initial method does not expose GDAL's unlimited-distance or smoothing options.

The selection follows [GDAL's rasterfill implementation](https://github.com/OSGeo/gdal/blob/v3.10.3/alg/rasterfill.cpp):
upper quadrants include the target row; lower quadrants start on the next row. The target column
belongs to the left quadrants. Horizontal search visits increasing offsets, clamps columns at
image borders, and retains the first donor on equal distances. In particular, right-border
clamping may also select a target-column donor in a right quadrant. These details matter for
parity; dividing a disk into four symmetric sectors gives different answers.

Input validity, raw nodata, non-finite values and calibration use the standard raster-band
canonicalization. Original valid calibrated values are preserved. Filled values never become
donors, including on repeated graph submissions. An unresolved cell returns NaN, validity 0 and
filled 0; a newly filled cell returns validity 1 and filled 1. `output.status` is required (an object);
its optional `invalidCount` (one `uint32` row) counts the cells of the result that are still invalid
(`validity` 0: no valid source within the search distance). It is the status vocabulary's
`invalidCount` over output cells, not over input rows rejected by validation. GDAL preserves unresolved input values instead, so reference tests compare masks
and normalize that sentinel difference. GPU float32 arithmetic can differ from GDAL's double
accumulation; parity uses numerical tolerances.

`input` accepts a published `GPURasterBand` backed by a packed buffer or a selected texture
channel. Texture dimensions must equal `grid.width` and `grid.height`; use a single 2D mip/layer
of `r32float`, `rgba32float`, `r32uint`, `rgba32uint`, `r32sint` or `rgba32sint` matching the band
format. Set `input.storage.channel` (default zero) for RGBA inputs. The published texture-to-buffer
conversion evaluates raw nodata and the optional band `validity` mask before calibration. Invalid
texture shape/channel/format is rejected at construction, and foreign graph ownership is rejected
before scratch allocation. The texture handle must include `Texture.SAMPLE` usage. Supplied
`input.scale` and `input.offset` must remain finite after float32 conversion. These checks run
before output allocation in the surface-preparation recipe as well, allowing a corrected same-ID
retry after rejection. Band metadata, nested storage and mask/view identities are captured at
construction; texture and mask contents remain per-submission inputs.

The direct Rasterio oracle generator is
`modules/analysis/test/oracles/raster-fill-four-quadrant.py`; its JSON records Rasterio and
GDAL versions. Cases cover asymmetric holes, borders and ties, bounded original donors and no
donors. GPU tests resubmit the same compiled graph after changing input values. The implementation
uses bounded local search rather than GDAL's scanline work files: work grows with pixel count and
the squared search radius. Throughput at the maximum bound is not established.

## Work limit

Every missing pixel scans its full `(2 * maximumDistance + 1)^2` window, and the unresolved count is
a parallel atomic reduction. Work is `missingPixels * (2 * maximumDistance + 1)^2` in one dispatch, so
on large, mostly missing grids a large distance can approach GPU watchdog limits; lower
`maximumDistance` or fill tiles with a halo. A jump-flood approximation is not used because it would not reproduce the
exact nearest, all-donor IDW or GDAL four-quadrant results.

## `GPURasterFillProvenance`

Import `GPURasterFillProvenance` from `@luma-contributors/analysis/raster-analysis` and use
`graph.add(new GPURasterFillProvenance(props))`. Supply the same `grid`, `input`,
`maximumDistance` and optional `method` as the standalone fill above.
The input can be a packed buffer band or a texture band with validity, raw nodata and calibration.
The delegated fill writes the same value bits, validity and filled flags as the standalone operation.
Donors are original observations within a 1–256 pixel disk. The default `inverse-distance` method
uses weights of 1 divided by pixel distance. `nearest` breaks minimum-distance ties in row-major
order. `gdal-four-quadrant` uses the standalone fill's quadrant search order, edge clamps and
zero smoothing.

Supply distinct, caller-owned packed views with at least `grid.width * grid.height` rows.
Only this prefix is written. `output.status` is required and can contain a one-row uint32
`invalidCount` for the number of cells left invalid.

| Output | Format | Meaning |
| --- | --- | --- |
| `values` | float32 | Calibrated observed or filled value. Unfilled cells are NaN. |
| `validity`, `filled` | uint32 | Published fill validity and filled flag. |
| `provenance` | uint32 | 0 unfilled, 1 observed, 2 nearest, 3 inverse-distance, 4 GDAL four-quadrant. Codes are available as `GPU_RASTER_FILL_PROVENANCE_CODES`. |
| `nearestObservedDistance` | float32 | Minimum affine center-to-center distance to an original observation anywhere in the supplied grid, including outside the fill disk. Zero for observed cells and NaN for unfilled cells. |
| `sampleCount` | uint32 | Distinct original donors used in a fill. Zero for observed and unfilled cells. A donor that wins two quadrants at the right edge counts once. |
| `standardDeviation` | float32 | Weighted population standard deviation in calibrated value units. Its variance divisor is the sum of donor weights. Four-quadrant spread includes repeated weights. Zero for observed cells and nearest fills, and NaN for unfilled cells. |
| `semivariance` | float32, optional | Model semivariance at `nearestObservedDistance`, in squared calibrated value units. Zero for observed cells and NaN for unfilled cells or unusable model parameters. |

Pair `output.semivariance` with `variogramParameters`. The packer accepts spherical, exponential,
Gaussian, Matérn 3/2 and Matérn 5/2 models. Use effective range in the same units as the affine
distance. The model is evaluated at the reported lag.

Grid dimensions and pixel interpretation, radius, method, spatial context, cell size mode,
band metadata, view shapes and optional ports are fixed at construction. Use native planar
coordinates and `cellSizeMode: 'uniform'`. The full affine governs distance and row placement,
and its origin cancels in center differences. Band and variogram buffer contents may change
between encodings. An optional caller-owned `affineParameters` view allows a new affine on the
same graph. Pack each frame with the same grid dimensions, pixel interpretation and search radius.
Without that view, the graph uses the captured affine.

### Limits

- Affine packing requires the fill disk to have finite float32 world distances, a relative
  displacement error bound of one part per million and a nonzero displacement lower bound
  at least as large as the smallest normal float32.
- The standalone fill can overflow its float32 weighted numerator on extreme inputs. Its
  finite-result check leaves the cell unfilled with the corresponding output sentinels.
- The global distance query uses an occupied-tile BVH with up to 1,048,576 padded 8 × 8 tiles.
  A leaf checks up to 64 cells, the deepest tree needs 21 private stack entries, and the builder
  can bind eight storage buffers. Traversal cost grows with nearby occupancy and planes must fit
  device limits.
- A radius-sized halo preserves fill support for a tile core. Nearest distance and semivariance
  can change with the supplied extent when a closer observation lies beyond the halo.

{/* lens:GPURasterFillProvenance */}

{/* parameters: GPURasterFillProvenance generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterFillProvenance` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterFillProvenance`.

- Packer: `getGPURasterFillProvenanceAffineParameterValues(grid, maximumDistance)`, writes `GPU_RASTER_FILL_PROVENANCE_AFFINE_PARAMETER_LENGTH` (10) `float32` values.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges
  - `maximumDistance` (`number`)
- Packer: `getGPURasterFillProvenanceVariogramParameterValues(variogram)`, writes `GPU_RASTER_FILL_PROVENANCE_VARIOGRAM_PARAMETER_LENGTH` (4) `float32` values.

Parameter-buffer settings packed by `getGPURasterFillProvenanceVariogramParameterValues`:

| Field | Type | Description |
|---|---|---|
| `sill` | `number` | Partial sill `c >= 0`; the total sill is `nugget + sill`. |
| `model` | `VariogramModelType` | Model family. |
| `nugget` | `number` | Nugget `c0 >= 0`, the discontinuity at the origin. |
| `range` | `number` | Effective (practical) range: the spherical model reaches the sill at `range`, the exponential, Gaussian and Matern models reach 95% of it there (gstat ranges `range / 3` and `range / sqrt(3)`). |

{/* /parameters */}
