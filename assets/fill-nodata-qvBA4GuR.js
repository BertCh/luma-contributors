var e={slug:`api/gpu-raster/fill-nodata`,title:`Nodata filling`,html:`<h1 id="nodata-filling">Nodata filling</h1>
<p><code>GPURasterFillNoData</code> prepares a continuous raster from original valid donors, entirely on the GPU.
The default <code>inverse-distance</code> method weights every original donor in the bounded pixel disk.
<code>nearest</code> selects one donor; equal distances retain row-major search order.</p>
<p>Set <code>method: 'gdal-four-quadrant'</code> for the separately implemented GDAL inverse-distance selection.
It selects at most one nearest original donor per quadrant, with weight <code>1 / distance</code>, and uses
an inclusive Euclidean pixel distance limit. <code>maximumDistance</code> must be an integer from 1 through
256. Distances ignore the grid affine. No smoothing is performed (GDAL <code>smoothing_iterations=0</code>).
This initial method does not expose GDAL's unlimited-distance or smoothing options.</p>
<p>The selection follows <a href="https://github.com/OSGeo/gdal/blob/v3.10.3/alg/rasterfill.cpp">GDAL's rasterfill implementation</a>:
upper quadrants include the target row; lower quadrants start on the next row. The target column
belongs to the left quadrants. Horizontal search visits increasing offsets, clamps columns at
image borders, and retains the first donor on equal distances. In particular, right-border
clamping may also select a target-column donor in a right quadrant. These details matter for
parity; dividing a disk into four symmetric sectors gives different answers.</p>
<p>Input validity, raw nodata, non-finite values and calibration use the standard raster-band
canonicalization. Original valid calibrated values are preserved. Filled values never become
donors, including on repeated graph submissions. An unresolved cell returns NaN, validity 0 and
filled 0; a newly filled cell returns validity 1 and filled 1. <code>output.status</code> is required (an object);
its optional <code>invalidCount</code> (one <code>uint32</code> row) counts the cells of the result that are still invalid
(<code>validity</code> 0: no valid source within the search distance). It is the status vocabulary's
<code>invalidCount</code> over output cells, not over input rows rejected by validation. GDAL preserves unresolved input values instead, so reference tests compare masks
and normalize that sentinel difference. GPU float32 arithmetic can differ from GDAL's double
accumulation; parity uses numerical tolerances.</p>
<p><code>input</code> accepts a published <code>GPURasterBand</code> backed by a packed buffer or a selected texture
channel. Texture dimensions must equal <code>grid.width</code> and <code>grid.height</code>; use a single 2D mip/layer
of <code>r32float</code>, <code>rgba32float</code>, <code>r32uint</code>, <code>rgba32uint</code>, <code>r32sint</code> or <code>rgba32sint</code> matching the band
format. Set <code>input.storage.channel</code> (default zero) for RGBA inputs. The published texture-to-buffer
conversion evaluates raw nodata and the optional band <code>validity</code> mask before calibration. Invalid
texture shape/channel/format is rejected at construction, and foreign graph ownership is rejected
before scratch allocation. The texture handle must include <code>Texture.SAMPLE</code> usage. Supplied
<code>input.scale</code> and <code>input.offset</code> must remain finite after float32 conversion. These checks run
before output allocation in the surface-preparation recipe as well, allowing a corrected same-ID
retry after rejection. Band metadata, nested storage and mask/view identities are captured at
construction; texture and mask contents remain per-submission inputs.</p>
<p>The direct Rasterio oracle generator is
<code>modules/analysis/test/oracles/raster-fill-four-quadrant.py</code>; its JSON records Rasterio and
GDAL versions. Cases cover asymmetric holes, borders and ties, bounded original donors and no
donors. GPU tests resubmit the same compiled graph after changing input values. The implementation
uses bounded local search rather than GDAL's scanline work files: work grows with pixel count and
the squared search radius. Throughput at the maximum bound is not established.</p>
<h2 id="work-limit">Work limit</h2>
<p>Every missing pixel scans its full <code>(2 * maximumDistance + 1)^2</code> window, and the unresolved count is
a parallel atomic reduction. Work is <code>missingPixels * (2 * maximumDistance + 1)^2</code> in one dispatch, so
on large, mostly missing grids a large distance can approach GPU watchdog limits; lower
<code>maximumDistance</code> or fill tiles with a halo. A jump-flood approximation is not used because it would not reproduce the
exact nearest, all-donor IDW or GDAL four-quadrant results.</p>
<h2 id="gpurasterfillprovenance"><code>GPURasterFillProvenance</code></h2>
<p>Import <code>GPURasterFillProvenance</code> from <code>@luma-contributors/analysis/raster-analysis</code> and use
<code>graph.add(new GPURasterFillProvenance(props))</code>. Supply the same <code>grid</code>, <code>input</code>,
<code>maximumDistance</code> and optional <code>method</code> as the standalone fill above.
The input can be a packed buffer band or a texture band with validity, raw nodata and calibration.
The delegated fill writes the same value bits, validity and filled flags as the standalone operation.
Donors are original observations within a 1–256 pixel disk. The default <code>inverse-distance</code> method
uses weights of 1 divided by pixel distance. <code>nearest</code> breaks minimum-distance ties in row-major
order. <code>gdal-four-quadrant</code> uses the standalone fill's quadrant search order, edge clamps and
zero smoothing.</p>
<p>Supply distinct, caller-owned packed views with at least <code>grid.width * grid.height</code> rows.
Only this prefix is written. <code>output.status</code> is required and can contain a one-row uint32
<code>invalidCount</code> for the number of cells left invalid.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Format</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>values</code></td>
<td>float32</td>
<td>Calibrated observed or filled value. Unfilled cells are NaN.</td>
</tr>
<tr>
<td><code>validity</code>, <code>filled</code></td>
<td>uint32</td>
<td>Published fill validity and filled flag.</td>
</tr>
<tr>
<td><code>provenance</code></td>
<td>uint32</td>
<td>0 unfilled, 1 observed, 2 nearest, 3 inverse-distance, 4 GDAL four-quadrant. Codes are available as <code>GPU_RASTER_FILL_PROVENANCE_CODES</code>.</td>
</tr>
<tr>
<td><code>nearestObservedDistance</code></td>
<td>float32</td>
<td>Minimum affine center-to-center distance to an original observation anywhere in the supplied grid, including outside the fill disk. Zero for observed cells and NaN for unfilled cells.</td>
</tr>
<tr>
<td><code>sampleCount</code></td>
<td>uint32</td>
<td>Distinct original donors used in a fill. Zero for observed and unfilled cells. A donor that wins two quadrants at the right edge counts once.</td>
</tr>
<tr>
<td><code>standardDeviation</code></td>
<td>float32</td>
<td>Weighted population standard deviation in calibrated value units. Its variance divisor is the sum of donor weights. Four-quadrant spread includes repeated weights. Zero for observed cells and nearest fills, and NaN for unfilled cells.</td>
</tr>
<tr>
<td><code>semivariance</code></td>
<td>float32, optional</td>
<td>Model semivariance at <code>nearestObservedDistance</code>, in squared calibrated value units. Zero for observed cells and NaN for unfilled cells or unusable model parameters.</td>
</tr>
</tbody>
</table>
<p>Pair <code>output.semivariance</code> with <code>variogramParameters</code>. The packer accepts spherical, exponential,
Gaussian, Matérn 3/2 and Matérn 5/2 models. Use effective range in the same units as the affine
distance. The model is evaluated at the reported lag.</p>
<p>Grid dimensions and pixel interpretation, radius, method, spatial context, cell size mode,
band metadata, view shapes and optional ports are fixed at construction. Use native planar
coordinates and <code>cellSizeMode: 'uniform'</code>. The full affine governs distance and row placement,
and its origin cancels in center differences. Band and variogram buffer contents may change
between encodings. An optional caller-owned <code>affineParameters</code> view allows a new affine on the
same graph. Pack each frame with the same grid dimensions, pixel interpretation and search radius.
Without that view, the graph uses the captured affine.</p>
<h3 id="limits">Limits</h3>
<ul>
<li>Affine packing requires the fill disk to have finite float32 world distances, a relative
displacement error bound of one part per million and a nonzero displacement lower bound
at least as large as the smallest normal float32.</li>
<li>The standalone fill can overflow its float32 weighted numerator on extreme inputs. Its
finite-result check leaves the cell unfilled with the corresponding output sentinels.</li>
<li>The global distance query uses an occupied-tile BVH with up to 1,048,576 padded 8 × 8 tiles.
A leaf checks up to 64 cells, the deepest tree needs 21 private stack entries, and the builder
can bind eight storage buffers. Traversal cost grows with nearby occupancy and planes must fit
device limits.</li>
<li>A radius-sized halo preserves fill support for a tile core. Nearest distance and semivariance
can change with the supplied extent when a closer observation lies beyond the halo.</li>
</ul>
<p>{/* lens:GPURasterFillProvenance */}</p>
<p>{/* parameters: GPURasterFillProvenance generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterfillprovenance-parameters"><code>GPURasterFillProvenance</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterFillProvenance</code>.</p>
<ul>
<li>Packer: <code>getGPURasterFillProvenanceAffineParameterValues(grid, maximumDistance)</code>, writes <code>GPU_RASTER_FILL_PROVENANCE_AFFINE_PARAMETER_LENGTH</code> (10) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
<li><code>maximumDistance</code> (<code>number</code>)</li>
</ul>
</li>
<li>Packer: <code>getGPURasterFillProvenanceVariogramParameterValues(variogram)</code>, writes <code>GPU_RASTER_FILL_PROVENANCE_VARIOGRAM_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterFillProvenanceVariogramParameterValues</code>:</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>sill</code></td>
<td><code>number</code></td>
<td>Partial sill <code>c >= 0</code>; the total sill is <code>nugget + sill</code>.</td>
</tr>
<tr>
<td><code>model</code></td>
<td><code>VariogramModelType</code></td>
<td>Model family.</td>
</tr>
<tr>
<td><code>nugget</code></td>
<td><code>number</code></td>
<td>Nugget <code>c0 >= 0</code>, the discontinuity at the origin.</td>
</tr>
<tr>
<td><code>range</code></td>
<td><code>number</code></td>
<td>Effective (practical) range: the spherical model reaches the sill at <code>range</code>, the exponential, Gaussian and Matern models reach 95% of it there (gstat ranges <code>range / 3</code> and <code>range / sqrt(3)</code>).</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>`};export{e as default};