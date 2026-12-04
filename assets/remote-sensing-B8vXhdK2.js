var e={slug:`api/gpu-raster/remote-sensing`,title:`Bounded remote-sensing contributors`,html:`<h1 id="bounded-remote-sensing-contributors">Bounded remote-sensing contributors</h1>
<p>These contributors are exported by <code>@luma-contributors/analysis/raster-analysis</code>. <code>GPURasterTexture</code>, <code>GPURasterRegistration</code> and <code>GPURasterRegionGraph</code> accept <code>grid: GPURasterMetadata</code>; image indexing uses its width and height, and registration shifts remain in column/row pixels. They produce native WebGPU graph nodes with caller-owned output views. They never read observations to the CPU or submit work themselves. Scalars use packed <code>float32</code>/<code>uint32</code> views; lengths, grid dimensions and model options are graph topology. Observation values and QA buffers can change between executions. Float outputs with no defined answer are NaN, accompanied by counts or status words.</p>
<h2 id="gpurasterwindow"><code>GPURasterWindow</code></h2>
<p>Use <code>GPURasterWindow</code> to publish a decoded <code>NumericRasterData</code> payload from loaders.gl, for
example a result of <code>GeoTIFFRasterSource.getRasterForRegion</code>. Loaders.gl handles file parsing,
predictor reversal and sample decoding. Call <code>describeRasterWindow(raster, window)</code> first to
get the clipped grid, pixel count, band order and formats.</p>
<p>Allocate one packed values view and one matching <code>uint32</code> validity view of exactly
<code>description.pixelCount</code> rows per band, plus one <code>uint32</code> row for <code>output.status.complete</code>.
All destination buffers need <code>STORAGE | COPY_DST</code>, and all views must belong to one graph.
Use one graph handle for disjoint writable views of the same physical buffer. Add the producer
before consumers of its <code>raster.bands</code> and <code>raster.metadata</code>. The raster borrows the destinations.</p>
<h3 id="gpurasterwindow-parameters"><code>GPURasterWindow</code> parameters</h3>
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
<td><code>raster</code></td>
<td><code>NumericRasterData</code></td>
<td>Decoded samples and metadata, including a finite invertible affine.</td>
</tr>
<tr>
<td><code>window.bands</code></td>
<td><code>readonly number[]</code></td>
<td>Distinct zero-based payload band positions in output order. Defaults to payload order.</td>
</tr>
<tr>
<td><code>window.pixelBounds</code></td>
<td><code>GPURasterPixelBounds</code></td>
<td>Half-open <code>[left, top, right, bottom]</code> in payload pixels, including any requested halo. Defaults to the full payload.</td>
</tr>
<tr>
<td><code>window.corePixelBounds</code></td>
<td><code>GPURasterPixelBounds</code></td>
<td>Optional half-open core contained in the requested window and intersecting the payload.</td>
</tr>
<tr>
<td><code>window.alphaBand</code></td>
<td><code>number</code> or <code>null</code></td>
<td>Zero-based alpha payload position. Defaults to the uniquely declared alpha band when present. <code>null</code> disables alpha gating.</td>
</tr>
<tr>
<td><code>output</code></td>
<td><code>GPURasterWindowOutput</code></td>
<td>Exact-length destination bands and the completion word.</td>
</tr>
<tr>
<td><code>id</code></td>
<td><code>string</code></td>
<td>Optional contributor ID. Defaults to <code>raster-window</code>.</td>
</tr>
</tbody>
</table>
<p>Separate planar typed arrays can use mixed storage types. A single homogeneous array may be
pixel-interleaved or band-sequential. The adapter preserves row order, original source band
indices and raw calibration metadata. Integers widen losslessly to 32 bits. Float64 rounds to
float32, and float64 values that overflow float32 have zero validity. Nodata is compared in the
source representation, including float32 sentinel rounding and a per-band <code>null</code> override.
Applicable masks are combined with their declared byte offsets and strides. Mask band indices
refer to payload positions, and cells outside a mask's declared extent are invalid for that mask.
Other bands require positive, source-valid alpha when gating is enabled.</p>
<p>Read <code>description.availablePixelBounds</code> for the clipped window in payload coordinates.
<code>description.corePixelBounds</code> gives the clipped core in resident coordinates when requested.
For a crop offset <code>(left, top)</code>, affine <code>[a, b, c, d, e, f]</code> translates its origin to
<code>[c + a*left + b*top, f + d*left + e*top]</code>. The grid preserves the payload's CRS and
pixel registration. GeoTIFF region reads normalize PixelIsPoint to an area affine, so use the
registration on the decoded payload. The four extremal sample centers must remain finite under
<code>GPURaster</code> world-coordinate arithmetic. The description carries the supplied overview level,
native spacing and overzoom, and derives effective spacing from the affine vectors. The input
must supply any separate level-zero placement needed by downstream callers.</p>
<p>The adapter accepts up to 16,000,000 input cells and 256 input bands. The selected staging
snapshot is capped at 134,217,728 bytes, including values, validity and the status word. Device
buffer and storage binding limits also apply. Construction produces an immutable CPU snapshot.
Each encoding copies it into the current graph-mapped destinations. The compiled graph owns
the GPU copy source, and the caller owns destination buffers. <code>complete = 1</code> certifies publication
of the clipped window and can accompany an all-invalid window or clipped halo. Use the validity
views to identify usable samples and the available bounds to assess coverage.</p>
<p>The raster-window fixtures share GDAL expectations for original area, point and overview TIFFs.
The headless spec reads the resident band views, and <code>verify-gdal-window.py</code> reads the same
fixtures with GDAL.</p>
<p>{/* lens:GPURasterWindow */}</p>
<h2 id="gpurasterexporttiles"><code>GPURasterExportTiles</code></h2>
<p>Use this async iterator to feed a tile writer from one resident result band. It builds
overviews with the published luma.gl <code>GPURasterOverview</code> and <code>GPURasterCategoricalOverview</code>
passes. GeoTIFF and COG encoding, compression, GeoKeys, nodata tags and file validation
belong to the writer integration.</p>
<p>Submit the result producer first and keep its borrowed buffers alive and stable until iteration
ends. The band format must match its packed values view. Construction captures the band storage
once and requires buffer storage. The views give the element counts and byte offsets. Pass the
concrete buffers used by the producer with <code>Buffer.COPY_SRC</code> usage on the same WebGPU device.
Pass <code>validityBuffer</code> exactly when the band has a validity view. Two views of the same graph
buffer must be backed by the same concrete buffer.</p>
<p>A crop is a standalone export. Its level-zero origin is <code>[0, 0]</code> in the export lattice, with
the source world affine, CRS and pixel interpretation retained. To match an external parent
pyramid, supply a grid covering the required parent footprints. Each overview halves axes that
still have more than one cell, including partial footprints at odd edges. Point-pixel overviews
shift their affine origin to the center of the nominal footprint.</p>
<p>The iterator visits level zero first and visits each level in row-major order. Each tile carries
its level, half-open core pixel rectangle in that level, affine at the tile origin, native typed
values and a packed <code>Uint32Array</code> mask with one zero or one word per value. The arrays share one
CPU snapshot. All tile GPU resources are released before yielding it. One iterator may be active
on an instance, and the instance can be used again after exhaustion, <code>break</code> or rejection.
The tile submission copies its completion word last and readback checks it before yielding.
An error rejects the iterator and may leave a prefix already delivered. Natural exhaustion
means every planned tile was delivered.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPURasterExportTiles,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterExportTile,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterExportTilesProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">async</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> writeRasterTiles</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  props</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterExportTilesProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  writeTile</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">tile</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterExportTile</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Promise</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">></span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> exporter</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterExportTiles</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">props, maximumLevels: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  for</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> tile</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> exporter) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    await</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> writeTile</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(tile);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p><strong>Constructor parameters</strong></p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>grid</code></td>
<td><code>GPURasterMetadata</code></td>
<td>Affine grid at level zero or with <code>level</code> omitted.</td>
</tr>
<tr>
<td><code>input</code></td>
<td><code>GPURasterBufferBand</code></td>
<td>One packed <code>float32</code>, <code>uint32</code> or <code>sint32</code> band with optional raw nodata and validity.</td>
</tr>
<tr>
<td><code>valuesBuffer</code></td>
<td><code>Buffer</code></td>
<td>Concrete <code>COPY_SRC</code> storage of the band's values view.</td>
</tr>
<tr>
<td><code>validityBuffer</code></td>
<td><code>Buffer</code></td>
<td>Concrete <code>COPY_SRC</code> storage when the band has a validity view.</td>
</tr>
<tr>
<td><code>maximumByteLength</code></td>
<td><code>number</code></td>
<td>Positive safe integer byte budget for one tile's working storage and snapshot.</td>
</tr>
<tr>
<td><code>maximumCoreWidth</code>, <code>maximumCoreHeight</code></td>
<td><code>number</code></td>
<td>Positive uint32 core size caps in level pixels. Each defaults to 256.</td>
</tr>
<tr>
<td><code>maximumLevels</code></td>
<td><code>number</code></td>
<td>Additional levels, from 0 to 32. Defaults to 0 and stops at 1 × 1.</td>
</tr>
<tr>
<td><code>policy</code></td>
<td><code>'mode'</code> or <code>'nearest'</code></td>
<td>Defaults to <code>'mode'</code> for integer bands. Omit for floats.</td>
</tr>
<tr>
<td><code>id</code></td>
<td><code>string</code></td>
<td>Optional identifier for diagnostics. Defaults to <code>raster-export-tiles</code>.</td>
</tr>
</tbody>
</table>
<p>Read <code>levels</code> for the selected level metadata, core dimensions and tile counts, and
<code>estimatedCommandNodeCount</code> for the maximum number of compute passes per tile.
<code>reservedByteLength</code> is the largest conservative per-tile reservation. It accounts for the
packed working copy of the source footprint, all owned pass buffers, mappable staging and
one copied CPU tile. The status word adds twelve bytes across GPU source storage, staging and
the CPU copy. Borrowed buffers, retained CPU tiles and driver overhead are outside the budget.
The input cell count and the nominal continuous coverage per output cell must fit in uint32.
Construction preflights 8 × 8 workgroup support, device storage bindings, backing buffers and
dispatch limits against the selected layout. Smaller tile caps or fewer levels can reduce the
largest footprint.</p>
<p>Float32 output is calibrated even at level zero. The preparation pass excludes zero-validity,
raw nodata and nonfinite samples before aggregation. Invalid output slots are NaN. Continuous
overviews carry sums and valid source counts across passes, so partial footprints and missing
samples are weighted by their usable base-pixel counts. An overview tile rejects a usable
calibrated magnitude above <code>2^127 / maximumCoverage</code>, where <code>maximumCoverage</code> is that level's
nominal footprint area in base pixels. This bounds intermediate sums. Level-zero tiles use the
finite float32 calibration range.</p>
<p>Integer labels preserve signedness and exact bits and require identity calibration. Each <code>'mode'</code>
pass chooses the most frequent valid label in the previous level and breaks ties toward the
smallest label. <code>'nearest'</code> picks the upper-left center on ties and preserves its validity. An
invalid integer slot contains zero with a zero mask word.</p>
<p>The fixture oracle compares odd-grid pyramid reassembly with CPU expectations and includes a
GDAL 3.11 and NumPy check for level shapes, geotransforms and reads. The GDAL check uses padded
integer footprints with independent axis factors, continuous averaging from the base and
progressive mode with smallest-label ties.</p>
<p>{/* lens:GPURasterExportTiles */}</p>
<p>Computation lens coverage is deferred to an export scenario with a tile consumer and recorded
readbacks (CG-IO-03).</p>
<h2 id="gpurasterorthorectification"><code>GPURasterOrthorectification</code></h2>
<p>Orthorectify one resident sensor band onto a caller-specified geographic grid using a
caller-decoded RPC00B camera and an elevation raster. Pass the band as <code>input</code> with
<code>imageWidth</code> and <code>imageHeight</code>. For a cropped image, provide the full-image integer
<code>imageOrigin</code> in line, sample order when packing the parameters, and include the image halo
required by the sampling method. The packer accepts RPC <code>pixelInterpretation: 'point'</code>
(default, pixel centers) or <code>'area'</code> (pixel corners). Both map to the same tile-relative sample
centers before the warp coefficients are packed.</p>
<p>The destination and DEM affines map column and row to WGS84 longitude and latitude in
degrees on one continuous longitude branch. Both grids can omit CRS metadata. If declared,
both must resolve to WGS84 geographic degrees. EPSG:4326 and OGC:CRS84 are equivalent under
the affine’s longitude-first convention, even when the authority lists latitude first.
Supplementary geographic WKT or PROJJSON may accompany the resolved authority, including
WKT2 GEODCRS and GEODETICCRS with two ellipsoidal axes in degrees. Any explicit datum in
<code>spatialContext</code> must resolve to WGS84. Use a nonsingular affine. North- or south-going rows,
rotation and shear are accepted. Area grids use half-cell offsets when composing destination
centers into DEM index coordinates. Point-grid affines already describe the centers.</p>
<p>Declare <code>elevationVerticalDatum: 'ellipsoidal'</code> for calibrated DEM heights in ellipsoidal
meters. For orthometric heights in meters, pass the named datum and a <code>geoid</code> on the same
longitude branch with matching <code>sourceVerticalDatum</code>. Supply packed <code>[0, 0, N]</code> sample
triples with <code>N</code> equal to ellipsoidal minus orthometric height, and a uint32 validity view.
<code>GPUDatumGridTransform</code> interpolates the signed undulation using all four valid corners.
The RPC uses ellipsoidal height <code>h = H + N</code>. An invalid corner or a point outside the geoid
lattice invalidates the result. If the DEM band also declares a vertical datum, it must
match <code>elevationVerticalDatum</code>.</p>
<p>DEM sampling is bilinear. Image <code>method</code> is <code>nearest</code>, <code>bilinear</code> (default), or <code>cubic</code>
with the shared Keys filter. Zero-weight DEM and image taps are skipped. Any out-of-bounds,
masked, nodata or nonfinite participating tap invalidates the result. Cubic may overshoot and
requires participating calibrated magnitudes at most 2^122. Sampling uses strict stencil
support without edge clamping. Each destination cell has one caller-owned float32
<code>output.values</code> entry and one uint32 <code>output.validity</code> entry. Failure of DEM coverage,
datum coverage, RPC evaluation or image sampling writes NaN and zero validity. Use distinct
input and output buffers.</p>
<p>Pack exactly 149 float32 words with <code>getGPURasterOrthorectificationParameterValues</code>. Repack
earlier 145-word payloads. Add the contributor with <code>graph.add(contributor)</code>, then compile
and submit the graph. Update buffer contents for replay. Repack the entire payload when
changing the camera, image origin, source pixel convention or affine at fixed grid shapes.
Keep band descriptors, datum lattice and binding layouts fixed for the compiled graph.</p>
<p>The host composes the affine and local RPC frame in binary64 from one validated snapshot of
the camera. The geoid stage uses split first-center and affine-step words for geographic
evaluation near decimal lattice boundaries. Use local tiles for subpixel work. Precision
also depends on affine conditioning, DEM precision, image tile size and camera coefficients.
Split any destination spanning an RPC longitude branch cut into separate grids. Projected
ground grids, occlusion correction, automatic grid selection and camera fitting remain open.</p>
<p>The destination and geoid grids allow up to 11,184,789 cells each. Image and DEM axes allow
up to 2^24 cells and each band allows up to 33,554,368 cells. Device buffer, binding and
conversion-dispatch limits may be lower. Both input conversions and the final binding count
are checked before scratch is declared. The orthometric path uses four graph-owned 12-byte
position planes and one 4-byte datum status plane per destination cell. Band conversion may
add two 4-byte planes per converted input cell. The final pass uses seven or eight storage
bindings, up to four DEM taps, the fixed RPC00B expansion and up to sixteen image taps
per destination cell.</p>
<h3 id="synthetic-fixture-provenance">Synthetic fixture provenance</h3>
<p>The tilted-camera and sloped-DEM fixture records six GDAL 3.12.4 <code>GDALWarp</code> results with
<code>gdalwarp -rpc -to RPC_DEM=...</code> options and Rasterio 1.5.1 in-memory GeoTIFFs. The signed
fixture adds 12 m to the DEM supplied to GDAL. The GPU route starts from the original
DEM and a synthetic +12 m geoid grid. GDAL values cover the common interpolation support and
outside-image cases. An independent binary64 camera and stencil reference covers the strict
edge and missing-tap rules. The implementation uses repository and published luma.gl
components. The cuGeo orthorectification capability informed scope.
<a href="https://gdal.org/en/stable/api/gdal_alg.html">GDAL RPC transformer options</a> · <a href="https://geodesy.noaa.gov/GEOID/GPSonBM96/gpsbms.html">NOAA height convention</a></p>
<p>{/* lens:GPURasterOrthorectification */}</p>
<p>{/* parameters: GPURasterOrthorectification generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterorthorectification-parameters"><code>GPURasterOrthorectification</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterOrthorectification</code>.</p>
<ul>
<li>Packer: <code>getGPURasterOrthorectificationParameterValues(options)</code>, writes <code>GPU_RASTER_ORTHORECTIFICATION_PARAMETER_LENGTH</code> <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterOrthorectificationParameterValues</code>:</p>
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
<td><code>pixelInterpretation</code> (optional)</td>
<td><code>'area' | 'point'</code></td>
<td>'point' gives pixel-center indices. 'area' gives GDAL's pixel-corner coordinates.</td>
</tr>
<tr>
<td><code>imageOrigin</code> (optional)</td>
<td><code>RPC00BLineSample</code></td>
<td>Full-image integer indices of the first tile pixel, in line/sample order. Defaults to [0, 0].</td>
</tr>
<tr>
<td><code>denominatorTolerance</code> (optional)</td>
<td><code>number</code></td>
<td>An axis fails when |denominator| &#x3C;= tolerance * sum(abs(denominator terms)). Defaults to 1e-6. The GPU also rejects denominators within its float32 roundoff bound, even when the requested tolerance is zero.</td>
</tr>
<tr>
<td><code>model</code></td>
<td><code>RPC00BModel</code></td>
<td>-</td>
</tr>
<tr>
<td><code>elevationGrid</code></td>
<td><code>GPURasterMetadata</code></td>
<td>-</td>
</tr>
<tr>
<td><code>destinationGrid</code></td>
<td><code>GPURasterMetadata</code></td>
<td>-</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpurasterbandcalibration"><code>GPURasterBandCalibration</code></h2>
<p>Materialize dimensionless reflectance and per-cell validity on the input grid. Check native
nodata and any source validity flag before scaling. A nonzero validity flag admits the source
sample. Invalid cells publish quiet NaN and validity zero. Finite negative, zero and
above-one reflectance remains valid when the source flags and nodata value admit it.</p>
<h3 id="gpurasterbandcalibration-parameters"><code>GPURasterBandCalibration</code> parameters</h3>
<p>Import <code>GPURasterBandCalibration</code> from <code>@luma-contributors/analysis/raster-analysis</code>.</p>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Type</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>grid</code></td>
<td><code>GPURasterMetadata</code></td>
<td>Original grid. The output preserves its row order, affine and CRS.</td>
</tr>
<tr>
<td><code>input</code></td>
<td><code>GPURasterBand</code></td>
<td>One buffer-backed or sampleable texture band, with optional packed validity and native nodata.</td>
</tr>
<tr>
<td><code>encoding</code></td>
<td><code>GPURasterBandCalibrationEncoding</code></td>
<td>The radiometric encoding of the samples actually stored.</td>
</tr>
<tr>
<td><code>output</code></td>
<td><code>GPURasterBandCalibrationOutput</code></td>
<td>Caller-owned packed <code>float32</code> values, <code>uint32</code> validity and optional one-row <code>uint32</code> <code>status.invalidCount</code>.</td>
</tr>
<tr>
<td><code>id</code> (optional)</td>
<td><code>string</code></td>
<td>Graph contributor ID. Defaults to <code>raster-band-calibration</code>.</td>
</tr>
</tbody>
</table>
<table>
<thead>
<tr>
<th><code>encoding.kind</code></th>
<th>Stored samples</th>
<th>Conversion</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>'sentinel-2-l2a-dn'</code></td>
<td>Original Sentinel-2 L2A SAFE DN in <code>uint32</code>. Supply <code>processingBaseline</code> in <code>NN.NN</code> form.</td>
<td>Zero DN is nodata. Before <code>04.00</code>, divide by 10,000. From <code>04.00</code> onward, subtract 1,000 in the DN domain before applying the reciprocal quantification. DN 1,000 then gives valid zero reflectance.</td>
</tr>
<tr>
<td><code>'asset-scale-offset'</code></td>
<td>Native <code>uint32</code>, <code>sint32</code> or <code>float32</code> samples with explicit <code>input.scale</code> and <code>input.offset</code> that round to finite float32.</td>
<td>Apply the asset's <code>raw * scale + offset</code> once. Supply its native nodata value, including <code>noDataValue: 0</code> for Sentinel-derived assets that reserve zero DN.</td>
</tr>
<tr>
<td><code>'harmonized-reflectance'</code></td>
<td>Already decoded <code>float32</code> reflectance.</td>
<td>Identity calibration. Source validity, native nodata and nonfinite samples still determine validity.</td>
</tr>
</tbody>
</table>
<p>Raw SAFE and harmonized modes accept omitted or identity scale and offset metadata. Use asset
mode with the actual stored coefficients for provider-shifted DN or product-specific coefficients.
The processing baseline alone cannot tell whether a provider has already applied the BOA offset.
<a href="https://sentiwiki.copernicus.eu/web/s2-products">Copernicus Sentinel-2 L2A product guidance</a></p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPURasterBandCalibration,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterBandCalibrationProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> bands</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Pick</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPURasterBandCalibrationProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'grid'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'input'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> calibration</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterBandCalibration</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  ...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">bands,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  encoding: {kind: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'sentinel-2-l2a-dn'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, processingBaseline: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'04.00'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(calibration);</span></span></code></pre>
<p>Pass <code>calibration.outputBand</code> to <code>GPURasterNBR</code>, <code>GPURasterEVI</code> or a
<code>GPURasterMosaicSource.bands</code> array on the matching grid. The band keeps the source band ID and
borrows the caller's values and validity views. It carries no source scale, offset or raw nodata
sentinel, so the next stage reads the published reflectance directly. <code>calibration.grid</code> captures
the source grid. The Sentinel-2 showcase composes calibration with masking, alignment, indices and
a mosaic. Its <strong>Copy computation record</strong> action includes effective coefficients, source windows,
graph node IDs and the Copernicus attribution. <a href="https://github.com/visgl/luma-contributors/tree/master/examples/deck/spatial-analysis-showcase/src/scenes/sentinel-l2a">Sentinel-2 showcase source</a></p>
<h3 id="limits">Limits</h3>
<p>Both storage routes require an invertible affine and a nonnegative integer overview level if
supplied. The grid has positive dimensions and at most 4,294,967,295 cells. Each packed buffer
view has exactly <code>width * height</code> elements except the optional one-element invalid count. A
texture view's sampled dimensions must match the grid. Nonzero aligned buffer offsets are
supported. Device storage, sampleable texture and dispatch limits also apply. Construction fixes
grid and band metadata, encoding and view bindings. Replay can replace samples and flags in the
captured input views.</p>
<p>Conversion uses one node, with an extra in-place gain node for raw <code>04.00</code> and later textures.
Requesting the invalid count adds two nodes. Work and output bytes scale linearly with cell count,
with no raster-sized scratch. Asset calibration requires finite float32 multiply and add
intermediates. Float32 nodata matches the stored float32 value exactly. Integer assets subtract a
native integer origin before conversion to float32. Float32 assets use a representable float32
origin where cancellation can occur. The residual at the origin uses the original metadata in
binary64 before rounding for the GPU. With scale <code>0.0001</code> and offset <code>-0.1</code>, both asset input
formats used by the Sentinel fixture (<code>uint32</code> and <code>float32</code>) publish exactly zero for DN 1,000.</p>
<p>{/* lens:GPURasterBandCalibration */}</p>
<h2 id="gpurastermosaic"><code>GPURasterMosaic</code></h2>
<p>Use <code>GPURasterReprojection</code> or <code>GPURasterTileReprojection</code> to resample each scene to the same
target grid before calling <code>graph.add(new GPURasterMosaic(props))</code>. For tiled scenes,
<code>GPURasterTileReprojection</code> assembles tiles on their source lattice and samples the assembly
onto the destination grid. Preserve the resulting affine, row order and validity in the mosaic inputs.</p>
<p>Pass the same ordered set of continuous bands for every source. Supply a nonzero clear <code>mask</code>
where a scene can contribute and zero for cloud or shadow. A source contributes only inside
its half-open <code>pixelBounds</code> and where every calibrated band is finite and valid.</p>
<table>
<thead>
<tr>
<th><code>rule.kind</code></th>
<th>Selection</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>first-valid</code></td>
<td>First eligible source in input order.</td>
</tr>
<tr>
<td><code>highest-quality</code></td>
<td>Largest finite, valid calibrated score from each source's <code>quality</code> band.</td>
</tr>
<tr>
<td><code>closest-date</code></td>
<td>Closest finite source date to <code>targetDate</code>, comparing the exact encoded float32 ticks in the same epoch and unit.</td>
</tr>
<tr>
<td><code>median</code></td>
<td>Componentwise median across eligible sources. An even count uses the average of the middle pair.</td>
</tr>
</tbody>
</table>
<p>Ranking ties go to the lowest source index. The crisp seam map in <code>output.sourceIndex</code> is
preserved through feathering. For a median it identifies the first eligible source equal to
either middle first-band value. Cells without an eligible source have <code>output.validity</code> zero,
NaN in every output band and source index <code>GPU_RASTER_MOSAIC_NO_SOURCE</code> (<code>0xffffffff</code>).
In closest-date mode, <code>rule.dates</code> holds one packed date per source and <code>rule.temporalContext</code>
declares the shared epoch and unit.</p>
<p>Pack the live settings with <code>getGPURasterMosaicParameterValues(grid, sourceCount, settings)</code>.
The float32 view has <code>GPU_RASTER_MOSAIC_PARAMETER_LENGTH</code> words. Omitted footprint bounds cover
the entire grid, and zero <code>featherWidth</code> disables blending. A positive width enables blending
where an eligible source edge is within that distance of the pixel center. The operation
normalizes all eligible sources' clamped distance ramps and falls back to the crisp value when
their sum is zero. Supply an <code>edgeDistance</code> band for irregular footprints or holes. Invalid or
negative supplied distances have zero weight. Widths and distances are in target-grid pixels.</p>
<p>To balance scenes, set <code>balance: true</code> and provide <code>output.balance</code>. The reference defaults to
source zero. For each source and band the fit uses direct clear, valid overlap with that reference.
The operation accumulates anchored, power-of-two-scaled float32 moments in fixed-order tiles and
evaluates residuals for the published correction. Each fit row <code>sourceIndex * bandCount + bandIndex</code>
has two consecutive float32 coefficients (gain, offset), a uint32 overlap count, a float32 RMS
residual and a uint32 status. The reference's identity fit reports its own valid pixel count.</p>
<table>
<thead>
<tr>
<th>Fit status</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>0</code></td>
<td>Successful fit or the identity reference.</td>
</tr>
<tr>
<td><code>1</code></td>
<td>Fewer valid overlap pixels than <code>minimumOverlapCount</code> (default 2).</td>
</tr>
<tr>
<td><code>2</code></td>
<td>Predictor scatter is zero at float32 precision.</td>
</tr>
<tr>
<td><code>3</code></td>
<td>Unrepresentable gain, offset, overlap correction or RMS, or an invalid reference or overlap threshold written directly to the parameter view. A nonzero gain that rounds to zero is unrepresentable.</td>
</tr>
</tbody>
</table>
<p>Refused fits publish identity coefficients and a NaN residual while retaining the overlap count.
The mosaic applies corrections before selection and blending. A correction outside finite float32
range excludes the whole source observation at that pixel. The affine, source and band counts and
order, rule kind, date context, balancing mode and optional bindings are fixed on construction.
Replay can change borrowed buffer and texture contents, including the packed settings.
The caller owns all input and output views. The graph owns scratch. Output band, validity and
source-index views can have extra capacity, and their trailing words stay untouched.</p>
<p>The operation accepts 1–16 sources and 1–16 continuous bands per source, up to 16,777,216 cells,
and at most 4,294,967,295 packed source-band cells before device limits. The fitted-reduction
dispatch also needs a uint32 index after padding to 64-lane tiles. Scratch and aligned views
are subject to the device's storage and allocation limits. Calibrated and texture-band conversion
uses published 8-by-8 passes subject to device dispatch limits.</p>
<h3 id="numerical-limits">Numerical limits</h3>
<ul>
<li>Very small relative feather weights can round or flush to zero before multiplication by
a band value. A finite contribution can therefore be lost across an extreme dynamic range.</li>
<li>Near-cancelling radiometric corrections can lose low bits. Separate and fused multiply-add
evaluation can differ across backends. For gain <code>1 + 2^-23</code>, offset <code>-2^46</code> and a source-only
pixel value of <code>2^46 - 2^23</code>, the corrected value can be <code>-1</code> or <code>0</code>.
Float32 significands can also lose fit sensitivity across very large ranges.</li>
</ul>
<p>{/* lens:GPURasterMosaic */}</p>
<p>{/* parameters: GPURasterMosaic generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurastermosaic-parameters"><code>GPURasterMosaic</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterMosaic</code>.</p>
<ul>
<li>Packer: <code>getGPURasterMosaicParameterValues(grid, sourceCount, settings?)</code>, writes <code>GPU_RASTER_MOSAIC_PARAMETER_LENGTH</code> <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>Pick&#x3C;GPURasterMetadata, 'width' | 'height'></code>)</li>
<li><code>sourceCount</code> (<code>number</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterMosaicParameterValues</code>:</p>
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
<td><code>featherWidth</code> (optional)</td>
<td><code>number</code></td>
<td>Target-grid pixels. Zero disables feathering. Default 0.</td>
</tr>
<tr>
<td><code>targetDate</code> (optional)</td>
<td><code>number</code></td>
<td>Target date in ticks relative to the acquisition dates' epoch. Default 0.</td>
</tr>
<tr>
<td><code>minimumOverlapCount</code> (optional)</td>
<td><code>number</code></td>
<td>Valid common pixels required per nonreference fit, in [2, 16777216]. Default 2.</td>
</tr>
<tr>
<td><code>referenceSourceIndex</code> (optional)</td>
<td><code>number</code></td>
<td>Zero-based index of the scene that defines the radiometric scale. Default 0.</td>
</tr>
<tr>
<td><code>pixelBounds</code> (optional)</td>
<td><code>readonly (readonly [number, number, number, number])[]</code></td>
<td>Half-open [left, top, right, bottom] per source. Unspecified entries cover the whole grid.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpurastertopographiccorrection"><code>GPURasterTopographicCorrection</code></h2>
<p>Apply local solar illumination correction to one aligned band of unitless reflectance per
instance. Pass slope and downslope aspect from <code>GPUTerrainDerivatives</code> with
<code>slopeUnits: 'degrees'</code>. Use the terrain producer's ground cell-size mode for the DEM.
Pass geometric solar azimuth and altitude from <code>GPUSolarPosition</code> with <code>refraction: false</code>.
Use one row for both solar angles for scene-wide sun, or one row per cell for both angles.
Slope is in [0°, 90°] and altitude is in [−90°, 90°]. Aspect and solar azimuth are
clockwise bearings in [0°, 360°) and must use the same north reference. A flat slope may
use aspect −1. Align grid north to the solar bearing frame on rotated or projected grids.</p>
<p>Let <code>horizontal = sin(altitude)</code> and
<code>local = cos(slope) * horizontal + sin(slope) * cos(altitude) * cos(azimuth - aspect)</code>,
with angles converted to radians. For a usable cell the result is
<code>reflectance * (horizontal + C) / (local + C)</code>. Zero C gives cosine correction.
For C-correction, supply a band-specific intercept-to-slope ratio that is finite in
float32. A signed C is accepted when the magnitude of the shifted denominator exceeds
<code>minimumCosine</code>. Corrected reflectance can be negative or greater than one. Supply a
cast-shadow mask on the source band to exclude occlusion by distant terrain.</p>
<p>The input band mask and exact raw nodata apply before calibration. A nonzero optional
<code>terrain.validity</code> word marks a usable terrain sample. The outputs are caller-owned packed
views with one row per pixel. Inspect the status word using
<code>GPU_RASTER_TOPOGRAPHIC_CORRECTION_STATUS</code>. More than one bit can be set.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>incidenceCosine</code></td>
<td>Signed float32 local incidence in [−1, 1] wherever the terrain and sun angles are usable, including shadow, grazing and missing reflectance. Invalid geometry yields NaN.</td>
</tr>
<tr>
<td><code>values</code></td>
<td>Corrected float32 reflectance, or NaN at an invalid pixel.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td>uint32 one for a usable correction and zero otherwise.</td>
</tr>
<tr>
<td><code>status</code></td>
<td>uint32 bitmask. Zero indicates a usable correction.</td>
</tr>
</tbody>
</table>
<table>
<thead>
<tr>
<th>Bit</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>invalidGeometry</code> (1)</td>
<td>Terrain is masked or a required angle is missing or outside its range.</td>
</tr>
<tr>
<td><code>shadow</code> (2)</td>
<td>The sun is below the horizon or local incidence is below the negative cutoff. Night is reported even with missing terrain.</td>
</tr>
<tr>
<td><code>grazing</code> (4)</td>
<td>With usable geometry and the sun on or above the horizon, the local cosine magnitude or horizontal cosine is at or below the cutoff.</td>
</tr>
<tr>
<td><code>invalidParameters</code> (8)</td>
<td>C is nonfinite or the packed cutoff is out of range.</td>
</tr>
<tr>
<td><code>invalidReflectance</code> (16)</td>
<td>The input is masked, nodata or nonfinite before or after calibration.</td>
</tr>
<tr>
<td><code>undefinedCorrection</code> (32)</td>
<td>The shifted denominator is too small, or the corrected magnitude is unsafe in float32.</td>
</tr>
</tbody>
</table>
<p>Shadow and grazing use the unshifted cosines. The GPU reduces bearing differences to
the shortest arc and folds angles into [0°, 45°] for float32 polynomial evaluation.
Classification near a cutoff is sensitive to float32 rounding. The amplified-product
guard leaves a small margin below the maximum finite float32 for division rounding.</p>
<p>The grid cell count must fit uint32. Packed bindings and backing allocations must fit
device limits. Direct float32 buffer input with identity calibration and no raw nodata
uses two passes and one scratch word per pixel. Other supported scalar buffers and
sampleable textures use one additional calibration or gather pass and two additional
scratch words per pixel. The conversion dispatch also has device-specific axis limits.
Each dispatch uses at most eight storage bindings. Writable byte ranges must be
disjoint from other inputs and outputs. Disjoint ranges can share a backing buffer
when their read and write bindings are in separate passes.</p>
<p>Add each band with a distinct contributor ID and place producers before their consumers.
<code>correctedBand</code> borrows the published value and validity views for a consumer such as
<code>GPURasterSAVI</code> or <code>GPURasterMosaic</code>. Write new angles and packed settings to the existing
buffers to replay the graph.</p>
<p>{/* lens:GPURasterTopographicCorrection */}</p>
<h3 id="gpurastertopographiccorrectionoperation"><code>GPURasterTopographicCorrectionOperation</code></h3>
<p>For a named <code>GPUGraph</code> operation, bind one packed buffer band, the terrain and sun views,
the packed settings, and all four output views by logical value name. The operation
allocates one row per pixel for each output. Use the direct contributor for texture-backed
input or to borrow its <code>correctedBand</code> property.</p>
<p>{/* parameters: GPURasterTopographicCorrection generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurastertopographiccorrection-parameters"><code>GPURasterTopographicCorrection</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterTopographicCorrection</code>.</p>
<ul>
<li>Packer: <code>getGPURasterTopographicCorrectionParameterValues(settings?)</code>, writes <code>GPU_RASTER_TOPOGRAPHIC_CORRECTION_PARAMETER_LENGTH</code> (2) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterTopographicCorrectionParameterValues</code>:</p>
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
<td><code>cCoefficient</code> (optional)</td>
<td><code>number</code></td>
<td>Finite band-specific C (regression intercept divided by slope). Zero selects cosine correction.</td>
</tr>
<tr>
<td><code>minimumCosine</code> (optional)</td>
<td><code>number</code></td>
<td>Minimum usable cosine. Defaults to 0.0001 and must be in [1e-6, 1) after float32 rounding.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="addrasterstackalignmentrecipe"><code>addRasterStackAlignmentRecipe</code></h2>
<p>Import <code>addRasterStackAlignmentRecipe</code> and <code>getGPURasterStackAlignmentPixelBounds</code>
from <code>@luma-contributors/analysis/raster-analysis</code>. Add the recipe to a caller-owned graph
to put an ordered set of resident raster bands on one destination grid before compositing.</p>
<p>Continuous measurements use strict bilinear by default. Every nonzero-weight tap must be
valid. The GDAL 3.12.4 bilinear fixture includes a masked tap for which GDAL still returns a
value and the recipe marks the sample invalid. With <code>method: 'average'</code>, the recipe uses a
published overview on a shared integer lattice or a covered-area mean on supported off-lattice
grids. Categorical bands use native integer mode by default, with ties choosing the smallest
label. Use <code>method: 'nearest'</code> for upsampling, off-lattice grids or reprojection.</p>
<p>Choose <code>kind: 'total'</code> for extensive measurements. Each valid source-cell total is distributed
by the fraction of its area overlapping each destination cell. Average and total require
<code>cellSizeMode: 'uniform'</code>, so overlap is measured in square grid units, including square degrees
for a geographic affine. Use a suitable planar grid when fractions must represent physical area.
Conservative routes require same-CRS, axis-aligned area grids with matching axis directions.
Positive overlaps are retained at exact rational or 2⁻³² source-cell fixed-point precision.
Windowing and clipping operate on the destination after remapping and can reduce the retained total.</p>
<p>{/* lens:addRasterStackAlignmentRecipe */}</p>
<h3 id="parameters">Parameters</h3>
<table>
<thead>
<tr>
<th>Field</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>destinationGrid</code></td>
<td>Output dimensions, affine, pixel interpretation and CRS metadata.</td>
</tr>
<tr>
<td><code>bands</code></td>
<td>Ordered source grids, packed bands, kinds and methods. Float32, uint32 and sint32 measurements apply scale and offset once after native validity and nodata checks. Categorical bands require identity calibration and preserve uint32 or sint32 labels.</td>
</tr>
<tr>
<td><code>pixelBounds</code></td>
<td>Optional packed uint32 <code>[left, top, right, bottom)</code> in destination pixels. Use <code>getGPURasterStackAlignmentPixelBounds(destinationGrid, bounds)</code> to validate and pack the edges. Write new words before submission to move the window. Invalid bounds invalidate the entire destination.</td>
</tr>
<tr>
<td><code>clip</code></td>
<td>Optional destination-aligned polygon zone rows. <code>0xffffffff</code> means outside and row zero is a valid feature. Forward the rasterizer's <code>status.overflow</code> to invalidate incomplete rasterizations.</td>
</tr>
<tr>
<td><code>output.bands</code></td>
<td>One destination per input. Each needs packed values, packed uint32 validity and a one-word uint32 <code>status.invalidCount</code>. Give each writable view a separate buffer disjoint from input buffers. Use <code>id</code> to distinguish repeated source-local band IDs.</td>
</tr>
</tbody>
</table>
<p>Each submission writes the full destination prefix, including invalid padding. Measurements
publish calibrated float32 values. Invalid floats are NaN and invalid integer words are all ones.
Use validity to distinguish missing cells from valid values. <code>result.outputs.grid</code> and
<code>result.outputs.bands</code> can be passed to <code>GPURaster</code>. The returned band views retain the caller's
byte offsets and describe exactly the destination grid, leaving spare capacity untouched.
Conservative routes also return graph-owned pre-clip <code>coveredArea</code> and <code>rowStatus</code> views.
Status codes are 0 for a usable result, 1 for no usable overlap at remapper precision and 2 for
nonfinite arithmetic. Destroy the compiled graph before calling <code>result.destroy()</code> to release
reprojection parameter buffers.</p>
<p>Limits are 128 bands, 2²⁴ cells per axis, and a uint32-addressable cell count, subject to device
storage and dispatch limits. Cross-CRS bilinear and nearest need a caller-supplied compiled
destination-to-source inverse projection. Projected area grids allow at most 2²³ cells per axis,
and float32 projection input error must stay below half a destination pixel. Aligned overview
scales range from 1 to 8 per axis. A continuous overview footprint's sum of absolute calibrated
samples must fit in float32. Nonfinite accumulation invalidates the result and increments
<code>invalidCount</code>. Conservative remapping admits at most 256 candidate source cells per destination
cell.</p>
<h2 id="conservative-remapping-rs03">Conservative remapping (RS03)</h2>
<p><code>GPURasterConservativeRemapping</code> takes axis-aligned Cartesian source and destination grids, each with positive spacing and a lower-left corner origin. Source values are row-major. The GPU generates rectangular overlap areas in bounded graph scratch and accumulates them per destination cell. Each destination may examine at most <code>MAXIMUM_CONSERVATIVE_CANDIDATE_CELLS</code> (256) source candidates. Unsupported ratios fail at construction.</p>
<p>For each axis, the planner computes the spacing ratio and relative origin offset in source-cell units using host double precision. It prefers an exact common denominator of at most 4096 when the resulting integer edges fit the signed 32-bit range. A tolerance in source-cell units also recovers intended alignments for decimal spacings such as <code>0.1</code> into <code>0.3</code>. Translating both grids leaves the weights unchanged when the represented relative offset is preserved. In the rational plan, every edge is an integer number of units, so a destination cell assigns zero weight to source cells it only touches. Otherwise, the plan uses whole cells plus a <code>2^-32</code> fraction. Those fixed-point edge positions are within <code>(destination axis cell count + 1) * 2^-33</code> source cells of the positions defined by the binary64 ratio and offset. The plan drops overlaps of at most <code>max(1e-6 of the smaller cell, destination axis cell count * 2^-31)</code> source cells. Overlap areas and the accumulated value use float32.</p>
<p>Construction captures both grids, the normalization and weight modes, and the view bindings. The <code>props</code> property exposes the read-only snapshot. To change these settings or bind different views, construct a new contributor. The contents of the captured source values and mask views can change between executions.</p>
<p><code>normalization</code> is required:</p>
<ul>
<li><code>destination-area</code>: divide the valid overlap-weighted sum by the full destination cell area. Uncovered and invalid source area contribute zero to the numerator.</li>
<li><code>covered-area</code>: divide by valid covered area, preserving a constant intensive field on partially covered cells.</li>
<li><code>extensive</code>: treat values as source-cell totals and redistribute the fraction of each source cell's area.</li>
</ul>
<p><code>output.values</code>, <code>output.coveredArea</code> and <code>output.status</code> have one row per destination cell. Status is 0 for a finite result, 1 for no valid overlap, or 2 for nonfinite arithmetic. A dynamic <code>mask</code> buffer and nonfinite input values exclude observations from both numerator and covered area. By default geometry weights are graph-owned scratch rebuilt each execution. To retain them, supply <code>preparedWeights: {indices, areas}</code> with packed uint32/float32 views, each of length <code>destination.width * destination.height * stride</code>, where <code>stride = (ceil(destination.spacing[0]/source.spacing[0])+1) * (ceil(destination.spacing[1]/source.spacing[1])+1)</code>. <code>weightMode: 'prepare'</code> writes them and applies the current values. After that graph submission completes, import the same caller-owned buffers into another graph and use <code>weightMode: 'reuse'</code>: this emits only the sparse accumulation kernel. Both grids, ordering, stride and area units must remain identical; rebuild after geometry changes. Observation values, finite filtering and masks are reread on every application, so QA changes do not invalidate geometry weights. No hidden cache, preparation submission or CPU readback occurs. Curvilinear grids, spherical areas and geographic reprojection are outside this operator.</p>
<p>For per-cell source corners, use <a href="#gpurastercurvilinearconservativeremapping">curvilinear conservative remapping</a>.</p>
<h2 id="gpurastercurvilinearconservativeremapping"><code>GPURasterCurvilinearConservativeRemapping</code></h2>
<p>Import <code>GPURasterCurvilinearConservativeRemapping</code> from
<code>@luma-contributors/analysis/raster-analysis</code> and add it with <code>graph.add(producer)</code>. It maps
a row-major scalar field on curvilinear quadrilaterals to a rectilinear Cartesian grid.
Provide four cyclic <code>float32x2</code> corners per source cell. Either winding works, including for
concave simple quadrilaterals of positive area. Convert a world corner <code>(x, y)</code> to
<code>((x - originX) / spacingX, (y - originY) / spacingY)</code> before packing it. Destination
<code>origin</code> is the lower-left cell edge and both spacings are positive. The destination affine
defines the coordinate frame and output row order, increasing y by row. Each normalized
corner coordinate must be finite and within ±4,194,304. Use local windows where float32
coordinates cannot resolve source edges. Supply disjoint source interiors for union coverage.</p>
<p><code>spatialContext</code> defaults to native planar coordinates. An explicit context must use a
native planar area metric. Supply a one-word <code>float32</code> <code>parameters</code> view with the positive
normal physical area of a destination cell. Pack it with
<code>getGPURasterCurvilinearConservativeRemappingParameterValues(destination)</code>. Writing a new
parameter updates the scale of <code>output.coveredArea</code> on replay. Corners and bounds stay in the
same destination cell frame.</p>
<p>The GPU indexes source bounds, splits each candidate quad along an interior diagonal, and
clips the two triangles to the destination cell. Exact orientation over represented
coordinates classifies the diagonal and rejects boundary-only contact. Determinants are accumulated
exactly over the represented clipped vertices. Clipping intersections, rounded areas and
application use float32. This implements the first-order area-weight formula of
<a href="https://journals.ametsoc.org/view/journals/mwre/127/9/1520-0493_1999_127_2204_fasocr_2.0.co_2.xml">Jones (1999)</a>
for constant source-cell values and straight planar edges. Spherical area, CRS conversion and
higher-order reconstruction are outside its scope.</p>
<ul>
<li><code>destination-area</code> divides the overlap-weighted sum by the full destination cell area.</li>
<li><code>covered-area</code> divides the overlap-weighted sum by valid covered area.</li>
<li><code>extensive</code> redistributes a source total by the fraction of that source cell that overlaps.</li>
</ul>
<p>Nonfinite values and zero <code>mask</code> words contribute to neither the numerator nor covered area.
The three output views have one row per destination cell. <code>output.coveredArea</code> is in squared
destination coordinate units. Decode <code>output.status</code> with <code>GPU_RASTER_CURVILINEAR_REMAP_STATUS</code>.</p>
<table>
<thead>
<tr>
<th>Code</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td>0</td>
<td>Finite value and covered area.</td>
</tr>
<tr>
<td>1</td>
<td>No valid overlap. Value is NaN and covered area is zero.</td>
</tr>
<tr>
<td>2</td>
<td>Arithmetic outside the supported range. Value is NaN and covered area is retained when it is safely representable.</td>
</tr>
<tr>
<td>3</td>
<td>Candidate or BVH visit budget exhausted. Value and covered area are NaN.</td>
</tr>
<tr>
<td>4</td>
<td>Invalid source geometry. Preparation withholds all destination values and covered areas.</td>
</tr>
</tbody>
</table>
<p>Exact predicates accept normal float32 coordinates and zero. Unsupported determinant exponents
and unrepresentable positive-overlap metrics can produce status 2. Potentially subnormal
products or intermediate signed-sum overflow can produce status 2 even when the final result
would fit.</p>
<p><code>maximumCandidates</code> defaults to 16 and accepts 1–256. It caps the positive overlaps and sets
the weight stride per destination. <code>maximumNodeVisits</code> defaults to 4,096 and accepts
1–4,096. Broad or spatially disordered cells can exhaust it even when few cells overlap.
The source cell count and each destination axis are capped at 1,048,576. The destination
cell count times the stride is capped at 2^30 rows, subject to device binding limits.</p>
<p>By default the graph prepares weights in scratch each execution. For retention, bind
caller-owned <code>preparedWeights.indices</code> (<code>uint32</code>) and <code>preparedWeights.areas</code>
(<code>float32x2</code>) with destination cell count times stride rows, and <code>preparedWeights.status</code>
(<code>uint32x2</code>) with destination cell count rows. Each area row is
<code>[overlap / destinationArea, overlap / sourceArea]</code>. Each status row is
<code>[livePrefixLength, geometryCode]</code>. Only the prefix of each destination's weights is readable.
After the prepare graph completes, import those same buffers with <code>weightMode: 'reuse'</code> and
the same source row order, normalized grid geometry and stride. Reuse needs no corners.
Values, mask, normalization and the physical area scale can differ. Prepare again whenever
geometry in the destination cell frame changes.</p>
<p>{/* lens:GPURasterCurvilinearConservativeRemapping */}</p>
<p>{/* parameters: GPURasterCurvilinearConservativeRemapping generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurastercurvilinearconservativeremapping-parameters"><code>GPURasterCurvilinearConservativeRemapping</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterCurvilinearConservativeRemapping</code>.</p>
<ul>
<li>Packer: <code>getGPURasterCurvilinearConservativeRemappingParameterValues(destination)</code>, writes the <code>float32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterCurvilinearConservativeRemappingParameterValues</code>:</p>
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
<td><code>spacing</code></td>
<td><code>readonly [number, number]</code></td>
<td>-</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="glcm-texture-rs04">GLCM texture (RS04)</h2>
<p><code>GPURasterTexture</code> processes one supplied integer <code>offset</code> direction at a time. It quantizes to 2–32 levels using a supplied finite increasing <code>range</code>, clamps out-of-range values, and builds a private histogram for a square window with radius 1–8. Both endpoints must be inside the clipped window and pass the per-cell <code>mask</code> and finite-value checks. Symmetric mode inserts the reverse pair too, including diagonal pairs, and <code>pairCount</code> includes those reverse insertions.</p>
<p>Construction captures the grid, quantization settings, window settings, and view bindings. To change the number of levels, range, radius, offset, or symmetry setting, create a new contributor.</p>
<p><code>features</code> has seven floats per cell: contrast, dissimilarity, homogeneity, angular second moment, energy, correlation and natural-log entropy. All properties use normalized pair frequencies. Correlation is 1 when either marginal variance is effectively zero; no pairs produces seven NaNs. <code>requiredHalo</code> equals the radius because no pair endpoint outside the window is read. Evaluate on a halo-expanded source and retain only core outputs to avoid tile seams. Multiple directions are separate calls; there is no implicit direction averaging.
Range endpoints must remain finite, strictly increasing and have a finite positive span after
float32 conversion. The captured float32 endpoints define equally spaced internal boundaries,
computed on the host and rounded upward to the smallest float32 value at least as large as each
boundary. The shader compares each sample directly against these boundaries: equality enters the upper bin.
Values outside the range clamp to the first or last bin; the high endpoint belongs to the last bin.
Distinct host endpoints that collapse in float32 are rejected. No shader quotient determines a bin.</p>
<p>For range <code>[0, 25]</code> and five levels, boundaries are <code>[5, 10, 15, 20]</code>; samples <code>[0, 5]</code>
occupy bins <code>[0, 1]</code>, giving contrast 1 for their pair. With four levels and host range
<code>[10000000.49, 10000002.51]</code>, the captured endpoints are <code>[10000000, 10000003]</code>.
The three upward-rounded boundaries are <code>[10000001, 10000002, 10000003]</code>; samples
<code>[10000000, 10000002]</code> occupy bins <code>[0, 2]</code>, giving contrast 4. Both examples use a two-cell
row, radius 1 and offset <code>[1, 0]</code>, so each cell's window contains that one directed pair.</p>
<p>Range <code>[0, 77]</code> with 11 levels has boundaries at exact multiples of 7. Samples <code>[56, 63]</code>
land on boundaries and enter bins <code>[8, 9]</code>. In the same two-cell setup, their single directed
pair gives contrast <code>(9 - 8)^2 = 1</code> in both cells' windows.</p>
<h2 id="gpurasterstructuretensor"><code>GPURasterStructureTensor</code></h2>
<p>Import <code>GPURasterStructureTensor</code> from <code>@luma-contributors/analysis/raster-analysis</code>. Pass one
scalar <code>input</code> band backed by a packed buffer or sampled texture, its <code>grid</code>, packed <code>parameters</code>,
and caller-owned <code>output</code> views. Submit it with <code>graph.add(new GPURasterStructureTensor(props))</code>.
Use <code>getGPURasterStructureTensorParameterValues(settings, grid)</code> with a six-word float32
<code>GPUParameterBuffer</code>. The packer writes the four coefficients of the inverse transpose of the
affine's linear basis, followed by <code>harrisK</code> (default 0.05) and <code>minimumResponse</code> (default 0).
Repack for the active affine when replaying. The grid shape, band metadata, stencil, integration
scale, boundary mode, corner window and response, and view shapes are fixed at construction.</p>
<p>The default <code>gradientOperator: 'sobel'</code> uses raw weights, so a unit interior pixel ramp yields a
derivative of eight. <code>'central-difference'</code> yields one. Paired taps subtract native samples before
multiplying by the band's scale. The additive calibration offset cancels. Integer nodata comparison
and sample subtraction use the native integer domain. The inverse transpose transforms the two
pixel derivatives into a world-space gradient before its outer product. Rotation, shear, unequal
pixel sizes and reversed axes are supported in native planar units.</p>
<p>Gaussian integration is separable with radius <code>floor(4 * integrationSigma + 0.5)</code>. The default
sigma is one pixel and zero gives pointwise products. <code>'reflect'</code> repeats the edge sample at
reflection and <code>'nearest'</code> clamps. A valid center needs both derivatives, including every nonzero
stencil tap. Unusable neighbor gradients contribute no weight. One normalization after both
Gaussian passes gives a shared two-dimensional masked denominator.</p>
<table>
<thead>
<tr>
<th>Dense output</th>
<th>Format</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>tensor</code></td>
<td><code>float32x3</code></td>
<td>Packed <code>[Axx, Axy, Ayy]</code> in the world x/y basis.</td>
</tr>
<tr>
<td><code>eigenvalues</code></td>
<td><code>float32x2</code></td>
<td><code>[largest, smallest]</code>. The smallest is the Shi–Tomasi response.</td>
</tr>
<tr>
<td><code>coherence</code></td>
<td><code>float32</code></td>
<td>Eigenvalue gap divided by the trace, or zero for a zero tensor.</td>
</tr>
<tr>
<td><code>orientation</code></td>
<td><code>float32</code></td>
<td>Principal gradient axis in radians from world +x toward +y, modulo π.</td>
</tr>
<tr>
<td><code>harrisResponse</code></td>
<td><code>float32</code></td>
<td>Determinant of the tensor minus <code>harrisK * trace²</code>.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td><code>uint32</code></td>
<td>One for a usable cell. Zero accompanies NaNs in the dense float views.</td>
</tr>
</tbody>
</table>
<p>All dense views retain the input affine and row order and have one row per cell. Use a separate
buffer for every writable view, disjoint from the inputs. Orientation lies in [−π/2, π/2], with +π/2
for a vertical axis and zero for an exactly isotropic tensor. A zero integration radius uses the
rank-one identities for a zero determinant and smallest eigenvalue. Constant valid fields publish
finite zeros. The encoded affine basis must remain finite and nonsingular. An invalid basis
invalidates every cell and clears corner status. Dense results outside the float32 range are invalid.</p>
<p>With <code>output.corners</code>, select <code>'harris'</code> (default) or <code>'shi-tomasi'</code> as <code>cornerResponse</code>. A peak
must exceed <code>minimumResponse</code> and win within a clipped square of radius <code>cornerSuppressionRadius</code>
(default 1). For ties within the window, the earlier row-major cell wins. The compact <code>uint32</code> ID
list contains zero-based cell indices in row-major order. Its three one-row <code>uint32</code> status views
report <code>requiredCount</code> before truncation, <code>count</code> clamped to the list capacity, and <code>overflow</code> when
any peaks were dropped. Capacity zero still reports all three status words. The list tail is unspecified.</p>
<p>Grid axes range from 1 to 65,535 with at most 2³⁰ cells. The largest scratch binding uses 16 bytes
per cell, so a 128 MiB binding allows at most 8,388,608 cells. Gaussian sigma is 0–8, giving a maximum
radius of 32 pixels. Corner suppression radius is an integer from 0 to 8 pixels and corner capacity
ranges from zero to the cell count. <code>harrisK</code> is in [0, 1] and <code>minimumResponse</code> must be finite in
float32. An unsmoothed outer product outside float32 range invalidates every output that assigns it
positive Gaussian weight, even when the exact Gaussian average fits. Integrated Harris determinants
within the radius-dependent float32 rounding bound are treated as zero. Subnormal results follow the
device's float32 behavior.</p>
<p>On fully valid identity-affine inputs, compare the default Sobel route to scikit-image with
<code>order='rc'</code>, the same boundary mode and sigma, and calibrated physical intensities supplied as a
floating-point array. scikit-image rescales integer arrays before taking derivatives. Its
<code>[Arr, Arc, Acc]</code> maps to <code>[Ayy, Axy, Axx]</code>. For border comparisons, evaluate the Harris and
Shi–Tomasi formulas on the tensor produced with the same boundary mode.</p>
<p>{/* lens:GPURasterStructureTensor */}</p>
<h3 id="gpurasterstructuretensoroperation"><code>GPURasterStructureTensorOperation</code></h3>
<p>Add the operation to a <code>GPUGraph</code> with logical names for a packed buffer band's <code>values</code>,
optional input <code>validity</code>, <code>parameters</code>, and each output view. Set <code>output.corners.capacity</code>
when binding a corner list. Dense layout, corner order and status meanings match the direct
contributor. Use the direct contributor for texture-backed bands.</p>
<p>{/* parameters: GPURasterStructureTensor generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterstructuretensor-parameters"><code>GPURasterStructureTensor</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterStructureTensor</code>.</p>
<ul>
<li>Packer: <code>getGPURasterStructureTensorParameterValues(settings, grid)</code>, writes <code>GPU_RASTER_STRUCTURE_TENSOR_PARAMETER_LENGTH</code> (6) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterStructureTensorParameterValues</code>:</p>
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
<td><code>harrisK</code> (optional)</td>
<td><code>number</code></td>
<td>Harris penalty in [0, 1]. Defaults to 0.05.</td>
</tr>
<tr>
<td><code>minimumResponse</code> (optional)</td>
<td><code>number</code></td>
<td>Exclusive lower bound in the selected response's units. Defaults to 0.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="temporal-stacks-rs06">Temporal stacks (RS06)</h2>
<p><code>GPURasterTemporal</code> accepts a cell-major regular-time stack of up to 256 slices, with optional <strong>per-observation</strong> QA. Nonfinite observations or zero QA are omitted without compressing original date indices.</p>
<p><code>operation</code> selects <code>mean</code>, <code>minimum</code>, <code>maximum</code>, <code>median</code> or <code>savitzky-golay</code>. Composites write one result per cell. Extrema use the earliest original slice on ties. The median is the middle stable-sorted observation for odd counts, or the average of the two middle observations for even counts. <code>chosenSlice</code> reports the actual selected acquisition; means, even medians and smoothing write <code>0xffffffff</code>. <code>validCount</code> reports accepted observations per cell or fitting window.</p>
<p>Savitzky–Golay writes one result for every original observation. <code>windowLength</code> is odd, 3–15, no longer than the stack; <code>polynomialOrder</code> is 0–3 and less than the window length. <code>edgeMode: 'interp'</code> (default) shifts a full-width window inward at edges and evaluates the fitted polynomial at the target date; <code>'truncate'</code> clips the centered window. Missing observations trigger an actual QR refit on the remaining original time coordinates. Signed coefficients are never renormalized. Status is 0 for a fit, 1 for fewer than degree+1 valid samples, or 2 for rank/nonfinite failure. For composites, status is 0 or 1 for empty support. With <code>dateAxis</code> (<a href="/luma-contributors/docs/api/gpu-raster/raster-time-series#irregular-date-axis">irregular date axis</a>) the polynomial is fitted on real elapsed time across the same window of neighbouring acquisitions; without it the fit uses slot indices. Composites ignore the dates. There is no implicit resampling.</p>
<h3 id="ndvi-to-temporal-mean">NDVI to temporal mean</h3>
<p>Date images concatenated as <code>[date0 cell0, date0 cell1, date1 cell0, date1 cell1]</code> are
period-major. <code>GPURasterTemporal</code> expects <code>[cell0 date0, cell0 date1, cell1 date0, cell1 date1]</code>.
Transpose both the values and their per-observation validity before reducing:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterNDVI, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterBufferBand} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-raster'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCubeLayoutTranspose} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterTemporal} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> acquisitions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> readonly</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  {</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">nearInfrared</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterBufferBand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">red</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterBufferBand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  {</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">nearInfrared</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterBufferBand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">red</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterBufferBand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Each date has two cells (width 2, height 1); stack buffers have four rows.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> dateMajorNDVI</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> dateMajorQA</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> cellMajorNDVI</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> cellMajorQA</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// All four composite output ports have two rows, one per cell, in separate buffers.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> validCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> chosenSlice</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> status</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> cellCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sliceCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">acquisitions.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">forEach</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">((</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">bands</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">dateIndex</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(dateMajorNDVI.buffer, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: cellCount,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    byteOffset: dateMajorNDVI.byteOffset </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> dateIndex </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> cellCount </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">*</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 4</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  });</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> outputValidity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(dateMajorQA.buffer, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: cellCount,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    byteOffset: dateMajorQA.byteOffset </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> dateIndex </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> cellCount </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">*</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 4</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  });</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterNDVI</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`ndvi-date-\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">dateIndex</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, width: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, height: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">bands, output, outputValidity</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">addToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCubeLayoutTranspose</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'ndvi-layout'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, values: dateMajorNDVI, from: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'period-major'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  cellCount, periodCount: sliceCount, output: cellMajorNDVI</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCubeLayoutTranspose</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'qa-layout'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, values: dateMajorQA, from: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'period-major'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  cellCount, periodCount: sliceCount, output: cellMajorQA</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterTemporal</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  cellCount, sliceCount, values: cellMajorNDVI, mask: cellMajorQA,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  operation: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'mean'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, output: {values, validCount, chosenSlice, status}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<p>For NIR <code>[1,3]</code>, red <code>[1,2]</code> on date 0 and NIR <code>[4,2]</code>, red <code>[1,0]</code> on date 1,
the date outputs are <code>[0,0.2]</code> and <code>[0.6,1]</code>. The transpose gives <code>[0,0.6,0.2,1]</code>, so
means are <code>[0.3,0.6]</code>, counts <code>[2,2]</code>, chosen slices <code>[0xffffffff,0xffffffff]</code> and status
<code>[0,0]</code> (within float32 tolerance for means). Reading the concatenation directly as cell-major
would instead produce the wrong means <code>[0.1,0.8]</code>.</p>
<p>Externally supplied cloud/QA flags must first intersect the source validity (or the NDVI validity)
and use the same period-major layout before the matching uint32 transpose. Zero means missing;
nonzero means usable. Texture acquisitions need the explicit gather or texture-capable zero-adjustment SAVI
route in <a href="/luma-contributors/docs/api/gpu-raster/spectral-indices">spectral indices</a>. Keep all per-date views on the same graph;
do not import the same physical buffer separately for each date.</p>
<h2 id="translation-registration-rs07">Translation registration (RS07)</h2>
<p>Registration captures options, grid metadata and the output map at construction. Later edits to
the caller's map cannot redirect checked output bindings; graph view identities are retained and
their buffer contents remain the per-execution inputs.</p>
<p><code>GPURasterRegistration</code> defaults to <code>mode: 'periodic'</code>, computing unmasked phase correlation between finite scalar images. Both dimensions are powers of two from 2 to 2048. Graph-native FFT2D produces the spectra; normalized cross-power rejects DC and products at or below <code>max(1e-20, 1e-6 * maximumProductMagnitude)</code> so numerically empty spectral bins do not become arbitrary unit phases. An inverse FFT locates the integer peak, with the peak, the secondary peak and the spectral scale found by parallel two-pass argmax reductions (a 256-wide workgroup tree per group, then one workgroup folding the group maxima); the lowest cell index wins ties, as a serial strict-greater scan would. Input screening counts nonfinite and non-varying values with exact integer counting nodes. A separable localized inverse DFT refines the shift with spacing <code>1 / upsampleFactor</code> (integer 1–32, default 20).</p>
<p><code>output.shift</code> is one <code>float32x2</code> <strong>(column, row)</strong> translation to apply to the moving image to align it with the reference. For example, an image shifted right by 1.25 pixels should return a column shift near -1.25. <code>output.peak</code> is the normalized refined correlation. Status is 0 for an accepted shift, 1 for flat/nonfinite input or an unusable common spectrum (including arithmetic overflow), or 2 for a nonadjacent competing peak within relative <code>ambiguityTolerance</code> (default <code>1e-4</code>); rejected shifts and peaks are NaN. Optional <code>output.secondPeakRatio</code> is one float32 scalar: the nonadjacent <strong>coarse second/first peak ratio</strong>, clamped to [0,1]. The second peak excludes the wrapped 3×3 neighborhood of the primary peak. A nonpositive second peak or no nonadjacent candidate gives zero; a tie gives one, including rejected ambiguous alignments. Invalid/flat input or no positive primary evidence gives NaN. It compares coarse peaks, not the refined <code>output.peak</code>. Neighbor comparisons use periodic distances. Wrap-equivalent shifts differ by the image dimensions.</p>
<p><code>mode: 'masked-linear'</code> accepts arbitrary dimensions 2–512 and optional <code>referenceMask</code> / <code>movingMask</code> views. Nonfinite observations are also treated as missing. It pads each dimension to the next power of two covering the full linear correlation. Six FFT correlations compute paired count, each side's sum and sum of squares, and cross-products. The score is centered normalized cross-correlation over paired-valid support. Full-image valid means are subtracted before transformation to reduce cancellation. Local variances must exceed both <code>1e-12</code> and <code>1e-6</code> times the corresponding squared-value sum.</p>
<p><code>maximumShift</code> bounds the integer column/row search, defaulting to the full linear range. <code>minimumOverlapCount</code> defaults to 3; <code>minimumOverlapFraction</code> defaults to 0.3 times the smaller whole-image valid count. Both support requirements must be met. <code>minimumCorrelation</code> defaults to zero. Nonadjacent score competition uses the same relative ambiguity tolerance. Optional <code>output.overlap</code> records the accepted refined pair count, or zero on failure. Masked status is 0 for accepted, 2 for ambiguity, and 3 for insufficient overlap, constant local support, or no score meeting the minimum. Nonfinite pixels are missing rather than invalidating an entire masked image. Masked mode also supports <code>output.secondPeakRatio</code>, using coarse NCC peaks outside the unwrapped 3×3 neighborhood. It returns NaN when no coarse score is accepted or the best score is nonpositive; otherwise the same clamped second/first convention applies, even for ambiguous alignment. The ratio describes coarse evidence even if subsequent bilinear refinement fails.</p>
<p>Masked refinement evaluates local shifts at spacing <code>1 / upsampleFactor</code> using <strong>bilinear interpolation of moving values and centered paired moments</strong>. Every interpolation corner with positive weight must be in the image and pass its mask; reference cells must pass theirs. There is no wrap, missing-weight renormalization or cross-gap interpolation. Subpixel support can therefore differ from integer support. <code>upsampleFactor: 1</code> returns the integer NCC maximum without refinement. Unlike the periodic mode's band-limited DFT refinement, masked refinement maximizes this explicit bilinear NCC objective; the two modes do not promise identical subpixel accuracy. Refined candidates remain inside <code>maximumShift</code>.</p>
<p>Window apodization and nonrigid alignment are not provided. The ambiguity diagnostic is an explicit peak rule, not a statistical confidence probability. Accuracy depends on image bandwidth, noise and repeated texture; refinement spacing alone is not a universal error guarantee.</p>
<p>Frequency-domain low/high/band-pass, Gaussian and paired-notch raster filtering is documented in <a href="/luma-contributors/docs/api/gpu-raster/spectral-filter">GPURasterSpectralFilter</a>.</p>
<h2 id="gpurasterdensedisplacement"><code>GPURasterDenseDisplacement</code></h2>
<p>Add <code>GPURasterDenseDisplacement</code> to a command graph with <code>graph.add(producer)</code>. Supply the common
<code>grid</code>, calibrated single-band buffer rasters <code>reference</code> and <code>moving</code>, and caller-owned <code>output</code>
views. The rasters must already share the input lattice. Each reference cell at <code>(row, column)</code>
maps to <code>(row + deltaRow, column + deltaColumn)</code> in the moving raster. Raster rows and the affine
follow the input grid. Use nonoverlapping output ranges in buffers separate from the inputs.
<code>output.confidence</code> and <code>output.validity</code> also need separate physical buffers. Band samples and
optional validity masks can change on replay.</p>
<p>Input bands accept packed <code>float32</code>, <code>uint32</code> or <code>sint32</code> values, optional validity masks and native
nodata. Calibration subtracts a shared intensity offset while preserving differences between band
offsets. Equal-scale integer pairs can subtract a shared raw origin before conversion to float32.</p>
<p>Each raster output has <code>grid.width * grid.height</code> row-major rows. Status views have one row each.</p>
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
<td><code>pixelDisplacement</code></td>
<td><code>float32x2</code></td>
<td><code>[deltaRow, deltaColumn]</code> in input-grid pixels.</td>
</tr>
<tr>
<td><code>worldDisplacement</code></td>
<td><code>float32x2</code></td>
<td><code>[a * deltaColumn + b * deltaRow, d * deltaColumn + e * deltaRow]</code> for affine <code>[a, b, c, d, e, f]</code>.</td>
</tr>
<tr>
<td><code>confidence</code></td>
<td><code>float32</code></td>
<td>Smaller eigenvalue of the normalized local gradient normal matrix at the published flow, in squared calibrated intensity per squared pixel. Values above the float32 maximum saturate there.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td><code>uint32</code></td>
<td>One when the frame is within range, the reference center and warped moving sample are valid, and affine displacement is finite.</td>
</tr>
<tr>
<td><code>status.iterationCount</code></td>
<td><code>uint32</code></td>
<td>Executed warps summed across levels, including rounds that detect convergence.</td>
</tr>
<tr>
<td><code>status.converged</code></td>
<td><code>uint32</code></td>
<td>One when the frame is within range and all processed levels met the update criterion.</td>
</tr>
<tr>
<td><code>status.iterationLimitReached</code></td>
<td><code>uint32</code></td>
<td>One when any processed level used its entire budget without meeting the update criterion.</td>
</tr>
</tbody>
</table>
<p>The grid affine must be invertible before and after packing its linear coefficients as float32.
The world output is a delta in the grid's coordinate units and includes negative row axes,
rotation and shear. Invalid cells publish NaN vectors and zero confidence. Finite textureless
cells have zero or near-zero confidence and their motion may be underconstrained. Confidence
measures local texture strength and its scale changes with band calibration.</p>
<ul>
<li><code>radius</code> defaults to 7 and accepts integers from 1 to 15. Uniform integration uses width
<code>2 * radius + 1</code>. Set <code>gaussian</code> to use sigma <code>(2 * radius + 1) / 4</code> and truncate at four
sigma. Integration mirrors the raster edge and normalizes by usable support.</li>
<li><code>prefilter</code> defaults to false. It applies a componentwise 3×3 median with clamped neighbors
before each warp.</li>
<li><code>maximumPyramidLevels</code> accepts integers from 1 to 10 and defaults to 10, including the
original grid. The pyramid stops halving when either side is at most 32. The published
<code>GPURasterGaussianBlur</code> smooths with sigma 2/3 and radius 3. Bilinear cell-center resizing
halves each axis and rounds its length up. Flow expands with endpoint-aligned nearest
sampling and scales each displacement component by its fine-to-coarse axis ratio.</li>
<li><code>maximumIterations</code> accepts integers from 0 to 64 and defaults to 10 per level. A zero budget
publishes zero motion with finest-level diagnostics and an exhaustion flag. Budget-limited
estimates remain available with their status.</li>
<li><code>parameters</code> is an optional packed five-word float32 <code>GPUParameterBuffer</code> view in the order
<code>[tolerance, a, b, d, e]</code>. Initialize and update it with
<code>getGPURasterDenseDisplacementParameterValues({tolerance, affine})</code>. Pass the active raster
affine on replay if the grid's affine changes, including a change to pixel size. The packer
defaults to the identity affine. Without a parameter view the contributor uses the
construction grid affine. Tolerance defaults to 0.01 level pixels and accepts values in
[0, 1]. A level stops when no cell changes either component by more than the tolerance.
Raw finite tolerance words are clamped to the range and nonfinite words select the default.</li>
</ul>
<p>The moving image is warped by bilinear interpolation with edge clamping. Missing corners
invalidate a sample when their interpolation weights are positive. Invalid gradients or
products are omitted from integration. The solver equilibrates the two axes and removes the
fitted dominant component for nearly parallel gradients before applying the absolute iLK
determinant cutoff. Local power-of-two scaling protects moment products. Confidence uses its own
gradient support, independent of the photometric right-hand side. Motion components are bounded
by the corresponding axis span at each level. Brightness changes, repeated patterns, occlusion
and large displacements can produce wrong estimates even when the update criterion is met.</p>
<h3 id="known-limits">Known limits</h3>
<p>The raster supports 2 to 16,384 cells per side and up to 4,194,304 cells total, subject to device
resource limits. Moment scratch uses 28 bytes per cell in each moment buffer. On a multilevel
pyramid a finite centered calibrated sample with magnitude above 2^127 in either input invalidates
the whole frame to guard the Gaussian tap sums. All validity and confidence words are zero,
both displacement vectors contain NaNs and convergence is zero. The iteration count and budget
flag describe the executed warps.</p>
<p>A common gradient exponent can erase the smaller eigenvalue when axis magnitudes differ greatly,
even when it is representable. For example, confidence can round to zero beside a 2^120 impulse
where the exact smaller eigenvalue is 1/36. Nonfinite affine arithmetic produces invalid output,
including cancellation cases where individual products overflow and the exact sum fits float32.</p>
<p>The headless tests compare GPU results with an independent float64 implementation on known
translations, spatially varying rotation and flat texture. The pinned scikit-image 0.24.0
float64 rotation fixture uses a 0.004-pixel tolerance. Whole-sample mirroring in the upstream
Gaussian blur gives a difference below 0.00157 pixels at the eight sampled cells.</p>
<p>{/* lens:GPURasterDenseDisplacement */}</p>
<p>{/* parameters: GPURasterDenseDisplacement generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterdensedisplacement-parameters"><code>GPURasterDenseDisplacement</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterDenseDisplacement</code>.</p>
<ul>
<li>Packer: <code>getGPURasterDenseDisplacementParameterValues({ tolerance = DENSE_DISPLACEMENT_DEFAULT_TOLERANCE, affine = [1, 0, 0, 0, 1, 0] }?)</code>, writes the <code>float32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterDenseDisplacementParameterValues({   tolerance = DENSE_DISPLACEMENT_DEFAULT_TOLERANCE,   affine = [1, 0, 0, 0, 1, 0] }?)</code>:</p>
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
<td><code>tolerance</code> (optional)</td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>affine</code> (optional)</td>
<td><code>readonly [number, number, number, number, number, number]</code></td>
<td>-</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpurastersimilarityregistration"><code>GPURasterSimilarityRegistration</code></h2>
<p>Construct <code>GPURasterSimilarityRegistration</code> with the common reference <code>grid</code>, calibrated
<code>reference</code> and <code>moving</code> float32 buffer bands, named <code>tiles</code>, and caller-owned <code>output</code> views.
Add it with <code>graph.add(producer)</code>. Supply exact-length, 32-bit-aligned packed views. The graph
borrows the views and allocates its own transient scratch. Reuse one graph import per physical
buffer with disjoint writable ranges. Tile rows follow the supplied ID order. Tile bounds can
overlap and are expressed in reference pixel indices.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Format and rows</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>transform</code></td>
<td><code>float32x4</code>, 1</td>
<td>Scale, clockwise rotation in row-down radians in [−π, π), and post-rotation column and row shifts in pixels.</td>
</tr>
<tr>
<td><code>affine</code></td>
<td><code>float32</code>, 6</td>
<td>Moving pixel-to-world coefficients in <code>GPURasterMetadata.affine</code> order, using the original moving pixel coordinates and area/point convention.</td>
</tr>
<tr>
<td><code>confidence</code></td>
<td><code>float32</code>, 1</td>
<td>Winning refined spatial phase peak in [0, 1].</td>
</tr>
<tr>
<td><code>validity</code></td>
<td><code>uint32</code>, 1</td>
<td>One for a usable global estimate.</td>
</tr>
<tr>
<td><code>tiles.displacement</code></td>
<td><code>float32x2</code>, one per tile</td>
<td>Additional column and row shift in reference pixels.</td>
</tr>
<tr>
<td><code>tiles.confidence</code></td>
<td><code>float32</code>, one per tile</td>
<td>Accepted tile phase peak in [0, 1].</td>
</tr>
<tr>
<td><code>tiles.overlap</code></td>
<td><code>uint32</code>, one per tile</td>
<td>Number of paired valid cells after the proposed local shift, or zero if no shift was proposed.</td>
</tr>
<tr>
<td><code>tiles.residualError</code></td>
<td><code>float32</code>, one per tile</td>
<td>Sum of absolute calibrated differences divided by total paired absolute calibrated intensity, in [0, 1].</td>
</tr>
<tr>
<td><code>tiles.validity</code></td>
<td><code>uint32</code>, one per tile</td>
<td>One when the tile has sufficient phase confidence and nonwrapped paired support.</td>
</tr>
<tr>
<td><code>status.approximation</code></td>
<td><code>uint32</code>, 1</td>
<td>One when a sampled global fit is published.</td>
</tr>
<tr>
<td><code>status.unresolvedCount</code></td>
<td><code>uint32</code>, 1</td>
<td>Number of tiles without an accepted displacement.</td>
</tr>
<tr>
<td><code>status.converged</code></td>
<td><code>uint32</code>, 1, required for the Gaussian route</td>
<td>One for a valid fit if the finest level met tolerance and no level exhausted its budget without meeting tolerance.</td>
</tr>
<tr>
<td><code>status.iterationLimitReached</code></td>
<td><code>uint32</code>, 1, required for the Gaussian route</td>
<td>One for a valid fit if any level used its full refinement budget without meeting tolerance. The fit remains available.</td>
</tr>
</tbody>
</table>
<p>An indexed moving pixel center <code>p</code> maps to <code>C + scale * R(rotation) * (p - C) + shift</code> in the
reference, where <code>C = ((width - 1) / 2, (height - 1) / 2)</code>. The output affine composes that map
with the reference affine and adjusts the origin for the half-pixel offset of area grids. The
input affine must remain finite and nonsingular after float32 packing. Publication also checks the
rounded output affine and clears global validity if it is singular or nonfinite. Retain the relative
<code>transform</code> for subpixel precision at large world origins.</p>
<p>With <code>maximumPyramidLevels</code> omitted or set to one, the pipeline applies a positive-floor raised
cosine in normalized
raster coordinates. Published <code>GPUFFT2D</code> supplies the spectra for a high-pass-weighted 128 × 256
log-polar annulus covering a half turn. Periodic <code>GPURasterRegistration</code> fits the polar shift
and then the translation after each candidate derotation. If the direct fit has insufficient
support or confidence, a half-resolution fit provides scale, rotation and a translation seed.
Full-resolution phase refinement on reconstructed low-pass bands supplies the final translation
and peak. Each half-resolution cell requires four valid input samples.</p>
<p>For each spatial phase result, four wrap-equivalent shifts compete on nonwrapped support from
the original moving footprint under the composed transform. The score uses matched horizontal and
vertical intensity differences, with a centered intensity correlation when differences have zero
energy. A candidate needs paired support, variation and distinguishable positive correlation.
The higher spatial phase peak selects the orientation. Peaks within 0.1% leave it unresolved.
Tile crops are normalized locally for the phase fit. Residual evaluation samples the calibrated
moving band after the composed global and local shift, using only paired support inside the tile.
The largest magnitude of those paired samples and their moving interpolation corners stabilizes
the ratio. Blank footprints are unresolved. A tile can align with a strong peak and retain a
large residual from illumination, interpolation, or scene differences.</p>
<p>The canonicalizer excludes pixels with zero validity, raw nodata, or nonfinite samples and fills
missing phase samples with the neutral centered value. Failed global or tile estimates write NaN
to their floating outputs. Each execution rewrites support, validity and status. Use
<code>getGPURasterSimilarityRegistrationParameterValues</code> to fill the optional three-word <code>parameters</code>
view on replay. The defaults are global peak ≥ 0.12, tile peak ≥ 0.2 and paired-valid fraction ≥ 0.5.
The confidence thresholds are in [0, 1] and the overlap fraction is in (0, 1].</p>
<p>Grid sides must be powers of two from 32 to 512. Tile sides must be powers of two from 16 to their
corresponding raster side, with 1–16 named tiles. Device buffer, FFT and graph limits also apply.
Supported moving-to-reference scales are 0.5–2. Estimates within half a radial refinement step
beyond those bounds are clamped to the endpoint. Repeated or rotationally symmetric texture,
limited shared texture, large gaps and severe cropping can make a fit unreliable or unresolved.
The phase peak reports normalized alignment evidence.</p>
<p>The independent NumPy oracle in <code>modules/analysis/test/gpu-raster/similarity-registration/</code>
fits fine shifts with a zero-padded inverse FFT and scores nonwrapped support. The GPU suite
covers known rotation and scale, pure translation, half-turn ambiguity, tile displacement and
radiometric change, masks and calibrated nodata, scale endpoints, coarse recovery, and
float32 affine validity. See <a href="https://pubmed.ncbi.nlm.nih.gov/18285214/">Reddy and Chatterji</a>
and <a href="https://scikit-image.org/docs/stable/auto_examples/registration/plot_register_rotation.html">scikit-image's log-polar registration example</a>.</p>
<h3 id="optional-gaussian-pyramid">Optional Gaussian pyramid</h3>
<p>Set the construction prop <code>maximumPyramidLevels</code> above one to enable coarse-to-fine fitting.
The integer range is 1 through <code>1 + log2(min(grid.width, grid.height) / 32)</code>, capped at
<code>MAXIMUM_SIMILARITY_REGISTRATION_PYRAMID_LEVELS</code> (5), including the input grid. Supply one packed
<code>uint32</code> row each for <code>output.status.converged</code> and <code>output.status.iterationLimitReached</code>.
Omitting the prop or setting it to one selects the full-resolution route with a half-resolution
box fallback.</p>
<p>The Gaussian route normalizes each calibrated float32 band by its finite contrast before the
first blur. Contrast lost during float32 calibration is unavailable to the solver. The pyramid
shares its blur, decimation and valid finite-difference stencil with dense Lucas–Kanade. Each
reduction uses a separable Gaussian with radius three, sigma two-thirds of a source pixel and
reflection excluding the edge pixel. The blur requires a valid center and renormalizes over
available taps. Center-aligned bilinear decimation requires every corner with positive weight
to be valid.</p>
<p>The coarsest level initializes from a Fourier–Mellin estimate. The graph also schedules seed
searches at finer levels so a finer estimate can initialize the fit when the previous fit is
unusable. Each level makes up to six damped Gauss–Newton corrections to translation, rotation
and log scale, fitting intensity gain and offset. The stopping check measures the bounded
update actually applied. An insufficient or ill-conditioned local system carries its current
fit to the next stage. Translation is carried in input-grid pixels.</p>
<p>The final full-resolution phase pass composes the residual shift with the seed before scoring
period-equivalent shifts whose projected footprints can overlap. Its phase inputs map each band's
lower contrast endpoint to zero so that padding extends that endpoint across the warp boundary.
The Gaussian route schedules
at most 72 candidate slots. A winner needs positive, distinguishable correlation and sufficient
nonwrapped support. Global confidence is the refined full-resolution phase peak. Repeated or
symmetric texture, missing overlap and a poor seed can leave the fit unresolved or inaccurate.</p>
<p>An unresolved result writes zero to both iteration words. A valid result with both words zero
means the finest level could not establish convergence, for example when a checkerboard mask
leaves too few valid gradients for the local system.</p>
<p>{/* lens:GPURasterSimilarityRegistration */}</p>
<p>{/* parameters: GPURasterSimilarityRegistration generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurastersimilarityregistration-parameters"><code>GPURasterSimilarityRegistration</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterSimilarityRegistration</code>.</p>
<ul>
<li>Packer: <code>getGPURasterSimilarityRegistrationParameterValues({ minimumGlobalConfidence = 0.12, minimumTileConfidence = 0.2, minimumOverlapFraction = 0.5 }?)</code>, writes the <code>float32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterSimilarityRegistrationParameterValues({   minimumGlobalConfidence = 0.12,   minimumTileConfidence = 0.2,   minimumOverlapFraction = 0.5 }?)</code>:</p>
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
<td><code>minimumGlobalConfidence</code> (optional)</td>
<td><code>number</code></td>
<td>Minimum winning spatial phase peak, in [0, 1]. Defaults to 0.12.</td>
</tr>
<tr>
<td><code>minimumTileConfidence</code> (optional)</td>
<td><code>number</code></td>
<td>Minimum tile phase peak, in [0, 1]. Defaults to 0.2.</td>
</tr>
<tr>
<td><code>minimumOverlapFraction</code> (optional)</td>
<td><code>number</code></td>
<td>Minimum paired-valid fraction of full raster or tile area, in (0, 1]. Defaults to 0.5.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpurasterinterferometriccoherence"><code>GPURasterInterferometricCoherence</code></h2>
<p>Call <code>graph.add(new GPURasterInterferometricCoherence(props))</code> with two already co-registered
images on the same <code>grid</code>. Each image has <code>real</code> and <code>imaginary</code> packed float32
<code>GPURasterBufferBand</code>s. The centered square window clips at raster edges and includes a pixel
when all four component observations are valid and finite after calibration. A zero mask word
marks a missing sample. <code>noDataValue</code> is compared in the stored sample domain before applying
scale and offset. A missing center can receive a result from its valid neighbors.</p>
<p>For the paired pixels in a window, let <code>S = sum(reference * conjugate(secondary))</code>,
<code>P_reference = sum(|reference|²)</code> and <code>P_secondary = sum(|secondary|²)</code>. All three sums use the
same pairs. Each caller-owned output view has one written row per source cell, in grid order.</p>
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
<td><code>magnitude</code></td>
<td><code>float32</code></td>
<td><code>abs(S) / sqrt(P_reference * P_secondary)</code>, clamped to [0, 1] when valid.</td>
</tr>
<tr>
<td><code>validCount</code></td>
<td><code>uint32</code></td>
<td>Number of paired-valid pixels, including finite zero and subnormal values.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td><code>uint32</code></td>
<td>1 when each image has at least one normal nonzero component among the paired pixels, 0 otherwise.</td>
</tr>
<tr>
<td><code>phase</code> (optional)</td>
<td><code>float32</code></td>
<td><code>arg(S)</code>, wrapped to [−π, π] radians. Positive secondary rotation gives negative phase.</td>
</tr>
</tbody>
</table>
<p>Empty windows and windows in which either image has only zero or subnormal components publish
NaN magnitude and phase. When the cross sum is zero and both images have usable power, magnitude
is 0, validity is 1 and phase is NaN. A single pair with usable power gives magnitude 1 within
float32 roundoff.</p>
<p>With fixed band <code>scale</code> or <code>offset</code>, the published raster conversion may fuse the multiply and
add. For raw value 4097, scale 4097 and offset −16785408, separate round-to-nearest operations
give zero while fusion gives 1. This difference can change validity, magnitude and phase.</p>
<p>For replayable calibration, omit <code>scale</code> and <code>offset</code> on all four bands and supply <code>parameters</code>.
Pack eight float32 words with <code>getGPURasterInterferometricCoherenceParameterValues</code>, using one
scale–offset pair each for <code>referenceReal</code>, <code>referenceImaginary</code>, <code>secondaryReal</code> and
<code>secondaryImaginary</code>, in that order. Scale defaults to 1 and offset to 0. A caller-owned
<code>GPUParameterBuffer</code> can hold these words and be updated between submissions. The scaling command
stores each rounded product before the focal command adds its offset, which prevents fusion
across commands. Rounding follows the device's float32 behavior. Nonfinite calibration words or
calibrated results exclude the affected pair.</p>
<p>The integer <code>radius</code> ranges from 0 to 8 pixels. Each of the two focal walks visits at most 289
candidate pairs per output cell. For tiled execution supply a halo of <code>radius</code> pixels and keep
the tile core. The grid, radius, buffer layouts, band metadata and optional port presence are
fixed at construction. Samples, masks and parameter contents may change between submissions.
All views must belong to the target graph. Outputs must cover the grid in disjoint writable
ranges and use buffers separate from the inputs. Output padding beyond the result prefix stays
untouched.</p>
<p>The first focal walk counts pairs and finds a separate power-of-two scale for each image. The
second accumulates normalized powers and recovers addition rounding errors in the real and
imaginary cross sums separately. Contributions close to float32 precision or subnormal limits
and phase near complex cancellation remain device-sensitive. The graph uses one focal command,
up to four published radius-zero <code>GPURasterNeighborhood</code> commands for metadata-bearing bands,
and one optional calibration scaling command. The coherence kernel uses at most eight storage
bindings. Grid indexing must fit uint32, as must the four-component calibration scratch indexing
when enabled, limiting that route to 1,073,741,823 cells before device limits. The bindings,
dispatch and two-dimensional canonicalization must also fit the device. The contributor performs
no readback. Goldstein wrapped-phase filtering and qualification on real co-registered pairs
remain research.</p>
<p>{/* lens:GPURasterInterferometricCoherence */}</p>
<p>{/* parameters: GPURasterInterferometricCoherence generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterinterferometriccoherence-parameters"><code>GPURasterInterferometricCoherence</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterInterferometricCoherence</code>.</p>
<ul>
<li>Packer: <code>getGPURasterInterferometricCoherenceParameterValues(calibration?)</code>, writes the <code>float32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterInterferometricCoherenceParameterValues</code>:</p>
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
<td><code>referenceReal</code> (optional)</td>
<td><code>ComponentCalibration</code></td>
<td>-</td>
</tr>
<tr>
<td><code>referenceImaginary</code> (optional)</td>
<td><code>ComponentCalibration</code></td>
<td>-</td>
</tr>
<tr>
<td><code>secondaryReal</code> (optional)</td>
<td><code>ComponentCalibration</code></td>
<td>-</td>
</tr>
<tr>
<td><code>secondaryImaginary</code> (optional)</td>
<td><code>ComponentCalibration</code></td>
<td>-</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="region-adjacency-and-merging-rs08">Region adjacency and merging (RS08)</h2>
<p><code>GPURasterRegionGraph</code> is a <strong>reference-tier</strong> contributor: the dense <code>regionCount²</code> matrices are always allocated, the GPU dense and adaptive routes are limited to <code>MAXIMUM_REGION_GRAPH_REGION_COUNT</code> (256 regions), the fixed-linkage Boruvka route accepts up to 65,535 regions (<code>MAXIMUM_BORUVKA_REGION_GRAPH_REGION_COUNT</code>, subject to device bindings for the <code>4 * regionCount²</code>-byte matrices), and GPU <code>maximumIterations</code> is at most <code>MAXIMUM_REGION_GRAPH_ITERATIONS</code> (256) on every route. Constructors reject larger values with a message that names the prop. It consumes complete-domain row-major labels and scalar observations, with region IDs <code>0..regionCount-1</code>; all other IDs are background. It counts shared four-neighbor boundaries into a symmetric dense <code>regionCount²</code> <code>adjacency</code> matrix, computes each original region's finite-value mean, and writes absolute mean differences into <code>weights</code>. Absent edges and edges touching regions without valid values receive NaN weights.</p>
<p><code>mergeMode: 'fixed'</code> (default) uses <code>mergeThreshold</code> to select static edges whose weights are no greater than the threshold. The meaning of one iteration depends on the selected GPU route:</p>
<ul>
<li>Dense fixed linkage performs one synchronous label-propagation round with one invocation per region. Each region reads the previous round's neighbor labels. Graph scratch is ping-ponged between dispatches; only the final diagnostic uses one invocation.</li>
<li>Fixed Borůvka performs one component-merging phase, selecting eligible component edges and joining their roots. A phase can collapse more than one hop, so its partial mapping differs from dense propagation.</li>
<li>Adaptive linkage performs one closest-pair merge, updating component means before the next iteration.</li>
</ul>
<p><code>mapping</code> preserves original-region indexing. On complete fixed linkage it contains the smallest source ID in each reachable component. Partial mappings are route-specific: for the chain with values <code>[0,0,10,10,20,20,30,30]</code>, threshold 10 and one Borůvka phase, the mapping is <code>[0,0,2,2,4,4,6,6]</code>; one dense round instead gives <code>[0,0,1,2,3,4,5,6]</code>. The single word <code>output.status.iterationLimitReached</code> is 1 when another eligible join remains, otherwise 0. <code>mergeMode: 'adaptive'</code> instead performs one global closest eligible pair merge per round. Component means are recomputed from original finite sample counts and means after each merge, and adjacency is the quotient of original boundaries under the current source mapping. Equal distances choose the lexicographically smallest pair of source roots; the smaller root survives. <code>maximumIterations</code> is therefore a merge budget in adaptive mode, with at most <code>regionCount - 1</code> meaningful merges. No eligible pair leaves the mapping unchanged. The final <code>output.status.iterationLimitReached</code> checks whether another eligible adaptive merge remains; final <code>weights</code> describe current component-mean differences at original source-edge positions and are NaN for edges whose endpoints have merged. <code>adjacency</code> retains original boundary counts and <code>mapping</code> retains stable original-region indexing.</p>
<p>Use <code>contributor.getExecutionPlan(device)</code> before declaring work to inspect the actual route,
resource byte bounds and command-node estimate. Record
<code>contributor.getExecutionPlan(device).selectedSearchStructure</code> for execution provenance.
Auto can fall back to dense for at most 256 regions
when Borůvka boundary scratch exceeds device limits; an explicit Borůvka request does not silently
fall back. Admission checks include mandatory input label/value planes, output matrices, scratch
byte bounds and the selected route's storage-binding count; instance plans also check aligned
caller binding ranges. Dense public matrices remain allocated on every route. Only the first
<code>grid.width * grid.height</code> values set the region fixed-point scale: value padding beyond the grid
does not change means, weights or threshold decisions. A plan does not certify labels.
When the source partition may be unfinished, pass its nonzero-complete word as <code>labelsComplete</code>
and request <code>output.status.complete</code>. The output complete word forwards that source evidence;
<code>iterationLimitReached</code> separately diagnoses the local merge budget. Incumbent matrices and mappings
remain available for inspection when source completeness is zero and must not be presented as a
complete partition. Without <code>labelsComplete</code>, the caller promises a complete source partition;
zero is a real region ID here, unlike dense patch labels' background zero.</p>
<p>Adaptive distances use observation-count-weighted scalar means, matching this declared graph objective. Custom merge callbacks, vector color metrics and arbitrary linkage definitions are outside the API. Cross-tile labels and seam adjacency must be reconciled before this complete-domain call.</p>
<p>The direct contributor and both operation wrappers capture the merge budget, route, threshold, grid metadata and output maps at construction. Later caller edits cannot add rounds or change output bindings. Bound graph views retain their identities and their per-frame contents remain caller-controlled. CRS metadata is captured through its declared fields, accepting transparent proxy descriptors and copying nested projection JSON.</p>
<p>The CPU helper selects its route before reading cells. Dense and adaptive routes retain no raster boundary list; Boruvka retains only the first raster occurrence of each distinct undirected region pair, bounded by <code>regionCount * (regionCount - 1) / 2</code>. Duplicate boundaries still contribute to <code>adjacency</code>. Adaptive execution does not allocate the fixed-route float64 weight matrix.</p>
<p><code>CPURasterRegionGraphOperation</code> honors the same explicit iteration budget: one dense propagation round, one Boruvka phase, or one adaptive merge per iteration. Its <code>searchStructure</code> accepts <code>auto</code>, <code>dense</code> and <code>boruvka</code>, with Boruvka restricted to fixed linkage. An unfinished mapping is accompanied by <code>iterationLimitReached: 1</code>. The CPU drops GPU region/round caps and uses float64 means; its auto route has no device-dependent sparse-scratch fallback. Select <code>dense</code> explicitly when matching a GPU that falls back because its sparse boundary storage does not fit.</p>
<p>The pure CPU helper <code>computeRasterRegionGraphOnCPU(labels, values, options)</code> accepts optional
<code>options.labelsComplete</code> as a <code>Uint32Array</code> holding exactly one element. Zero means incomplete;
any nonzero word means complete. Its returned one-element <code>complete</code> array forwards that
evidence independently of <code>iterationLimitReached</code>. Omitting the certificate promises complete
input and returns <code>complete = [1]</code>; a graph value name or another typed-array format is not CPU evidence.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {computeRasterRegionGraphOnCPU} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {CPURasterRegionGraphOptions} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> options</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> CPURasterRegionGraphOptions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  grid: {width: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, height: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, affine: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], pixelInterpretation: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'area'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  regionCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  searchStructure: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'dense'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  mergeThreshold: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  maximumIterations: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> labels</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> provisional</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> computeRasterRegionGraphOnCPU</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(labels, values, {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  ...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">options,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  labelsComplete: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">provisional.complete; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Uint32Array [0]: retain the incumbent as incomplete.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> omitted</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> computeRasterRegionGraphOnCPU</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(labels, values, options);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">omitted.complete; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Uint32Array [1]: omission promises complete input.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">omitted.iterationLimitReached; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Uint32Array [1]: the dense chain still needs another round.</span></span></code></pre>
<p><code>addRasterRegionGraphTiles(graph, props)</code> explicitly assembles a complete partition of disjoint tile cores on the GPU before applying the same region operation. Each tile provides <code>grid</code>, integer global <code>origin</code>, <code>labels</code>, <code>values</code>, and optional <code>sourceRegionIds</code> mapping local labels to stable global IDs. Core rectangles must cover the destination exactly without overlaps; halos must be excluded. Out-of-range local labels map to background. Supply equivalence IDs from cross-tile components or caller topology: this recipe does not infer them from radiometry. Repeated source IDs combine observations before mean calculation, and seam edges are counted once in the assembled domain. Tile <code>labelsComplete</code> words and the recipe-level <code>labelsComplete</code> word are combined by logical
AND into <code>output.status.complete</code>; supplying any certificate requires that output. Omitting a
certificate promises completeness for that source. Geometry coverage alone cannot certify a
finished label partition. <code>getRasterRegionGraphExecutionPlan(props, device)</code> checks the device
route and matrix/scratch byte bounds without declaring work; the returned recipe's
<code>estimatedRecipeCommandNodeCount</code> includes region reduction, tile assembly and certificate nodes.
Use that estimate for the whole recipe rather than the inner contributor's command-node estimate.
Before adding work, recipe admission checks mandatory input/output bindings, assembly bindings,
route-specific scratch and command-node bounds, and logical input/output overlap. Tile cores must
not overlap; writable outputs must remain separated under each dispatch's logical and physical
binding rules. A failed admission leaves the graph unchanged for a corrected retry.
Direct scikit-image hierarchical partitions and tiled/untiled edge counts are tested.</p>
<h2 id="addrasterobjectclassificationrecipe"><code>addRasterObjectClassificationRecipe</code></h2>
<p>Call <code>addRasterObjectClassificationRecipe(graph, props)</code> from
<code>@luma-contributors/analysis/raster-analysis</code> to classify watershed segments and trace
contiguous regions of each predicted class. A submission builds one ascending map of the
sparse uint32 segment IDs and reuses it for the feature columns and class raster.</p>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>grid</code>, <code>input</code>, <code>markers</code></td>
<td>The affine raster grid, elevation band and row-major uint32 marker raster. Each texture must match the grid dimensions. Values in a buffer and validity planes each have one row per cell. Marker IDs 1 through <code>0xfffffffd</code> are eligible.</td>
</tr>
<tr>
<td><code>watershed</code></td>
<td>Four-neighbor scikit-image priority ordering by default. Select <code>fifo</code> for FIFO priority flooding or <code>minimum-spanning-forest</code> for larger rasters with a different plateau order. Supply <code>maximumSteps</code> for a priority flood or <code>maximumIterations</code> for the spanning forest.</td>
</tr>
<tr>
<td><code>bands</code></td>
<td>One to 16 co-registered feature bands in model feature order. Each contributes its unweighted mean of finite, calibrated, valid samples per segment.</td>
</tr>
<tr>
<td><code>forest</code></td>
<td>Caller-owned packed classification forest shape, nodes, trees, leaf values and parameters. Its feature count is <code>bands.length + 2</code>.</td>
</tr>
<tr>
<td><code>polygonParameters</code>, <code>localOrigin</code></td>
<td>Either borrow a float32 placement view packed by <code>getGPURasterMaskPolygonsParameterValues</code> or use the grid affine with an optional fixed origin. The recipe preserves the affine placement words and sets the polygonizer's missing class to <code>0xffffffff</code>.</td>
</tr>
<tr>
<td><code>output</code></td>
<td>Caller-owned raster, feature, compact polygon and status views. <code>segmentIds.length</code> sets the segment capacity, from one to the cell count.</td>
</tr>
</tbody>
</table>
<p>The reference floods accept up to 16,384 cells. The minimum-spanning-forest route accepts
up to 262,144 cells, subject to device, aggregation and forest work limits. The feature-major
matrix has one plane of segment capacity per band, followed by cell count and exposed
four-neighbor face count in pixel units. Exposed faces include grid edges and boundaries with
holes or other segment IDs. The feature rows retain the lowest IDs if capacity is exhausted.
Padding contains <code>0xffffffff</code> IDs, NaN features and predictions, and zero validity.</p>
<p>A band with no valid support contributes NaN and uses the forest's declared missing route.
Supported values use float32 summation followed by division. Keep the sum of absolute calibrated
values per segment and band below the float32 limit with room for rounding. A nonfinite mean
with positive support suppresses that segment's prediction even if its tree traversal would
skip the feature. The <code>features</code> stage publishes the count of these means through
<code>output.status.features.invalidCount</code> when supplied or a graph-owned word otherwise.</p>
<p>The raw watershed raster is <code>segmentLabels</code>. Each retained segment has at most one prediction
in the original class order. The class index is gathered to all valid cells in the segment.
<code>classIds</code> uses <code>0xffffffff</code> for unclassified cells, with zero <code>validity</code>. Class zero is valid.
Polygonization joins four-connected cells of the same predicted class across segment boundaries.
<code>polygonClassValue</code> uses the same class index and <code>sourceFeatureRows</code> identifies the first
occupied raster cell of each polygon. Positions use the affine coordinate system with the
selected origin subtracted and areas use square CRS units. Read the live compact counts and
the terminal entries of both offset planes. Capacities retain whole polygons.</p>
<p>The result exposes <code>contributors</code>, <code>outputs</code>, <code>intermediates.segmentRows</code>,
<code>estimatedCommandNodeCount</code> and <code>status.stages</code>. The named stages report watershed convergence
and iteration exhaustion, segment counts and overflow, nonfinite supported means, invalid
forest traversals and polygon capacity. An unresolved watershed suppresses classification
and geometry. The recipe's <code>output.status.complete</code> requires converged watershed, all segment
rows, finite supported means, valid predictions for those rows and complete polygonization.
A converged empty mask is complete. Polygon status certifies the class mask supplied to
polygonization. Use distinct physical buffers for read-only and writable bindings in a dispatch,
and disjoint aligned ranges for simultaneous writes. Status words written by different passes
can share a buffer when they are only bound together as reads.</p>
<p>Replay may change elevation, markers, band values and validity, packed forest contents and
borrowed polygon placement. Keep the grid shape and pixel interpretation fixed for changed
placement. Reconstruct the graph for changes to shapes, watershed options, band metadata or
order, model shape, view layouts, fixed placement or capacities.</p>
<p>{/* lens:addRasterObjectClassificationRecipe */}</p>
<h2 id="spectral-unmixing-rs10">Spectral unmixing (RS10)</h2>
<p><code>GPURasterSpectralUnmixing</code> accepts pixel-major spectra and <strong>endmember-major</strong> supplied spectra, with at most 256 bands and 8 endmembers, and at least as many bands as endmembers. A band is omitted when the pixel observation, any corresponding endmember coefficient, or the optional pixel-band QA is invalid. No calibration or endmember discovery is inferred.</p>
<p>Band and endmember limits are joint: with <code>b</code> bands and <code>m</code> endmembers, unconstrained fits require <code>max(b*(m+1)+m+64, b*m+m*m+2*m+32) &#x3C;= 2048</code>; constrained fits require <code>b*(m+2)+4*m+64 &#x3C;= 2048</code>. These conservative limits keep explicit working arrays and scalar locals within an 8 KiB per-function budget, not a guarantee about total compiler-generated private memory. Thus 256-band inputs support six unconstrained or five constrained endmembers; eight endmembers support 219 unconstrained or 195 constrained bands. The complete OTB fixture (224 bands, five endmembers) fits within these limits.</p>
<p><code>constraint</code> selects:</p>
<ul>
<li><code>unconstrained</code> (default): reorthogonalized modified Gram–Schmidt QR and triangular solve.</li>
<li><code>nonnegative</code>: projected-gradient NNLS with a conservative Frobenius-norm step bound.</li>
<li><code>simplex</code>: projected-gradient least squares with exact Euclidean projection onto nonnegative abundances summing to one.</li>
</ul>
<p><code>maximumIterations</code> is 1–4096 (default 256), and positive <code>tolerance</code> defaults to <code>1e-5</code>. Constrained solves jointly normalize the pixel spectra and endmember spectra by the maximum
absolute endmember coefficient before forming products. Convergence compares the infinity norm
of the projected-gradient mapping with <code>tolerance</code> times the gradient infinity norm at the
actual starting coefficients: zero for nonnegative fitting, and uniform <code>1 / endmemberCount</code>
for simplex fitting. It does not use a floor of one or the gradient of a different initial fit. <code>abundances</code> is pixel-major; <code>residual</code> is the sum of squared errors over valid bands in the original input units squared; <code>iterationCounts</code> is zero for direct QR. Status is 0 for solved, 1 for insufficient bands, 2 for rank/nonfinite failure, or 4 for exhausted iteration budget. Exhausted constrained fits retain feasible abundances and residuals. There is no condition-number certificate or automatic regularization; nearly collinear endmembers may fail QR or exhaust constrained iterations.</p>
<h3 id="gpurasterendmemberdiscovery">GPURasterEndmemberDiscovery</h3>
<p>Pass 2–128 candidate cells with 1–32 bands and request 2–4 endmembers. The request must fit the cell count and can exceed the band count by at most one. Supply pixel-major <code>float32</code> spectra. A zero in the optional pixel-band <code>uint32</code> mask or a nonfinite band excludes the whole cell. Signed finite observations are allowed.</p>
<p>The full-band N-FINDR variant selects a Philox-seeded anchor and greedily adds vertices. Each round tests every vertex substitution and applies the one with the greatest squared-volume improvement. It compares log Gram determinants and screens a relative Cholesky pivot ratio of <code>1e-6</code>. If the first vertex gives a poorly conditioned score, the search tries the other vertices of the same simplex. Convergence means no substitution improves the squared volume by more than <code>tolerance</code>. The iteration budget is 0–32, with 16 by default. Zero rounds publish the initial simplex and report budget exhaustion. The search is local, so any usable result sets <code>status.approximation</code> to one.</p>
<p>The largest absolute usable spectral value scales all edges, including when it comes from a constant band. A nonzero relative edge component below <code>2^-63</code> can lose its square in float32. Large common offsets can therefore cause zero validity even when a nondegenerate simplex exists.</p>
<p><code>output.endmembers</code> holds <code>endmemberCount * bandCount</code> values in endmember-major order. <code>output.sourceCellRows</code> gives one original pixel row per signature. <code>output.validity</code> is a <code>uint32</code> scalar. An invalid result writes NaNs and <code>0xffffffff</code> row IDs. <code>output.status</code> contains five one-row <code>uint32</code> views: <code>iterationCount</code>, <code>converged</code>, <code>iterationLimitReached</code>, <code>invalidCount</code>, and <code>approximation</code>. A completed round counts even if it only checks convergence. <code>invalidCount</code> counts excluded input cells. A valid result can feed a supplied-endmember solver subject to that solver's spectral requirements.</p>
<p>{/* parameters: GPURasterEndmemberDiscovery generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpurasterendmemberdiscovery-parameters"><code>GPURasterEndmemberDiscovery</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterEndmemberDiscovery</code>.</p>
<ul>
<li>Packer: <code>getGPUSpectralUnmixingParameterValues(settings?)</code>, writes <code>GPU_SPECTRAL_UNMIXING_PARAMETER_LENGTH</code> (2) <code>uint32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSpectralUnmixingParameterValues</code>:</p>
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
<td><code>seed</code> (optional)</td>
<td><code>number</code></td>
<td>Unsigned 32-bit seed, default 0. ISRA has a deterministic nonrandom start.</td>
</tr>
<tr>
<td><code>tolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Relative stopping threshold, default 1e-5. The comparison is solver-specific.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpurasterspectralisra">GPURasterSpectralISRA</h3>
<p>Supply pixel-major spectra and endmember-major reference signatures with 1–256 bands and 1–8 endmembers. The number of bands must be at least the number of endmembers. Binding and uint32 index limits bound the number of cells. The optional pixel-band mask and nonfinite observations or signature coefficients omit that band from the pixel's fit. A negative value in a remaining observation or signature invalidates the cell. Each pixel requires at least <code>endmemberCount</code> usable bands and a nonzero design. Rank deficiency can make a fit nonunique.</p>
<p>ISRA applies simultaneous multiplicative updates <code>a ← a ⊙ (Eᵀx) / (EᵀEa)</code> to fit nonnegative coefficients. The normalized start is one for each supported coefficient, with a zero start for dark pixels. The stop test compares the projected-gradient mapping with <code>tolerance</code> times the largest normalized <code>Eᵀx</code> entry. The budget is 0–512, with 128 by default. A zero budget publishes the initial fit. The seed word is ignored.</p>
<p><code>output.abundances</code> is pixel-major. <code>output.residual</code> contains the sum of squared reconstruction errors over active bands, in the original spectral units squared. A nonzero normalized residual component below <code>2^-63</code> invalidates the fit because the square can flush to zero. Outputs also include <code>validity</code>, <code>iterationCount</code>, <code>converged</code>, and <code>iterationLimitReached</code>, each with one <code>uint32</code> entry per cell. Invalid cells publish NaN abundances and residual and zero validity.</p>
<p>{/* parameters: GPURasterSpectralISRA generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpurasterspectralisra-parameters"><code>GPURasterSpectralISRA</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterSpectralISRA</code>.</p>
<ul>
<li>Packer: <code>getGPUSpectralUnmixingParameterValues(settings?)</code>, writes <code>GPU_SPECTRAL_UNMIXING_PARAMETER_LENGTH</code> (2) <code>uint32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li>This consumer reads only <code>tolerance</code>; other settings in the shared layout are ignored.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSpectralUnmixingParameterValues</code>:</p>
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
<td><code>tolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Relative stopping threshold, default 1e-5. The comparison is solver-specific.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpurasterspectralnmf">GPURasterSpectralNMF</h3>
<p>Fit a rank of 1–8 with up to 128 cells and 32 bands. Rank must fit both the cell and band counts. A zero in the pixel-band mask, a negative observation or a nonfinite value excludes the entire cell. At least <code>endmemberCount</code> usable cells are required.</p>
<p>The Euclidean Lee–Seung update alternates between abundances from the old basis and basis from the new abundances. Philox initializes both factors. The stop test compares absolute objective change with <code>tolerance</code> times the input energy. A zero-energy tile has zero factors. The sweep budget is 0–128, with 64 by default. Zero sweeps publish the seeded initialization. Factor order and scale depend on the seed, and coefficients need not sum to one.</p>
<p><code>output.endmembers</code> uses endmember-major order and original spectral units. <code>output.abundances</code> is pixel-major. <code>output.residual</code> is one float32 squared Frobenius error over usable cells in the original spectral units squared. Factors and residual must be finite in original float32 units at initialization and after each sweep. An overflowing seed residual stops the fit even when a later result could be representable. <code>output.validity</code> is one <code>uint32</code> per cell. Excluded rows get NaN abundances and zero validity. A failed whole-tile fit also writes NaN endmembers and residual. The scalar <code>output.status</code> views are <code>iterationCount</code>, <code>converged</code>, <code>iterationLimitReached</code>, and <code>invalidCount</code>.</p>
<p>{/* parameters: GPURasterSpectralNMF generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpurasterspectralnmf-parameters"><code>GPURasterSpectralNMF</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterSpectralNMF</code>.</p>
<ul>
<li>Packer: <code>getGPUSpectralUnmixingParameterValues(settings?)</code>, writes <code>GPU_SPECTRAL_UNMIXING_PARAMETER_LENGTH</code> (2) <code>uint32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSpectralUnmixingParameterValues</code>:</p>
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
<td><code>seed</code> (optional)</td>
<td><code>number</code></td>
<td>Unsigned 32-bit seed, default 0. ISRA has a deterministic nonrandom start.</td>
</tr>
<tr>
<td><code>tolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Relative stopping threshold, default 1e-5. The comparison is solver-specific.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="spectral-fit-execution">Spectral fit execution</h3>
<p>For all three methods, use a caller-owned <code>GPUParameterBuffer</code> with format <code>uint32</code> and length <code>GPU_SPECTRAL_UNMIXING_PARAMETER_LENGTH</code>. <code>getGPUSpectralUnmixingParameterValues</code> packs a uint32 <code>seed</code> (default 0) and a relative <code>tolerance</code> in <code>[1e-7, 1]</code> (default <code>1e-5</code>). Counts, the budget, view shapes and optional mask presence are fixed at construction. Buffer contents can change on replay. Supply packed caller-owned outputs and add the contributor with <code>graph.add(contributor)</code>. Simultaneously bound views must satisfy the raster binding rules. Usable budget exits retain the latest result and set <code>iterationLimitReached</code>. The operation rewrites live output prefixes and status words on each submission. No spatial coordinate conversion is required.</p>
<h2 id="gpurasterspectralclassification"><code>GPURasterSpectralClassification</code></h2>
<p>Fit a mean spectrum per labelled zone and classify every complete spectrum in the same scene,
including training cells. Use one aligned resident raster grid in row-major order. Each band
can come from a packed scalar buffer or a sampled scalar texture channel. The contributor
checks NoData in the stored format and accepts nonzero validity flags. It applies
<code>raw * scale + offset</code> and accepts finite calibrated samples. One missing band excludes the
whole spectrum from fitting and classification.</p>
<p>Minimum distance is the Euclidean norm of the residual in calibrated band units. Spectral
angle compares directions in radians from 0 to π. Positive rescaling of the query preserves
its angle within float32 precision. For example, with class means <code>(1, 0)</code> and <code>(8, 2)</code>,
changing a query from <code>(3, 0)</code> to <code>(8, 0)</code> switches the nearest Euclidean class from 0 to 1.
Both queries have angle zero to class 0. Equal computed scores select the smallest class ID.</p>
<p>Class means sum calibrated float32 components exactly using signed integer digits before
division by the training count and rounding to float32. An absent class has a zero count
and NaN mean components and is skipped. Zero means and zero query spectra participate in
minimum distance. Spectral angle skips zero means and leaves zero query spectra unresolved.
Calibration or scoring can flush subnormal components on the device. Euclidean ranking
precedes conversion to float32. A distance beyond the finite float32 range publishes positive
infinity with the winning label and validity intact. Published infinite distances cannot
distinguish the underlying scores.</p>
<h3 id="gpurasterspectralclassification-parameters"><code>GPURasterSpectralClassification</code> parameters</h3>
<p>Import <code>GPURasterSpectralClassification</code> from <code>@luma-contributors/analysis/raster-analysis</code>
and add it with <code>graph.add(new GPURasterSpectralClassification(props))</code>.</p>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>id</code></td>
<td>Optional contributor ID.</td>
</tr>
<tr>
<td><code>grid</code></td>
<td>One raster grid with up to 1,048,576 cells. Bands and zones must already be aligned.</td>
</tr>
<tr>
<td><code>bands</code></td>
<td>Ordered stack of 1–16 scalar bands with optional validity, NoData, scale and offset.</td>
</tr>
<tr>
<td><code>zones</code></td>
<td>One packed uint32 per cell. IDs below <code>classCount</code> supply training labels. Higher IDs, including <code>0xffffffff</code>, mark unlabelled cells.</td>
</tr>
<tr>
<td><code>classCount</code></td>
<td>Number of dense class rows, from 1 to 32.</td>
</tr>
<tr>
<td><code>method</code></td>
<td><code>minimum-distance</code> or <code>spectral-angle</code>.</td>
</tr>
<tr>
<td><code>output</code></td>
<td>Separate caller-owned storage views, disjoint from the inputs and each other.</td>
</tr>
</tbody>
</table>
<p>The grid, band descriptors, class count, method and view layouts are fixed at graph
construction. Update band values, band validity and zone IDs in place on replay. Each supplied
output is overwritten on replay. All graph buffer ports require <code>Buffer.STORAGE</code>, and texture
bands require <code>Texture.SAMPLE</code>. The packed float32 spectral planes must fit one storage binding
(up to 64 MiB at the three documented maxima). Routed band calibration uses an 8 × 8 workgroup
and a dispatch that must fit on both axes. Grouped training counts need 256 lanes.
Classification binds seven storage buffers, or eight when <code>status.unresolvedCount</code> is supplied.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Layout</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>labels</code></td>
<td>Packed uint32 class ID per cell.</td>
</tr>
<tr>
<td><code>distance</code></td>
<td>Packed float32 distance or angle per cell.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td>Packed uint32 per cell, set to one for a classified cell.</td>
</tr>
<tr>
<td><code>mean</code></td>
<td>Packed float32, indexed by <code>classIndex * bands.length + bandIndex</code>.</td>
</tr>
<tr>
<td><code>classCounts</code></td>
<td>Packed uint32 complete training count per class.</td>
</tr>
<tr>
<td><code>status.invalidCount</code></td>
<td>Optional one-row uint32 count of incomplete spectra.</td>
</tr>
<tr>
<td><code>status.unresolvedCount</code></td>
<td>Optional one-row uint32 count of complete spectra with no eligible assignment.</td>
</tr>
</tbody>
</table>
<p>Invalid and unresolved cells receive label <code>0xffffffff</code>, NaN distance and zero validity.
Pass <code>labels</code> and <code>validity</code> as the prediction views for classification agreement. Use separate
evaluation labels and an evaluation mask for out-of-sample accuracy.</p>
<p>For quantized scene-to-scene histogram matching, add
<a href="/luma-contributors/docs/api/gpu-raster/contrast-equalization"><code>GPURasterContrastEqualization</code></a> with <code>mode: 'match-histograms'</code>
once per band that needs matching. Set matching domains in calibrated units. Feed each matched
<code>output.values</code> and <code>output.validity</code> into the classifier as a float32 buffer band with identity
calibration. Matching publishes in the reference domain. Both stages can share a command graph.
Retain the histogram approximation status in the pipeline.</p>
<p>The binary64 reference fixtures cover differently scaled spectra, missing and zero-length
spectra, and absent classes. The headless spec also exercises same-graph histogram matching.
<a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/spectral-classification/spectral-classification-oracle.ts">Binary64 oracle</a> · <a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/spectral-classification/gpu-raster-spectral-classification.spec.ts">Headless spec</a> · <a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/spectral-classification/gpu-raster-spectral-classification.node.spec.ts">Node spec</a></p>
<h2 id="seasonal-decomposition-breaks-and-monitoring-rs11">Seasonal decomposition, breaks and monitoring (RS11)</h2>
<p>For multiple retrospective breaks on irregular dates, use
<a href="/luma-contributors/docs/api/gpu-raster/raster-change-monitoring#gpurasterbfastbreakpoints"><code>GPURasterBFASTBreakpoints</code></a>.
For fixed-history MOSUM monitoring with optional intercept-only p-values, use
<a href="/luma-contributors/docs/api/gpu-raster/raster-change-monitoring#gpurasterbfastmonitor"><code>GPURasterBFASTMonitor</code></a>.</p>
<p><code>GPURasterSeasonalBreak</code> preserves the harmonic default: intercept, normalized linear time, one cosine and sine with <code>period > 2</code> slices, comparing no break against one level jump at each eligible acquisition boundary. <code>seasonality: 'dummy'</code> instead fits phase indicators 1 through <code>period-1</code>, with phase zero as reference and integer periods 3–12. Every acquisition keeps its original regular-time slot. Each break side requires <code>minimumSegmentLength >= 3</code> elapsed slots <strong>and</strong> supported training observations.</p>
<p>The BIC score is <code>n * log(max(SSE, max(1e-20, observationEnergy * 1e-12)) / n) + k * log(n)</code>. With <code>p</code> baseline coefficients, <code>k=p</code> for no break and <code>k=p+2</code> for a jump plus its selected date. The best strict improvement above <code>minimumBICGain</code> wins; exact ties retain the earliest boundary. This float32 stabilization floor is part of the model.</p>
<p><code>fitMethod: 'joint'</code> uses reorthogonalized QR. <code>fitMethod: 'iterative'</code> performs cyclic least-squares updates of trend, seasonal terms and jump, starting from zero and recomputing residuals after every sweep. A separate QR rank check rejects unidentifiable models. <code>maximumIterations</code> is 1–256 (default 128), and <code>tolerance</code> defaults to <code>1e-5</code>. Convergence requires the largest coefficient update to be at most <code>tolerance * (1 + largest absolute coefficient)</code>. Every eligible candidate is fitted; any valid but exhausted candidate makes the overall result incomplete, even when the selected incumbent converged. The iteration count reports the largest sweep count across candidates.</p>
<p><code>missingPolicy</code> is <code>omit</code> by default, <code>reject</code> for any missing training observation, or <code>interpolate</code> for linear interpolation of interior training gaps. Interpolation never extrapolates leading/trailing gaps or uses observations beyond the training window. Filled observations participate in regression support and BIC; their reported residuals remain NaN to preserve acquisition QA. Interpolation across seasonal transitions changes the fitted model and is explicitly selected by the caller. Irregular acquisition dates are declared through <code>dateAxis</code> (see <a href="/luma-contributors/docs/api/gpu-raster/raster-time-series">Raster time series</a>), in which case <code>period</code> is in fractional years and the trend is in years; without it, slices are regular slots and timestamps are never compressed.</p>
<p>Optional <code>monitoring: {historyLength, threshold, minimumConsecutive}</code> fits only the initial history, then scores subsequent observations against that fixed historical model. The scale is the selected historical residual standard deviation, using the BIC residual floor and at least one residual degree of freedom. The first run of <code>minimumConsecutive</code> same-sign standardized residuals at or beyond <code>threshold</code> produces an alarm at the run's <strong>first original acquisition index</strong>. Missing observations reset persistence; later observations never update or interpolate historical data. Re-encode an extended supplied stack to update monitoring explicitly. This is a deterministic residual monitor, not a calibrated BFAST significance boundary or a hidden stateful stream.</p>
<p><code>coefficients</code> has five floats per harmonic cell (intercept, slope per <code>sliceCount</code> slots, cosine, sine, jump), or <code>period+2</code> for dummy seasons (intercept, slope, phase 1 through phase <code>period-1</code>, jump). <code>components</code> retains interleaved trend including jump, seasonality and observed residual. <code>breakIndex</code> and <code>improvement</code> describe the <strong>historical/offline</strong> BIC break, not the monitoring alarm. The optional <code>diagnostics</code> output is required for iterative or monitoring modes and has six floats per cell: maximum iterations, convergence flag, supported training count, historical residual scale, monitoring alarm index (<code>-1</code> absent), maximum absolute monitoring score. Exhausted fits retain finite incumbent coefficients/components but cannot certify complete breakpoint selection.</p>
<p>Status is 0 for fit, 1 for insufficient support, 2 for rank/nonfinite failure, 4 for a rejected training gap, or 8 for exhausted iterations. The stack limit is 256 slots. With <code>h</code> training slots and <code>c</code> coefficients including jump, <code>h*c + c*c + 2*c + 8 &#x3C;= 2048</code> bounds private QR storage, and <code>h*c + h + ceil(h/32) + c + 64 &#x3C;= 2048</code> bounds the main fit workspace, each within an 8 KiB explicit working-array budget per kernel function (for example 128 training slots and 12 dummy phases). Iterative work additionally requires <code>h*c*(h-2*minimumSegmentLength+2)*maximumIterations &#x3C;= 16,777,216</code>. Compiler temporaries, helper arguments and total driver private memory are hardware dependent. The equivalent pinned NumPy references verify these selected models; multiple trend/seasonal break counts, automatic period estimation, calibrated inferential p-values and full BFAST equivalence are not claimed.</p>
<p>The largest accepted period-12 dummy-season history remains 129 training slots (14 coefficients).
Its QR helper uses exactly 8,192 bytes of declared function-local storage, including the mutable
design copy, arrays, result and scalar locals. A single accumulator is reused for the original
column norm, each orthogonal projection and the final norm; their lifetimes do not overlap, and
the two orthogonalization passes and arithmetic order are unchanged.</p>
<h2 id="evidence-and-scaling-limits">Evidence and scaling limits</h2>
<h3 id="named-limits-and-remaining-serial-steps">Named limits and remaining serial steps</h3>
<p>Construction rejects out-of-range props with a message that starts with the contributor ID and names the prop and the accepted range. The limits are exported constants: <code>MAXIMUM_PERIODIC_REGISTRATION_DIMENSION</code> (2048), <code>MAXIMUM_MASKED_REGISTRATION_DIMENSION</code> (512), <code>MAXIMUM_REGISTRATION_UPSAMPLE_FACTOR</code> (32), <code>MAXIMUM_TEMPORAL_SLICE_COUNT</code> (256), <code>MAXIMUM_SEASONAL_BREAK_SLICE_COUNT</code> (256), <code>MAXIMUM_UNMIXING_BAND_COUNT</code> (256), <code>MAXIMUM_UNMIXING_ENDMEMBER_COUNT</code> (8), <code>UNMIXING_WORKING_MEMORY_FLOAT_COUNT</code> (2048 floats, 8 KiB), <code>MAXIMUM_UNMIXING_ITERATIONS</code> (4096), <code>MAXIMUM_TEXTURE_LEVELS</code> (32), <code>MAXIMUM_TEXTURE_RADIUS</code> (8), <code>MAXIMUM_CONSERVATIVE_CANDIDATE_CELLS</code> (256), <code>MAXIMUM_REGION_GRAPH_REGION_COUNT</code> and <code>MAXIMUM_REGION_GRAPH_ITERATIONS</code> (256 each; the fixed-linkage Boruvka route allows 65,535 regions, <code>MAXIMUM_BORUVKA_REGION_GRAPH_REGION_COUNT</code>).</p>
<p>Masked registration computes its image means and the refinement moments with 256-lane workgroup reductions (per-group partials folded by one workgroup), and the peak search over the search window runs as parallel argmax reductions. Two bounded single-invocation steps remain: reading the coarse peak and the final choice among at most 33 x 33 refinement candidates (the tie rule prefers the candidate nearest the coarse peak); neither loops over raster cells.</p>
<p>The focused remote-sensing specs check independent analytic conservation, exact GLCM counts, polynomial reproduction through QA gaps, original-date provenance, known fractional periodic translations, independent masked linear interpolation/NCC fixtures, ambiguous/flat images, incomplete merge propagation, adaptive mean-updating merges, constrained/unconstrained abundances and known seasonal jumps. Pinned NumPy 2.2.6 / SciPy 1.15.3 fixtures independently verify Savitzky–Golay interpolation, least squares, NNLS and simplex-constrained optimization; regenerate with <code>modules/analysis/test/oracles/raster-remote-sensing.py</code>. Independent SciPy 1.15.3 <code>map_coordinates</code> plus direct centered correlation and NetworkX 3.5 quotient-graph fixtures cover masked registration and adaptive region updates; regenerate with <code>modules/analysis/test/oracles/raster-registration-regions.py</code>. Static graph tests parse all shader variants and audit WGSL identifiers/bindings.</p>
<p><code>raster-round-two.py</code> directly executes scikit-image 0.25.2 <code>graycomatrix</code> / <code>graycoprops</code>, <code>phase_cross_correlation</code> and <code>rag_mean_color</code> / <code>merge_hierarchical</code>; SciPy entropy supplies the seventh texture measure. Its independent NumPy least-squares model selects seasonal breaks using the exact documented BIC floor and penalty, including noisy no-break series and QA gaps. <code>raster-terra.R</code> directly executes terra 1.9.50 focalPairs/focalReg and temporal mean/min/max/median, pinned with R 4.4.3. <code>raster-esmf.py</code> directly executes ESMPy/ESMF 8.9.1 Cartesian <code>CONSERVE</code> with <code>DSTAREA</code> and <code>FRACAREA</code>: nine coarsened/masked/partial/disjoint cases each reuse the reference route for a second date. Extensive totals use explicit source-density and destination-area conversion. The GPU comparison checks both prepared and reused weights, values, covered areas and absent-overlap status. <code>raster-seasonal-extended.py</code> pins NumPy 2.2.6 and independently solves dummy/harmonic regressions, BIC candidates and historical residual monitors; GPU cases additionally verify cyclic convergence against the joint solution, exhausted incumbents, rank-deficient phases, QA gaps and future-data isolation. These fixtures are consumed by GPU tests, not only generated.</p>
<table>
<thead>
<tr>
<th>Executed acceptance workload</th>
<th>Verified invariant</th>
</tr>
</thead>
<tbody>
<tr>
<td>16,384 exact zonal observations</td>
<td>Weighted mean, support and inverse-CDF endpoints/median; 256 partials and a fixed reduction tree limit float32 accumulation drift.</td>
</tr>
<tr>
<td>32,768 categorical IDs</td>
<td>Every class area/proportion, majority/minority ties and conservation. The allocation limit is 65,534 classes subject to the 65,535 total-group budget.</td>
</tr>
<tr>
<td>128², 256² and 512² remapping sources</td>
<td>Persistent weights imported into a second graph, three changing dates/QA masks, mass conservation, identical retained weights, one apply kernel per reuse.</td>
</tr>
<tr>
<td>128² texture, 32 levels, radius 8</td>
<td>Exact checkerboard properties and paired counts at maximum documented histogram/window settings.</td>
</tr>
<tr>
<td>Three masked texture directions, including diagonal symmetry</td>
<td>Whole-image versus halo-expanded tile cores and direct scikit-image properties.</td>
</tr>
<tr>
<td>Four region tiles with local label maps</td>
<td>Whole-domain/scikit-image hierarchical partition and seam edges; repeated source-region identities across horizontal seams.</td>
</tr>
<tr>
<td>128² raster with 64 regions</td>
<td>Every adjacency entry, stable source mapping and bounded convergence.</td>
</tr>
</tbody>
</table>
<p>These are tested workload sizes, not hardware-independent throughput promises. Region means scan the raster per region; seasonal fitting scans eligible dates per pixel; local GLCM uses private levels-squared storage. Automatic equivalence discovery uses the separate cross-tile component API. Curvilinear remapping here uses planar straight-sided cells. Spherical conservative overlap and nonrigid registration remain separate models. The time-series contributors include bounded retrospective break search and fixed-history monitoring. Direct ESMF 8.9.1 Cartesian parity is verified for the documented bounded normalization modes. Direct OTB execution is unavailable on this native Apple Silicon host. The supplied-endmember UCLS route compares every abundance against the published OTB 9.1.1 golden image. Supplied-index formulas and constrained least-squares checks use pinned Spyndex and SciPy. Separate simplex and factor-update fixtures cover <code>GPURasterEndmemberDiscovery</code>, <code>GPURasterSpectralISRA</code>, and <code>GPURasterSpectralNMF</code>.</p>
<h3 id="published-otb-unmixing-reference">Published OTB unmixing reference</h3>
<p><code>raster-otb-unmixing.py</code> downloads and SHA256-verifies the three original OTB 9.1.1 Git LFS objects at commit <code>154726b379fdb39b481ee8fd793fbd3d584884e6</code>: the synthetic <code>hsi_cube.tif</code>, <code>endmembers.tif</code>, and published <code>apTvHyHyperspectralUnmixing_UCLS.tif</code> baseline. The <a href="https://github.com/orfeotoolbox/OTB/blob/154726b379fdb39b481ee8fd793fbd3d584884e6/Modules/Hyperspectral/Applications/test/CMakeLists.txt">pinned upstream test</a> runs <code>HyperspectralUnmixing -ua ucls</code> and writes double abundances. The checked-in fixture retains all 256 pixels, all 224 bands and all five endmembers. Inputs are converted to float32 for normal GPU upload; expected coefficients retain upstream float64 precision. The GPU test compares all 1,280 abundances with absolute tolerance <code>2e-5</code>, including negative coefficients and noisy residuals. It does not regenerate expected abundances with the implementation under test.</p>
<p>This is parity with <strong>published OTB output</strong>, not a claim that OTB was executed locally. The generator records source hashes and encoding, and preserves upstream Apache-2.0 license and notice files. NNLS and simplex constraints continue to use the independent SciPy references; they are not claimed equivalent to OTB's finite-iteration ISRA or MDMD-NMF algorithms. Separate GPU tests exercise both ends of the joint workspace bounds for unconstrained, nonnegative and simplex solves, including 256-band inputs, eight-endmember inputs and changed signed coefficients. Static audits cover the boundary and rejection immediately beyond it for five through eight endmembers. Each pixel uses private QR or projected-gradient working arrays; work grows with band count and endmember count, and the limit does not promise constant throughput.</p>
<h2 id="executable-gpu-examples">Executable GPU examples</h2>
<p>Each lens executes its public contributor on explicit synthetic inputs and exposes real graph and output captures. The seasonal lens fits six historical dummy-season cycles and exposes the first persistent monitoring alarm, with historical fit and monitoring diagnostics separate.</p>
<h3 id="gpurasterconservativeremapping">GPURasterConservativeRemapping</h3>
<p>Construct <code>GPURasterConservativeRemapping</code> using the <a href="#conservative-remapping-rs03">Inputs, outputs and limits</a>.</p>
<p>{/* lens:GPURasterConservativeRemapping */}</p>
<p><a href="/luma-contributors/fn/conservative-remapping">View Conservative remapping (graph)</a></p>
<h3 id="gpurastertexture">GPURasterTexture</h3>
<p>Construct <code>GPURasterTexture</code> using the <a href="#glcm-texture-rs04">Quantization, masks and features</a>.</p>
<p>{/* lens:GPURasterTexture */}</p>
<p><a href="/luma-contributors/fn/glcm-texture">View GLCM texture (graph)</a></p>
<h3 id="gpurastertemporal">GPURasterTemporal</h3>
<p>Construct <code>GPURasterTemporal</code> using the <a href="#temporal-stacks-rs06">Stack layout, outputs and limits</a>.</p>
<p>{/* lens:GPURasterTemporal */}</p>
<p><a href="/luma-contributors/fn/temporal-composite">View Temporal composite (graph)</a></p>
<h3 id="gpurasterregistration">GPURasterRegistration</h3>
<p>Construct <code>GPURasterRegistration</code> using the <a href="#translation-registration-rs07">Translation modes and diagnostics</a>.</p>
<p>{/* lens:GPURasterRegistration */}</p>
<p><a href="/luma-contributors/fn/raster-registration">View Raster registration (graph)</a></p>
<h3 id="gpurasterregiongraph">GPURasterRegionGraph</h3>
<p>Auto selects fixed Boruvka for larger fixed-count requests, supporting 65,535 regions subject to
device bindings. Dense and adaptive routes retain 256 regions.</p>
<p>This example assembles two tile cores with different local label numbering through <code>addRasterRegionGraphTiles</code>, then captures actual adaptive-merge results and assembly kernels.</p>
<p>{/* lens:GPURasterRegionGraph */}</p>
<p><a href="/luma-contributors/fn/region-adjacency-graph">View Region adjacency graph (graph)</a></p>
<h3 id="gpurasterspectralunmixing">GPURasterSpectralUnmixing</h3>
<p>Construct <code>GPURasterSpectralUnmixing</code> using the <a href="#spectral-unmixing-rs10">Constraints, stopping and residuals</a>.</p>
<p>{/* lens:GPURasterSpectralUnmixing */}</p>
<p><a href="/luma-contributors/fn/spectral-unmixing">View Spectral unmixing (graph)</a></p>
<h3 id="gpurasterseasonalbreak">GPURasterSeasonalBreak</h3>
<p>Construct <code>GPURasterSeasonalBreak</code> using the <a href="#seasonal-decomposition-breaks-and-monitoring-rs11">Fitting and monitoring contracts</a>.</p>
<p>{/* lens:GPURasterSeasonalBreak */}</p>
<p><a href="/luma-contributors/fn/seasonal-break-detection">View Seasonal break detection (graph)</a></p>
<h3 id="measured-execution-phases">Measured execution phases</h3>
<p>The opt-in raster phase harness (<code>modules/analysis/test/gpu-raster/remote-sensing/raster-performance-README.md</code>) measures small and larger RS02–RS04/RS06–RS11 workloads, including both mean and Savitzky–Golay temporal operations. It separates preparation, upload, compilation, first execution, resident repetitions, changed-input repetitions and readback; GPU timestamp runs are recorded separately when available. Graph physical transient bytes are measured from compiled allocations. Independent CPU and analytic checks validate initial, repeated and updated outputs. These bounded structured workloads do not certify every option or worst-case performance. The recorded native run retains all twenty measured cases, raw samples and source hashes. Earlier RS01/RS05 measurements remain in the tranche-one record.</p>
<h2 id="gpurasterpansharpen"><code>GPURasterPansharpen</code></h2>
<p>Align and resample the multispectral bands to the panchromatic (PAN) grid before construction.
The fused bands use that affine and preserve storage row order. Supply two to four uniquely
named multispectral bands in output order and, for metrics, reference bands on the same grid
with the same IDs in the same order. Packed buffer bands and single raster texture views are
supported. Native nodata and zero validity exclude samples before calibration. Offset integer
radiometry is centered in the native representation before converting to float32.</p>
<p>Use <code>getGPURasterPansharpenParameterValues</code> with the ordered band IDs to write six float32
values to a caller-owned <code>GPUParameterBuffer</code>. Pass its graph view as <code>parameters</code> and register
the contributor with <code>graph.add</code>. Supply a packed grid-sized float32 view per fused band and
one separate packed grid-sized uint32 <code>output.validity</code> view. Give each output view its own physical buffer and keep output buffers separate from
inputs. Import each physical backing buffer once. Reuse the graph when raster contents, masks, band weights, gain or resolution ratio
change. Method, box size, grid and bindings are set at construction.</p>
<p>The simulated intensity <code>I</code> is the weighted mean of calibrated multispectral bands. The
<code>bandWeights</code> settings name a nonnegative weight for every band ID, with at least one positive
weight. The default gives all bands equal weight. The packer scales all weights by a common
power of two. For each multispectral band value <code>M</code> and PAN value <code>P</code>:</p>
<table>
<thead>
<tr>
<th>Method</th>
<th>Fusion</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>brovey</code></td>
<td><code>M × (P / I)</code>. Preserves the valid input spectrum when the weighted numerator is zero or within four float32 epsilons times the sum of absolute weighted terms.</td>
</tr>
<tr>
<td><code>fast-ihs</code></td>
<td><code>M + (P − I)</code>, generalized additive intensity substitution.</td>
</tr>
<tr>
<td><code>gram-schmidt</code></td>
<td>Mode 1. Matches PAN mean and standard deviation to the simulated intensity, then injects the matched PAN minus intensity with gain <code>cov(M,I) / var(I)</code>. A fixed reduction tree builds the moments over jointly valid cells. Zero PAN or intensity variance preserves the input spectrum.</td>
</tr>
<tr>
<td><code>hpf</code></td>
<td><code>M + injectionGain × (P − boxMean(P))</code>. A clipped odd box includes in-bounds valid PAN values only. Constant PAN gives exactly zero detail. The box side defaults to 3 and the gain defaults to 1.</td>
</tr>
</tbody>
</table>
<p>Fusion requires a valid PAN center and every multispectral band. An invalid or nonrepresentable
fused spectrum writes NaN in every band and clears the shared validity. A one-row uint32
<code>output.status.validCount</code> counts valid fused cells, including preserved spectra.</p>
<p>Supply <code>reference</code> and <code>output.metrics</code> together. Metrics use only complete valid pairs.
<code>rmse</code> uses a population divisor. ERGAS is
<code>100 × resolutionRatio × sqrt(mean((RMSE_band / mean(reference_band))²))</code>. The ratio is
the native fine PAN pixel spacing divided by the native coarse multispectral pixel spacing,
for example 0.25 for 1 m PAN and 4 m multispectral. An exactly matched zero-mean band contributes
zero, and an unmatched zero-mean band makes ERGAS undefined. <code>meanSpectralAngle</code> (SAM) averages
angles in degrees over pairs with two nonzero spectra.</p>
<p><code>uiqi</code> averages each band's luminance and centered covariance agreement over nonempty sliding
8 × 8 windows at stride one. An axis shorter than eight cells uses the full axis extent.
<code>meanUiqi</code> averages the band scores. The optional four-band <code>q4</code> uses quaternion covariance
along with contrast and mean-vector norm factors. It averages nonempty 32 × 32 nonoverlapping
blocks anchored in the top left, with clipped right and bottom edge blocks. Windows and blocks
carry equal weight regardless of how many valid pairs they contain. Coincident zero denominators
in the luminance or contrast terms use a neutral factor of one. Empty support and unrepresentable
arithmetic yield NaN for the affected score.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Format and shape</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>output.metrics.rmse</code>, <code>output.metrics.uiqi</code></td>
<td>One float32 per band, in input band order.</td>
</tr>
<tr>
<td><code>output.metrics.meanUiqi</code>, <code>output.metrics.meanSpectralAngle</code>, <code>output.metrics.ergas</code>, <code>output.metrics.q4</code></td>
<td>One float32 per metric. Q4 is optional and requires four bands.</td>
</tr>
<tr>
<td><code>output.metrics.status.validCount</code></td>
<td>One uint32 counting complete valid fused and reference pairs.</td>
</tr>
<tr>
<td><code>output.metrics.status.spectralAngleValidCount</code></td>
<td>One uint32 counting valid pairs with two nonzero spectra.</td>
</tr>
</tbody>
</table>
<p>The grid may hold up to 16,777,216 cells. Device storage binding, backing allocation and
raster conversion dispatch limits can lower that bound. The metric publication pass uses
seven storage bindings, or eight with Q4. The HPF box side is an odd integer from 1 through
17. Stage any degradation and resampling before running a reduced-resolution evaluation.</p>
<p>Brovey invalidates the spectrum if its PAN-to-intensity ratio overflows float32, even when
the fused values would fit. With positive PAN variance, Gram–Schmidt invalidates the supported
spectra if nonzero intensity contrast yields a centered sum of squares below the normal
float32 range.</p>
<p>The GPU fixtures compare all four fusion methods and the quality metrics with a float64
oracle. They cover matched degradation, a known Brovey ratio, constant and masked scenes,
and the extreme-magnitude limits.</p>
<ul>
<li>Tu et al. (2001), fast IHS and Brovey, equations (34)–(36). <a href="https://doi.org/10.1117/1.1355956">Image fusion with saturation compensation</a></li>
<li>Laben and Brower (2000), Gram–Schmidt PAN simulation and matching. <a href="https://patents.google.com/patent/US6011875A/en">US6011875A</a></li>
<li>Chavez, Sides and Anderson (1991), high-pass filtering. <a href="https://pubs.usgs.gov/publication/70016614">USGS publication</a></li>
<li>Wald (2000), fine-to-coarse resolution ratio and normalized synthesis error. <a href="https://hal.science/hal-00395027">ERGAS</a></li>
<li>Wang and Bovik (2002), scalar universal image quality index. <a href="https://www.ece.uwaterloo.ca/~z70wang/publications/uqi.html">UIQI</a></li>
<li>Alparone et al. (2004), quaternion quality index, equation (13). <a href="https://doi.org/10.1109/LGRS.2004.836784">Q4</a></li>
</ul>
<p>{/* lens:GPURasterPansharpen */}</p>
<p>{/* parameters: GPURasterPansharpen generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterpansharpen-parameters"><code>GPURasterPansharpen</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterPansharpen</code>.</p>
<ul>
<li>Packer: <code>getGPURasterPansharpenParameterValues(bandIds, settings?)</code>, writes <code>GPU_RASTER_PANSHARPEN_PARAMETER_LENGTH</code> (6) <code>float32</code> values.
<ul>
<li><code>bandIds</code> (<code>readonly string[]</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterPansharpenParameterValues</code>:</p>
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
<td><code>bandWeights</code> (optional)</td>
<td><code>Readonly&#x3C;Record&#x3C;string, number>></code></td>
<td>Nonnegative weights keyed by multispectral band ID. Supply every band exactly once and at least one positive weight. Defaults to equal weights. Used by Brovey, fast IHS and GS.</td>
</tr>
<tr>
<td><code>injectionGain</code> (optional)</td>
<td><code>number</code></td>
<td>Nonnegative finite multiplier for the high-pass residual. Defaults to 1.</td>
</tr>
<tr>
<td><code>resolutionRatio</code> (optional)</td>
<td><code>number</code></td>
<td>Fine PAN ground sample distance divided by native coarse MS ground sample distance, in (0, 1]. For example, use 0.25 for 1 m PAN and 4 m MS. Defaults to 1.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpurasterdarkobjectcorrection"><code>GPURasterDarkObjectCorrection</code></h2>
<p>Select candidate dark pixels on the calibrated top-of-atmosphere (TOA) band grid. Use a
homogeneous dark target in a suitable band and screen clouds, cloud shadows, saturation and bad
pixels. The model assumes zero clear reflectance at the darkest usable selected cell and a constant
additive path contribution over the supplied window. It estimates <code>max(0, minimum selected TOA reflectance)</code> from cells with a nonzero mask, finite reflectance and nonzero input validity when
that view is supplied. It subtracts the estimate from every usable input cell. Corrected
reflectance may be negative or greater than one.</p>
<p>An unusable dark selection publishes NaN path reflectance and clears all output validity. A
missing or nonfinite source value or a residual outside finite float32 range publishes quiet NaN
with validity zero. A residual exactly at the float32 limit remains eligible. Rounding and
subnormal flushing can affect in-range results. The optional <code>output.status.approximation</code> word
is one when the model publishes a path estimate and zero when the selection is unusable.
<a href="https://www.w3.org/TR/WGSL/#floating-point-evaluation">WGSL floating-point evaluation</a></p>
<p>Use an invertible grid affine and one packed buffer-backed band with identity calibration and
no native nodata sentinel. Pass nodata through input validity or NaN. All views must belong
to the same graph and use <code>Buffer.STORAGE</code>. Keep writable views in separate physical buffers
disjoint from the inputs. The operation preserves the source cell order, affine and CRS.
Device storage binding, alignment, allocation and dispatch limits apply. The published
<code>GPURasterStatistics</code> uses an 8 × 8 preparation workgroup and 256-thread reductions in luma.gl
10.0.0. Scratch scales with the window cell count, including parallel reduction storage.
Grid shape, view layouts and optional ports are fixed at construction. Input reflectance,
input validity and mask contents can change on replay.</p>
<h3 id="gpurasterdarkobjectcorrection-parameters"><code>GPURasterDarkObjectCorrection</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterDarkObjectCorrection</code>.</p>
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
<td><code>id</code> (optional)</td>
<td><code>string</code></td>
<td>Node ID prefix. Defaults to <code>raster-dark-object-correction</code>.</td>
</tr>
<tr>
<td><code>grid</code></td>
<td><code>GPURasterMetadata</code></td>
<td>Common grid for the calibrated band and dark mask.</td>
</tr>
<tr>
<td><code>input</code></td>
<td><code>GPURasterBufferBand&#x3C;'float32'></code></td>
<td>Packed, dimensionless, calibrated L1C TOA reflectance, with optional packed uint32 validity of the same length.</td>
</tr>
<tr>
<td><code>mask</code></td>
<td><code>GraphDataView&#x3C;'uint32'></code></td>
<td>One word per cell. Nonzero selects a dark candidate for path estimation.</td>
</tr>
<tr>
<td><code>output</code></td>
<td><code>GPURasterDarkObjectCorrectionOutput</code></td>
<td>Packed float32 <code>values</code> and uint32 <code>validity</code> with one element per cell, one float32 <code>pathReflectance</code>, and optional one-row uint32 <code>status.approximation</code>.</td>
</tr>
</tbody>
</table>
<h3 id="calibrate-and-compose-spectral-indices">Calibrate and compose spectral indices</h3>
<p>For original Sentinel-2 SAFE L1C DN, map the asset metadata to <code>noDataValue: 0</code>,
<code>scale = 1 / QUANTIFICATION_VALUE</code> and <code>offset = RADIO_ADD_OFFSET / QUANTIFICATION_VALUE</code>
for the band. Use zero offset for older unshifted DN. Honor the stored encoding when the
provider has already changed the coefficients. <a href="https://sentiwiki.copernicus.eu/web/s2-products">Sentinel-2 products</a></p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPURasterBandCalibration,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPURasterDarkObjectCorrection,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterBandCalibrationProps,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterDarkObjectCorrectionProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> nativeBand</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterBandCalibrationProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'input'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterDarkObjectCorrectionProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'grid'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> darkPixelMask</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterDarkObjectCorrectionProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'mask'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> calibratedOutput</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterBandCalibrationProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> correctedOutput</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterDarkObjectCorrectionProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> calibration</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterBandCalibration</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">nativeBand</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">id</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}-calibrate\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  grid,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  input: nativeBand,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  encoding: {kind: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'asset-scale-offset'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: calibratedOutput</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(calibration);</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> correction</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterDarkObjectCorrection</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">nativeBand</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">id</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}-correct\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  grid,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  input: calibration.outputBand,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  mask: darkPixelMask,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: correctedOutput</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(correction);</span></span></code></pre>
<p>Repeat with unique graph IDs and a band-specific dark mask and path estimate for each
co-registered band. Pass the resulting <code>outputBand</code> views, which borrow corrected values and
validity, to <code>GPURasterNBR</code> or another spectral index. Submit the composed graph to keep
calibration, correction and spectral indexing on the GPU. The <code>grid</code> property retains the
source grid.</p>
<h3 id="arithmetic-acceptance">Arithmetic acceptance</h3>
<p>The binary64 fixture injects haze of <code>0.08</code> and <code>0.04</code> into known clear NIR and SWIR2
values. It encodes synthetic native DN with a nonzero radiometric offset and decodes the DN
in binary64. The headless cases specify absolute tolerances of <code>2e-7</code> for path reflectance
and corrected values and <code>3e-6</code> for NBR, with exact validity and approximation flags.
Additional cases exercise multiple reduction workgroups, empty and negative path estimates,
changing input validity, distinct view offsets and finite float32 range boundaries.
A Node regression checks that inspecting the command declarations before <code>graph.add(correction)</code>
reuses the correction and delegated statistics nodes on the same graph.</p>
<h3 id="paired-l2a-comparison-protocol">Paired L2A comparison protocol</h3>
<p>Pair L1C and L2A granules from the same spacecraft, sensing time and MGRS tile. Record product
IDs, timestamps, processing baselines, exact windows and source metadata. Compare the same
spectral band at matching native resolution, such as B8A and B12 at 20 m. Calibrate L1C to TOA
and L2A to bottom-of-atmosphere (BOA) reflectance with their respective coefficients. Match the
affine, CRS, pixel interpretation and window. If grids differ, record the resampling method or
exclude the pair from the native-grid comparison. Load the bands and quality classifications
through loaders.gl. <a href="https://sentiwiki.copernicus.eu/web/s2-processing">Sentinel-2 processing</a></p>
<p>Choose the dark mask before examining L2A reflectance. In a held-out window, use quality and
scene classification flags to exclude clouds, cirrus, cloud shadows, snow, saturation and
nodata. Record sample count, valid overlap, dark selections and path reflectance. By scene,
band and surface type, report the median signed error, median absolute error and 95th percentile
absolute error for both corrected and original TOA compared with paired L2A BOA. Proposed
qualification targets are median absolute error at most <code>0.02</code> and 95th percentile absolute
error at most <code>0.05</code> in dimensionless reflectance for each declared clear-data band and scene.
Paired-scene qualification remains open across scenes and haze regimes. Sen2Cor and atmospheric
lookup tables remain follow-up work.</p>
<p>The arithmetic fixtures and live run use synthetic reflectance. Retain source metadata,
acquisition year and provider notices for published scene comparisons. Credit modified imagery
with “Contains modified Copernicus Sentinel data (YEAR)” and follow the provider's redistribution
terms. <a href="https://dataspace.copernicus.eu/terms-and-conditions">Copernicus terms</a> · <a href="https://documentation.dataspace.copernicus.eu/FAQ.html">Attribution guidance</a></p>
<p>{/* lens:GPURasterDarkObjectCorrection */}</p>
<h2 id="gpurastercloudmask"><code>GPURasterCloudMask</code></h2>
<p>Import <code>GPURasterCloudMask</code>, <code>planRasterCloudMaskWeights</code> and <code>packRasterCloudMaskWeights</code> from
<code>@luma-contributors/analysis/raster-analysis</code>. Supply aligned packed float32 bands in
<code>input: [red, green, nearInfrared]</code> order and a common affine <code>grid</code>. Use 10–50 m ground sampling
for V2 or 5–50 m for V3 and V4. The contributor preserves the source affine basis, row order and
pixel interpretation. Omit <code>outputBounds</code> for the full raster, or pass half-open column and row
bounds <code>[left, top, right, bottom]</code>. The resulting <code>window.inputGrid</code> and <code>window.outputGrid</code>
identify the required input coverage and output window. <a href="https://huggingface.co/NickWright/OmniCloudMask">OmniCloudMask model card</a></p>
<p>Select <code>modelVersion</code> 2, 3 or 4. V2 and V3 use the fastai Dynamic U-Net decoder. V4 uses the
segmentation-models-pytorch U-Net decoder. Supply a RegNetY-004 or EdgeNeXt-Small checkpoint
from that version, or supply both distinct encoders to average their logits in each tile.
<code>planRasterCloudMaskWeights({modelVersion, encoder})</code> gives the packed shard lengths and layer
offsets. <code>packRasterCloudMaskWeights({modelVersion, encoder, safetensors})</code> takes the official
Safetensors state dictionary and folds evaluation batch normalization into float32 weights
and biases. Upload the returned shards as storage buffers and import them into the command
graph in shard order. Use the same <code>maximumWeightBufferByteLength</code> when planning, packing and
binding a model if you override the 32 MiB default. The caller supplies the checkpoints.
Supported V2–V4 weights are MIT licensed. <a href="https://github.com/DPIRD-DMA/OmniCloudMask/blob/main/omnicloudmask/model_download_links.csv">Official checkpoint list</a> · <a href="https://huggingface.co/NickWright/OmniCloudMask/blob/main/LICENSES.md">Per-file model-weight licences</a></p>
<p>Each tile normalizes each band using the mean and population standard deviation of its finite,
valid calibrated samples. Missing samples and constant bands contribute zero to the model.
A pixel is eligible if any input band is valid. A raw sample of zero is treated as missing by
default. Use <code>noDataValue: NaN</code> to retain finite zeros with static metadata, or use the optional
four-word calibration view with its raw nodata enable flag cleared.</p>
<p>Set <code>tileWidth</code>, <code>tileHeight</code>, <code>halo</code> and <code>maximumTileBatchByteLength</code>. Effective tile axes must
be at least 32 pixels. Requested axes are capped at 2,048 and device storage binding, backing
buffer, dispatch and tile byte limits can lower the usable sizes. The tile byte budget covers
the reusable tile workspace and mosaic correction. Weights and resident input and output buffers
consume additional device memory. The tile stride per axis is the requested size minus twice
<code>halo</code>. The final tile shifts inward to meet the raster edge. At an
internal edge, the shared tiler applies <code>min(1, (distance + 1) / (halo + 1))</code> along each axis.
Logits from eligible tiles are blended before softmax. The overlap taper can change class
labels compared with OmniCloudMask on the same tile lattice. Tile-local normalization and
global network context can change predictions over the full scene.
<code>output.status.approximation</code> is one for a multi-tile lattice.</p>
<table>
<thead>
<tr>
<th>Output view</th>
<th>Layout and meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>output.probabilities</code></td>
<td>Four channel-major float32 softmax planes in clear, thick cloud, thin cloud and cloud shadow order. Valid cells sum to one within float32 rounding.</td>
</tr>
<tr>
<td><code>output.labels</code></td>
<td>One uint32 per cell containing the winning class index. The first class wins ties.</td>
</tr>
<tr>
<td><code>output.validity</code></td>
<td>One uint32 per cell, set to one when an eligible tile contributes finite predictions.</td>
</tr>
<tr>
<td><code>output.weightSum</code></td>
<td>One float32 per cell summing eligible tile weights.</td>
</tr>
<tr>
<td><code>output.status</code></td>
<td>One uint32 per field for <code>complete</code>, <code>approximation</code>, <code>tileCount</code>, <code>batchCount</code> and <code>budgetLimitedBatchCount</code>.</td>
</tr>
</tbody>
</table>
<p>Missing cells have label <code>0xffffffff</code>, NaN probabilities and zero validity and weight.
Failed convolutions and nonfinite EdgeNeXt covariance moments or scores exclude the affected
tile. Extreme finite query and key values can overflow the float32 covariance products.
EdgeNeXt uses a float32 approximation to Gaussian-CDF GELU.</p>
<p>Add the contributor using <code>graph.add(new GPURasterCloudMask(props))</code>. The
<code>estimatedCommandNodeCount</code> includes the final softmax when present. Use <code>graphPartitionCount</code>
to size a multiple-graph submission. Set <code>graphPartition.index</code> and import the same correction,
mosaic and status storage across partitions. Submit partitions in order and replay from
partition zero. A partial checkpoint exposes blended logits at cells with positive
<code>output.weightSum</code>.
<code>output.status.complete</code> becomes one at the final checkpoint after softmax publishes the
probabilities. The caller owns all public buffers.</p>
<p>{/* lens:GPURasterCloudMask */}</p>
<h3 id="cloud-mask-tile-blending">Cloud-mask tile blending</h3>
<p>In the synthetic V4 fixture, column 16 receives thick-cloud logits of −1 and +12 with weights
1 and 1/9. Their weighted mean is +0.3 and selects thick cloud after stitching. The left tile
alone selects clear, as does a weighted mean of the two tiles' softmax probabilities. The
regression compares the stitched mosaic with independently evaluated tiles and checks probability,
class and validity words at cells covered by only one tile. The fixture uses illustrative
weights. Large-image memory qualification and trained-checkpoint comparisons remain open.</p>
<p>To assemble a cloud mosaic from cached artifacts, retain each full tile's four pre-softmax logit
planes and validity. Use the same global tile lattice, exclude invalid predictions when
replaying through <code>GPUTiledInference</code>, and apply softmax once to the stitched logits. The
WebGPU regression captures standalone tile logits at a progressive checkpoint before
<code>GPURasterCloudMask</code> softmax-normalizes <code>output.probabilities</code> in place. It compares a mosaic
stitched from one resident and one newly evaluated tile with a fully recomputed mosaic.
A dedicated production logit output and cache-serving integration remain open.
<a href="/luma-contributors/docs/api/gpu-raster/raster-embeddings#tiledinferenceviewportcache">Viewport cache API</a> · <a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/tiled-inference/cloud-mask-tiled-adapter.node.spec.ts">Node spec</a> · <a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/tiled-inference/cloud-mask-tiled-adapter.spec.ts">WebGPU spec</a></p>
<h2 id="gpurasterbackscatter"><code>GPURasterBackscatter</code></h2>
<p>Import the radar contributors from <code>@luma-contributors/analysis/raster-analysis</code> and add each
contributor to a command graph with <code>graph.add(contributor)</code>. For <code>GPURasterBackscatter</code>, set
<code>encoding</code> to <code>'intensity'</code> for already-linear power or <code>'decibels'</code> for power dB. The dB
path computes 10 to the power of dB/10. Linear zero is valid. Negative intensity, nonfinite
values, masked cells and inputs above 385.318359375 dB on the dB path produce NaN and zero
validity. The ceiling allows for float32 exponent rounding. Very small powers may underflow
to zero on the GPU.</p>
<p>Provide a packed row-major float32 buffer band with identity scale and offset. The band can
supply a uint32 validity view and a native float32 nodata marker. All radar contributors use
the declared pixel order. The grid requires a finite affine with a finite nonzero determinant.
An overview level must be a nonnegative safe integer, and an optional level-zero origin must
contain two finite coordinates. The caller aligns every grid and band.</p>
<p>The converter, Lee filter and Galileo normalizer each take 1–16,777,216 cells. Their output
<code>values</code> and <code>validity</code> views have exactly one row per cell, and <code>status.complete</code> has one
uint32 word. The caller owns the views. Keep writable views disjoint from inputs and one
another. The converter and Galileo use one dispatch with up to six storage bindings. The
Lee filter uses one dispatch with up to seven. Each packed view must fit the device's
binding and alignment limits.</p>
<p>A supplied <code>inputComplete</code> word other than one invalidates all cells and clears
<code>output.status.complete</code>. Otherwise, one certifies that the whole grid was classified,
including intentional nodata. Each contributor exposes a borrowed <code>band</code> over its output
values and validity and a <code>grid</code> retaining the source affine and pixel orientation. Update
the source views and resubmit the compiled graph to process a new frame.</p>
<p>{/* lens:GPURasterBackscatter */}</p>
<h2 id="gpurasterleespecklefilter"><code>GPURasterLeeSpeckleFilter</code></h2>
<p>Pass <code>converter.band</code> or an already calibrated linear-power band. With the converter, bind
its <code>output.status.complete</code> as <code>inputComplete</code> to propagate a failed frame. Supply a one-word
float32 parameter view and write <code>getGPURasterLeeSpeckleFilterParameterValues(noiseVariance)</code> before
submission. The parameter is the dimensionless variance of unit-mean multiplicative speckle,
equal to 1/ENL for a caller-supplied equivalent number of looks. Negative or nonfinite
replayed variance clears completeness and invalidates the whole output.</p>
<p>For a valid center p, the filter uses the mean μ and sample variance s² of the valid
window taps, dividing by n−1. If s² is positive, the estimate is
μ + max(0, 1 − noiseVariance × μ²/s²) × (p − μ). Flat windows retain their value. A
one-tap window, zero radius or zero noise variance preserves the valid center. The kernel
rescales powers before accumulating centered moments to avoid overflowing squared powers.</p>
<p>The square <code>radius</code> is fixed for the compiled graph and ranges from zero to eight source
pixels. Each of the two window walks has at most 289 taps. The default <code>borderMode: 'nodata'</code>
clips at the grid edge. <code>'clamp'</code> repeats edge and corner samples. Both modes skip invalid
taps and preserve an invalid center as nodata. For an interior tile, pass <code>requiredHalo</code>
to the raster halo planner and retain the processed core.</p>
<p>The binary64 fixture covers constant power, an isolated bright pixel and nodata windows.
A direct SNAP comparison can use <code>Speckle-Filter</code>, <code>filter=Lee</code>, <code>filterSizeX=3</code>,
<code>filterSizeY=3</code>, <code>estimateENL=false</code> and <code>enl=4</code> on linear intensity with clipped edges
and the same finite nodata marker. Compare valid centers with identical participating samples.
Translate masked centers explicitly because SNAP's branches can report a mean or involve
the nodata sentinel at those locations. Direct SNAP and public GRD comparisons remain open.
<a href="https://step.esa.int/main/wp-content/help/versions/11.0.0/snap-toolboxes/eu.esa.microwavetbx.sar.op.sar.processing.ui/operators/SpeckleFilterOp.html">SNAP Speckle Filter</a></p>
<p>{/* lens:GPURasterLeeSpeckleFilter */}</p>
<p>{/* parameters: GPURasterLeeSpeckleFilter generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterleespecklefilter-parameters"><code>GPURasterLeeSpeckleFilter</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterLeeSpeckleFilter</code>.</p>
<ul>
<li>Packer: <code>getGPURasterLeeSpeckleFilterParameterValues(noiseVariance)</code>, writes the <code>float32</code> parameter view.
<ul>
<li><code>noiseVariance</code> (<code>number</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gputesseraradarpack"><code>GPUTesseraRadarPack</code></h2>
<p>Filter VV and VH separately for each acquisition. Lee preserves the caller's radiometric
reference and calibrated linear units. Supply terrain correction and co-registration upstream
as required by the checkpoint. For TESSERA Nano, pass aligned linear RTC VV and VH to the
<code>'linear-rtc'</code> route. It writes continuous float32 codes using
<code>clamp((20 * log10(power) + 50) * 200, 0, 32767)</code>, with valid zero power encoded as zero.
Unit power gives 10000 before encoder standardization. The <code>'prepared'</code> route passes through
model-ready values, including prestandardized values when the encoder has <code>standardize: false</code>.
<a href="https://documentation.dataspace.copernicus.eu/APIs/openEO/openeo-community-examples/python/60_geospatial-embeddings/tessera/tessera-embedding.html">Copernicus TESSERA preprocessing</a></p>
<p>One instance packs one orbit, with 1–64 pixels and 1–512 acquisitions. Supply one uint32
ordinal day per acquisition in <code>dayOfYear</code>. Days outside 1–365 and unusable VV or VH mask the
slot and write a zero triplet. Failed producers must publish zero validity on their bands.
The output is a packed float32 <code>[pixel, acquisition, (VV, VH, day)]</code> view and a uint32
<code>[pixel, acquisition]</code> mask. The last dispatch writes <code>status.complete</code> after every slot has
been classified, even when some slots are masked. The operation has one dispatch per
acquisition and up to eight bindings, subject to device ranges and alignment.</p>
<p>Bind the borrowed <code>packer.stream</code> record as <code>sentinel1Ascending</code> or <code>sentinel1Descending</code>.
The encoder admits at most 512 observations across both orbit inputs combined.</p>
<p>{/* lens:GPUTesseraRadarPack */}</p>
<h2 id="gpugalileoradarnormalize"><code>GPUGalileoRadarNormalize</code></h2>
<p>For each filtered polarization, supply positive calibrated linear power in the checkpoint's
radiometric reference and set <code>polarization</code> to <code>'VV'</code> or <code>'VH'</code>. The contributor converts
power to 10 log10(power) and maps the polarization-specific pretraining mean ± two standard
deviations to [0, 1] without clamping. Zero power is nodata. With <code>timeCount: 1</code>, bind the
two borrowed bands to <code>groups.S1</code> in VV, VH order and supply the month separately. Prepared
normalized bands can go straight to <code>groups.S1</code>. For multiple acquisitions, supply one
band per polarization with pixel-major, acquisition-contiguous values and validity.
<a href="https://github.com/nasaharvest/galileo/blob/main/src/data/dataset.py#L102-L163">Galileo normalization formula</a> · <a href="https://github.com/nasaharvest/galileo/blob/main/config/normalization.json">Galileo pretraining statistics</a></p>
<p>{/* lens:GPUGalileoRadarNormalize */}</p>
<h3 id="focal-statistics-and-terrain-flattening-follow-up">Focal statistics and terrain flattening follow-up</h3>
<p><code>GPUFocalStatistics</code> supplies a clipped focal mean, population standard deviation and
count for diagnostics. Multiply its population variance by n/(n−1) for n > 1 to obtain
the sample variance used here. A matching Lee result also needs the center mask, chosen
edge rule and variance-dependent gain. <code>GPURasterNeighborhood</code> provides a linear stencil.</p>
<p>For a future local-incidence calculation, use the affine-aware slope, aspect and validity
from <code>GPUTerrainDerivatives</code> with the DEM-to-sensor look vector on the same grid.
<code>GPUReliefShading</code> illustrates the terrain normal convention. SNAP-style radiometric
terrain flattening also needs illuminated-area normalization in radar geometry, with
DEM facets, visibility, shadow, layover and the supplied radiometric reference.
<a href="https://step.esa.int/main/wp-content/help/versions/9.0.0/snap-toolboxes/org.esa.s1tbx.s1tbx.op.sar.processing.ui/operators/TerrainFlatteningOp.html">SNAP Terrain Flattening</a></p>
<h2 id="rpc00btransform"><code>RPC00BTransform</code></h2>
<p>Import the three CPU point-transform classes from <code>@luma-contributors/analysis/raster-analysis</code>.
Construct <code>new RPC00BTransform({model, imageOrigin})</code> with caller-decoded RPC00B coefficients.
The class captures one camera at construction. Call <code>geographicToPixel([longitude, latitude, height])</code>
or <code>pixelToGeographic([line, sample], height)</code> for binary64 point results. Longitude and latitude
are in degrees in the camera datum. Height is ellipsoidal meters.</p>
<p>Pixels use tile-relative <code>[line, sample]</code> coordinates. <code>imageOrigin</code> is the full-image integer
index of the first pixel of the tile. Choose <code>pixelInterpretation: 'point'</code> for integer pixel
centers or <code>'area'</code> for GDAL's pixel-corner coordinates. For example, the first pixel center is
<code>[0.5, 0.5]</code> in the area convention. Both CPU graph operations use the same option.</p>
<p>The inverse starts at the camera's ground longitude and latitude offsets. It holds height fixed
and uses the analytic RPC00B Jacobian in normalized ground coordinates. It tries one full Newton
step and up to seven successive halvings per update, accepting only a strict decrease in Euclidean
pixel residual. A pivot ratio below <code>1e-6</code> after row scaling and equilibration indicates a
singular or numerically ill-conditioned Jacobian. Convergence requires a usable Jacobian
and a residual at or below <code>maximumReprojectionResidual</code>.</p>
<table>
<thead>
<tr>
<th>Result</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>validity</code></td>
<td>One if a finite candidate and residual are available.</td>
</tr>
<tr>
<td><code>status.converged</code></td>
<td>One if the solve meets the residual and Jacobian criteria. Require this flag to accept a solved point.</td>
</tr>
<tr>
<td><code>status.iterationCount</code></td>
<td>Accepted Newton updates, excluding rejected trials.</td>
</tr>
<tr>
<td><code>status.iterationLimitReached</code></td>
<td>The update budget ended before convergence.</td>
</tr>
<tr>
<td><code>status.singularJacobian</code></td>
<td>The local Jacobian was singular or too ill-conditioned.</td>
</tr>
<tr>
<td><code>status.stalled</code></td>
<td>The solve could not make a usable improving step or certify the derivative arithmetic.</td>
</tr>
</tbody>
</table>
<p>An invalid inverse request or an unavailable seed projection returns NaN coordinates and
residual with zero validity and diagnostics. A finite estimate can survive a budget exit or
singularity. The solver finds a local root on the camera's longitude branch. A singular seed,
multiple roots or a query outside the calibration footprint can prevent recovery of the
intended point. Apply the calibration footprint and any longitude wrapping in the caller.
Polynomial sums and the unscaled rational quotient must stay finite in binary64, even when
the mathematical pixel coordinate is finite. Nonfinite derivative arithmetic prevents
inverse certification.</p>
<h3 id="rpc00btransform-parameters"><code>RPC00BTransform</code> parameters</h3>
<table>
<thead>
<tr>
<th>Property</th>
<th>Type</th>
<th>Default and contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>model</code></td>
<td><code>RPC00BModel</code></td>
<td>Required, decoded RPC00B camera.</td>
</tr>
<tr>
<td><code>imageOrigin</code></td>
<td><code>RPC00BLineSample</code></td>
<td><code>[0, 0]</code>, full-image integer origin in line/sample order.</td>
</tr>
<tr>
<td><code>pixelInterpretation</code></td>
<td><code>'point' | 'area'</code></td>
<td><code>'point'</code>, integer pixel centers. Use <code>'area'</code> for pixel-corner coordinates.</td>
</tr>
<tr>
<td><code>spatialContext</code></td>
<td><code>GPUSpatialContext</code></td>
<td>Longitude/latitude context with ellipsoidal height.</td>
</tr>
<tr>
<td><code>denominatorTolerance</code></td>
<td><code>number</code></td>
<td><code>1e-6</code>, in <code>[0, 1)</code>. Rejects cancellation relative to the sum of absolute denominator contributions. A zero tolerance still rejects exact poles.</td>
</tr>
<tr>
<td><code>maximumIterations</code></td>
<td><code>number</code></td>
<td><code>20</code>, integer from 0 through 64.</td>
</tr>
<tr>
<td><code>maximumReprojectionResidual</code></td>
<td><code>number</code></td>
<td><code>1e-6</code> pixels, finite and nonnegative.</td>
</tr>
<tr>
<td><code>id</code></td>
<td><code>string</code></td>
<td><code>rpc-transform</code>, used in validation errors.</td>
</tr>
</tbody>
</table>
<h3 id="cpurpcgeographictopixeloperation"><code>CPURPCGeographicToPixelOperation</code></h3>
<p>For a mixed graph, construct <code>CPURPCGeographicToPixelOperation</code> with the same camera options
except the two inverse limits. Supply <code>pointCount</code> and a named <code>ground</code> vector of packed
<code>float32x3</code> rows. Provide names for <code>output.lineSample</code> (<code>float32x2</code>) and <code>output.validity</code>
(<code>uint32</code>). Invalid or unrepresentable pixels are NaN with zero validity. The default operation
ID is <code>rpc-geographic-to-pixel</code>.</p>
<h3 id="cpurpcpixeltogeographicoperation"><code>CPURPCPixelToGeographicOperation</code></h3>
<p>Construct <code>CPURPCPixelToGeographicOperation</code> with the camera options, inverse limits and
<code>pointCount</code>. Supply distinct names for the <code>lineSample</code> (<code>float32x2</code>) and <code>ellipsoidalHeights</code>
(<code>float32</code>) inputs. The tile-relative line/sample output of <code>GPURPC00BForward</code> can feed this
operation at the same image origin. Provide names for <code>output.ground</code> (<code>float32x3</code>),
<code>output.reprojectionResidual</code> (<code>float32</code>), <code>output.validity</code> (<code>uint32</code>) and the five
<code>output.status</code> columns listed above, each a point-aligned <code>uint32</code> vector. The default
operation ID is <code>rpc-pixel-to-geographic</code>.</p>
<p>Both named operations return one dense output row per input row in the original order.
<code>pointCount</code> is an integer from 0 through <code>CPU_RPC_TRANSFORM_MAXIMUM_POINT_COUNT</code> (1,048,576).
At that cap the inverse result uses 40 MiB before executor copies. The two inverse bounds
have the same defaults as the host class. Construction rejects unsupported writable
status destinations.</p>
<p>After a host solve converges, the inverse graph operation rechecks the Jacobian at the
published float32 location. A singular published Jacobian clears convergence and sets
<code>singularJacobian</code>. The binary64 residual at that location and its stored float32 value must
both satisfy the tolerance. A nonfinite Jacobian, an excessive residual or a lost converged
candidate sets <code>stalled</code> and clears convergence. If rounded coordinates cannot be reprojected
or the residual cannot be represented, the row publishes NaN coordinates and residual, zero
validity, and retains the existing iteration count and host failure flags. Prefer the binary64
point class for precise absolute longitude and latitude.</p>
<p>Convert the resulting geographic point to the shared local Cartesian frame before using
it alongside pinhole intrinsics and world-to-camera extrinsics in two-view triangulation.
That conversion is a downstream caller responsibility.</p>
<p>The original fixtures use standalone analytic equations and forward/inverse values captured
with Rasterio 1.5.1 and GDAL 3.12.4. The mixed graph spec supplies the GPU forward stage and the
CPU inverse in one graph. Computation lens coverage is deferred until a fixed-height camera
scenario can show a converged estimate, an iteration-budget exit and a singular Jacobian.
<a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/rpc-transform/rpc-transform-oracle.ts">Fixture provenance</a> · <a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/rpc-transform/rpc-transform.spec.ts">Mixed graph spec</a></p>`};export{e as default};