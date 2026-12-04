var e={slug:`api/gpu-raster/tile-reprojection`,title:`GPURasterTileReprojection`,html:`<h1 id="gpurastertilereprojection">GPURasterTileReprojection</h1>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>.</p>
<p><code>GPURasterTileReprojection</code> explicitly assembles resident source tiles on the GPU, then delegates
projection and sampling to <code>GPURasterReprojection</code>. It implements <code>GPUCommandNodeProducer</code> and can
be added to a <code>GPUCommandGraph</code>. It does not fetch tiles or read source data back to the CPU.</p>
<h3 id="gpurastertilereprojection-1"><code>GPURasterTileReprojection</code></h3>
<p>Pass <code>parameters</code> packed by <code>getGPURasterReprojectionParameterValues</code> to change source and
destination affines between encodings. Tile bounds remain fixed in source pixel coordinates;
resolution, rotation and origin can change while both grid shapes and pixel interpretations stay
fixed. The sampler composes same-CRS destination-to-source sample transforms in float64 before
packing, preserving identical grids on wide sheared lattices. It also supports double-single
projection output. Manual parameter buffers must use <a href="/luma-contributors/docs/api/gpu-raster/expansion#gpurasterreprojection">reprojection layout version 3</a>,
which anchors same-CRS evaluation near source support to preserve large scale/translation cancellation.</p>
<h2 id="source-contract">Source contract</h2>
<p>Supply <code>sourceGrid</code>, <code>destinationGrid</code>, <code>sources</code>, <code>output</code>, and the existing reprojection options
<code>inverseProjection</code>, <code>method</code> and <code>noDataPolicy</code>. Each source has a borrowed <code>input: GPURasterBand</code> and
half-open integer <code>pixelBounds: [left, top, right, bottom]</code> relative to the top-left sourceGrid pixel.
Its packed row-major storage covers exactly that rectangle, including any supplied halo.
Bounds must be nonempty and contained in sourceGrid. Empty source lists are supported.
Construction captures both grids' dimensions and affine arrays as well as the tile routing plan.
Declared options, grid fields, tile descriptors and output bindings are read once, including
inherited fields and non-enumerable getters, before validation.
Each grid's CRS authority, well-known text and nested projection JSON are copied as JSON values
at construction. Later edits to either caller-owned CRS cannot change the sampler's same-CRS
comparison. CRS object members are compared by value regardless of member order, recursively;
array order remains significant (for example, axis arrays <code>[x, y]</code> and <code>[y, x]</code> differ).
Construct a new contributor to change CRS metadata. Incompatible projection input formats are
rejected before mosaic allocation. The affine packer compares source CRS against destination CRS
when <code>inverseProjection</code> is absent; it does not compare either grid with the compiled contributor.
Supplying an inverse projection permits different source and destination CRS. Changing both CRS
together to another matching pair also passes the unprojected packer's check. Between submissions,
the caller must keep both grids and the inverse projection consistent with the compiled contributor.
A rejected affine or unprojected source/destination CRS mismatch leaves the previous packet intact.
Changing the original grid objects afterward cannot shrink the mosaic, move validated bounds
outside its allocation, or change the sampler's initial geometry. Construct a new contributor
for a different grid shape; supported affine updates still go through the explicit parameter
buffer described above. GPU views and their contents remain borrowed.</p>
<p>Each input may be a buffer band or a selected channel of a texture band; the two forms may be
mixed in one source list. Texture extents equal the tile rectangle's width and height, rather than
the whole sourceGrid. Textures select one 2D mip/layer with <code>r32float</code>/<code>rgba32float</code>,
<code>r32uint</code>/<code>rgba32uint</code> or <code>r32sint</code>/<code>rgba32sint</code> matching the scalar band format. RGBA channels are
zero-based (default zero); single-channel textures require zero. Construction validates texture
shape, format, channel and the optional band validity mask through the published raster contract.
Texture handles must include <code>Texture.SAMPLE</code> usage. Supplied tile <code>input.scale</code> and <code>input.offset</code>
must remain finite after float32 conversion; invalid usage or calibration is rejected at construction.
Every source's graph ownership is checked before the mosaic clear or any scratch allocation.</p>
<p>Buffer bands are validated at construction against their own tile extent. Values and optional
validity each have one row per tile cell. Buffer-band calibration must remain finite in float32.
Float32 nodata accepts a finite float32 value or NaN. Integer nodata must fit the native format.</p>
<p>The sourceGrid declares one shared CRS, pixel interpretation, affine lattice and resolution for all
source tiles. Bounds select cells on that lattice. Mixed overviews, resolutions or CRS require
separate explicit alignment passes. Rotated and sheared affine lattices are supported. With
full-grid packing, use the selected finite window as <code>sourceGrid</code>. When adapting
<code>GPURasterTile</code> or <code>GPURasterTileHaloSource</code>, subtract that window's origin from their available
pixel bounds and use its affine. Use one overview level for all bounds. In automatic mode, keep
resident tile bounds in the supplied source grid's coordinates.</p>
<h2 id="automatic-source-windows">Automatic source windows</h2>
<p>Pass <code>maximumSourceWindowCellCount</code> and a one-row <code>uint32</code> view at
<code>output.status.candidateOverflow</code> together. Capacity is a positive integer up to the number of
<code>sourceGrid</code> cells. Omit both to assemble the full <code>sourceGrid</code> as before.</p>
<p>On every submission, the GPU maps all destination sample centers into source sample coordinates,
expands them by the selected filter's support and clips to <code>sourceGrid</code>. It reduces the result to
one rectangular window. This includes interior extrema and skips invalid projection results.
The sampler reuses the same projected positions. Writing a new affine packet changes the window
on the next encoding. Tile writes are clipped to that window and preserve source priority.</p>
<p>Supply resident tiles for the desired support, including any neighbors the filter needs. Tile
discovery and fetching remain caller responsibilities. Disjoint footprints still consume the
area of their enclosing rectangle. If the rectangle exceeds capacity, <code>candidateOverflow</code> is
1 and every destination value is NaN with validity zero. Empty support gives the same invalid
output with <code>candidateOverflow</code> set to 0. The flag is rewritten each submission.</p>
<h2 id="priority-coverage-and-interpolation">Priority, coverage and interpolation</h2>
<p>Sources are ordered from low to high priority. Later sources overwrite earlier samples, including
invalid samples. This rule is stable across overlapping cores and halos; put authoritative cores
after lower-priority halo sources. Each band resolves its own raw nodata, validity, finite-value
checks, scale and offset before copying. Missing coverage and invalid samples produce output
validity zero and NaN values. Invalid higher-priority samples do not fall back to older tiles.</p>
<p>All interpolation taps resolve from the assembled mosaic and can cross tile seams. Both
contributors accept <code>method: 'nearest' | 'bilinear' | 'cubic' | 'lanczos-3'</code> (default
<code>'bilinear'</code>) and <code>noDataPolicy: 'propagate' | 'renormalize'</code> (default <code>'propagate'</code>). Unknown
options reject at construction. See <a href="/luma-contributors/docs/api/gpu-raster/expansion#interpolation-and-nodata">interpolation and nodata</a>
for the signed weights, magnitude limits and validity rules. When manually dividing work into
independent windows, include filter support as needed around the required sample centers. Bilinear
can need one neighboring cell per axis, Keys cubic two and Lanczos-3 three.
Nearest sampling compares the fractional coordinate to 0.5 before incrementing the integer part.
Exact half-cell ties select the higher index; representable coordinates just below a tie select
the lower index without rounding an added 0.5.</p>
<p>Projection remains destination driven. An explicit inverse projection is required when destination
and source CRS differ. Projection-domain invalidity propagates to output validity. Coordinates and
samples are float32; double-single inverse projections are supported by the sampler. The adapter adds no longitude wrapping.
Use local coordinates and bounded windows when large world origins would lose pixel precision.</p>
<h2 id="continuous-values-and-native-integer-labels">Continuous values and native integer labels</h2>
<p><code>method: 'nearest'</code> alone still returns calibrated <strong>continuous float32</strong> <code>output.values</code>.
Integers beyond 2^24 may round, so do not use that output to recover categorical IDs.
For exact labels, additionally request <code>output.labels</code> with format <code>uint32</code> or <code>sint32</code>, matching
every source band. This route requires explicit <code>method: 'nearest'</code>, integer inputs of one common
format, and identity calibration (<code>scale: 1</code>, <code>offset: 0</code>). Native nodata is compared before any
float conversion, and mosaic assembly preserves label bits.</p>
<p>Always request/read <code>output.validity</code> alongside labels: zero means the label word is unspecified;
nonzero makes that destination label usable. For uint32 input <code>[16777216, 16777217]</code> and identity geometry,
<code>method: 'nearest', output: {values, validity, labels}</code> preserves both exact label words with
validity <code>[1, 1]</code>, while continuous float32 values are <code>[16777216, 16777216]</code>.
With unit cells, shifting the destination origin by half a source cell in the positive X
direction selects exact ID <code>16777217</code> then outside support: validity <code>[1, 0]</code>, and the second
label word is unspecified. Nearest ties select the higher source index; no extrapolation occurs.
<code>output.values</code> remains required alongside optional native labels. A missing tile or native nodata
makes validity zero. A supplied native nodata sentinel must be an integer in the selected uint32
or sint32 domain. This is the same
<a href="/luma-contributors/docs/api/gpu-raster/expansion#gpurasterreprojection">integer-label route as single-grid reprojection</a>.</p>
<h2 id="resources-and-reuse">Resources and reuse</h2>
<p>The two mosaic planes use eight bytes per sourceGrid cell by default or per configured capacity
cell in automatic mode. The full-grid continuous route can need two extra canonicalization
planes. Automatic planning adds up to 24 bytes per destination cell across five planes, plus
reduction partials. Tile conversion can process and allocate for a complete resident tile even
when its copy is clipped to the window. Every allocation and storage binding must fit the
device. Automatic selection and the signed filters limit source axes to <code>2^24</code> cells.
Automatic selection allows at most <code>2^31 - 1</code> destination cells before device limits because
it stores an interleaved coordinate pair per cell.</p>
<p><code>estimatedCommandNodeCount</code> is <code>3 + 2 * sources.length</code> with full-grid packing, with an extra
22 reserved in automatic mode. Each route binds its own tile and the mosaic planes. The
automatic route also binds the computed window. Full-grid native-label sampling uses one fewer
node and avoids the two full-grid canonicalization planes. Construction checks the estimate
against 32,768 nodes before reading tile metadata. It accepts at most <strong>16,382 source tiles</strong>
with full-grid packing or <strong>16,371</strong> with automatic selection. Compile size and dispatch overhead
grow with tile count.</p>
<p>Changing borrowed input buffer or texture contents and executing the same compiled graph recomputes the mosaic
and output. Tile metadata and source order are graph topology: rebuild the contributor and graph when
they change. Routes use a private construction-time snapshot of the list, bounds, band calibration
and input bindings, retaining GPU view identities. Band and storage fields supplied through inherited
or non-enumerable properties are captured with the same calibration and channel meanings as own
enumerable properties. Replacing <code>contributor.props.sources</code>, changing
borrowed tile bounds or replacing borrowed bindings does not change an existing plan; updates to
the contents of the captured GPU buffers remain visible. After destroying the compiled graph,
call <code>contributor.destroy()</code> to release optional
projection resources. Borrowed input buffers remain caller-owned.</p>
<h2 id="reference-evidence">Reference evidence</h2>
<p><code>test/oracles/raster-tile-reprojection.py</code> generates the checked-in JSON using NumPy 2.2.6 and
Rasterio 1.4.3 / GDAL 3.9.3. Rasterio directly checks interior horizontal and corner-seam bilinear
samples. Missing-support propagation, renormalization, and nodata-overwriting overlap priority are
explicit NumPy compositions; they are not claims of matching GDAL's edge-clamping behavior.</p>
<p>The focused tests cover shader parsing and eight-storage-binding limits with 32 source tiles, real
WebGPU core-device seam and corner-seam sampling, missing tiles, overlap priority, nodata, empty
coverage, and changed borrowed inputs on a reused compiled graph.</p>
<p>The signed-filter and window specs compare against a CPU sampling oracle. They cover projected
interior extrema, priority across resident tiles, overflow and empty support on affine replay,
integer-center support, and exact native nearest labels through a selected window.</p>
<p>{/* parameters: GPURasterTileReprojection generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h2 id="gpurastertilereprojection-parameters"><code>GPURasterTileReprojection</code> parameters</h2>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterTileReprojection</code>.</p>
<ul>
<li>Packer: <code>getGPURasterReprojectionParameterValues(settings)</code>, writes <code>GPU_RASTER_REPROJECTION_PARAMETER_LENGTH</code> (20) <code>float32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterReprojectionParameterValues</code>:</p>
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
<td><code>sourceGrid</code></td>
<td><code>GPURasterMetadata</code></td>
<td>Input grid whose affine maps source pixel coordinates into its CRS.</td>
</tr>
<tr>
<td><code>destinationGrid</code></td>
<td><code>GPURasterMetadata</code></td>
<td>Output grid whose affine maps destination pixel coordinates into its CRS.</td>
</tr>
<tr>
<td><code>inverseProjection</code> (optional)</td>
<td><code>CompiledProjection</code></td>
<td>Same compiled inverse projection used by the contributor.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>`};export{e as default};