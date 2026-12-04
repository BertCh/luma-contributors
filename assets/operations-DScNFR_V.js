var e={slug:`api/gpu-raster/operations`,title:`Raster analysis operations`,html:`<h1 id="raster-analysis-reference">Raster analysis reference</h1>
<p><code>@luma-contributors/analysis/raster-analysis</code> holds the raster analysis contributors that luma.gl
does not provide. Raster storage and residency, analytical overviews, pixel operations, statistics,
filters and morphology, connected components, region measurements and contours are owned by
luma.gl: see <a href="https://luma.gl/docs/api-reference/experimental/gpu-raster"><code>@luma.gl/graph/gpu-raster</code></a>.
This entry composes with those operations through <code>GPUCommandGraph</code>; it does not wrap or replace them.</p>
<p>Each contributor declares work into a caller-owned graph and never compiles, submits or reads back.</p>
<h2 id="choose-a-neighborhood-statistic">Choose a neighborhood statistic</h2>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUFocalStatistics} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterFocalPairs, GPURasterRankFilter} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span></code></pre>
<table>
<thead>
<tr>
<th>Task and import above</th>
<th>Missing center</th>
<th>Physical edge and support</th>
</tr>
</thead>
<tbody>
<tr>
<td>Moving mean, sum, extrema or population standard deviation: <code>GPUFocalStatistics</code></td>
<td>Can fill a missing center from valid neighbors; center propagation is a per-frame option</td>
<td>Clips the window and skips invalid neighbors</td>
</tr>
<tr>
<td>Covariance, correlation or regression: <code>GPURasterFocalPairs</code></td>
<td>Can fill by default; <code>propagateCenterNoData: true</code> requires both center values</td>
<td>Clips by default (<code>borderMode: 'nodata'</code>, <code>noDataPolicy: 'ignore'</code>); only jointly valid pairs participate</td>
</tr>
<tr>
<td>Median or rank: <code>GPURasterRankFilter</code></td>
<td>Preserves a missing center even with <code>noDataPolicy: 'ignore'</code></td>
<td>Clamps by default, repeating physical-edge samples</td>
</tr>
</tbody>
</table>
<p>For predictor <code>[1,NaN,3]</code>, radius 1 and omitted invalid neighbors, the center moving mean is 2;
the center rank stays invalid. Paired with response <code>[2,NaN,6]</code>, the two surviving pairs give
sample covariance 4 and regression slope 2 (center propagation disabled). A paired statistic
is not a moving mean of a single band.</p>
<p><code>GPUFocalStatistics.maximumRadius</code> is a construction-time pixel radius in 0–64; its per-frame
<code>radius</code> is clamped to that maximum. <code>requiredHalo</code> is the maximum, even when today's radius is
smaller. Focal pairs and rank filters instead fix <code>radius</code> at construction in 0–8 and advertise
that radius as <code>requiredHalo</code>. Expand every input band and mask by the advertised halo,
execute on the expanded tile, and crop to the core. Apply border policies only at the physical
domain edge; clamping at internal tile boundaries changes the statistic.
See <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpufocalstatistics">spatial focal parameters</a>,
<a href="/luma-contributors/docs/api/gpu-raster/focal-pairs">paired statistics</a>, and <a href="/luma-contributors/docs/api/gpu-raster/expansion#operations-and-contracts">rank filtering</a>.</p>
<h2 id="planrasterwindows"><code>planRasterWindows</code></h2>
<p>Import <code>planRasterWindows</code> from <code>@luma-contributors/analysis/raster-analysis</code> to divide one affine
raster level into disjoint output cores under a declared byte budget. The helper plans on the
host. The caller owns window reads, padding, allocation, graph execution and result publication.
Set <code>halo</code> to the complete receptive field in level pixels, as one radius or
<code>[horizontal, vertical]</code>. For sequential stencil passes, add their radii along each axis.</p>
<p>The planner grows the largest fitting square within the grid and optional axis caps, then grows
width and height in that order. It retries height-first when the first shape yields an unsafe
window count. The slot reservation uses a conservative footprint that can exceed any actual
window's charge when the lattice intersects the raster edges. The final row and column shrink
to the edge. Call <code>getWindow(index)</code> with row-major indices from zero to <code>windowCount - 1</code>.</p>
<p>Read the half-open <code>availablePixelBounds</code> and write only the half-open <code>corePixelBounds</code>.
<code>paddedPixelBounds</code> describes the full halo and can extend beyond the raster. <code>padding</code> is
<code>[left, top, right, bottom]</code> in cells, and <code>coreOffsetInInput</code> locates the core inside the
selected input allocation. <code>inputLayout: 'clipped'</code> is the default. Use <code>'padded'</code> to allocate
the virtual halo and fill it according to the operation's border policy.</p>
<p>To compose with luma.gl's <code>GPURasterTileHaloAssembler</code>, declare one unique <code>input.bandIds</code> entry
per <code>input.bandByteWidths</code> entry in the same order. Then pass <code>window.haloRequest</code> to
<code>assembler.plan()</code>. With band IDs omitted, use the window geometry directly. The source level
must share the grid's level-pixel domain and origin, and its selected bands must match the
declared sample and validity widths. The source's tiles can have different dimensions from the
planned cores.</p>
<p>The translated grids retain the affine basis, pixel interpretation and frozen CRS metadata.
The basis can be rotated, sheared or signed. At level zero, <code>levelZeroOrigin</code> is translated
from the supplied origin or <code>[0, 0]</code>. At an overview level the value is cleared for windows
that move the origin. Derive it using the source's explicit downsample if a later operation
requires it.</p>
<h3 id="byte-budget">Byte budget</h3>
<table>
<thead>
<tr>
<th>Charge</th>
<th>Footprint</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>input</code></td>
<td>Packed band values and declared validity over the clipped or padded input allocation.</td>
</tr>
<tr>
<td><code>output</code></td>
<td>Packed band values and declared validity over the owned core.</td>
</tr>
<tr>
<td><code>scratch</code></td>
<td>Fixed bytes per slot, plus declared rates per input cell, clipped input cell or core cell.</td>
</tr>
<tr>
<td><code>readback</code></td>
<td>Packed staging values and their own declared validity over the owned core.</td>
</tr>
<tr>
<td><code>sharedByteLength</code></td>
<td>Live bytes charged once across all slots.</td>
</tr>
</tbody>
</table>
<p>Each validity plane costs four bytes per cell. A numeric plane count can describe layouts
where only some bands carry separate validity. Declare full-window intermediates and
coexisting decoded copies as scratch. Include alignment and transfer padding in scratch or
shared bytes. <code>reservedByteLength</code> is <code>sharedByteLength</code> plus <code>reservedSlotByteLengths.totalByteLength</code>
times <code>concurrentSlots</code>, even if there are fewer windows. Each window reports its own exact
declared charges. Keep a slot reserved until all of its charged work and transfers release it.
The caller checks device binding limits and manages source-cache residency, transport and
submission.</p>
<p>On a 7 × 5 grid, a <code>[2, 1]</code> halo, one float32 band and one shared validity plane for input,
output and readback, and <code>scratch.bytesPerInputCell: 8</code>, a budget of 1,088 bytes across two
slots gives 3 × 2 cores and nine windows. Each slot reserves 544 bytes for up to 28 input
cells at 16 bytes each and six core cells at 16 bytes each.</p>
<p>Grid axes and halo radii must fit uint32, and each materialized input is limited to
4,294,967,295 cells. The byte budget and window count must fit JavaScript's safe-integer range.
The affine must have a finite nonzero determinant and yield finite window origins. Planning
throws if the requested slots cannot each accommodate a one-cell core under the conservative
reservation.</p>
<h2 id="choose-a-page">Choose a page</h2>
<table>
<thead>
<tr>
<th>Page</th>
<th>Use it for</th>
</tr>
</thead>
<tbody>
<tr>
<td><a href="/luma-contributors/docs/api/gpu-raster/operations-analysis">Analysis contributors</a></td>
<td>Zonal statistics, stretches, isolines, distance and cost surfaces, rasterization, change detection, and flow textures.</td>
</tr>
<tr>
<td><a href="/luma-contributors/docs/api/gpu-raster/raster-patches">Patch metrics and sieving</a></td>
<td>Per-patch area and perimeter, and small-patch removal over dense labels.</td>
</tr>
<tr>
<td><a href="/luma-contributors/docs/api/gpu-raster/expansion">Raster, terrain and geometry expansion</a></td>
<td>Continuous-surface preparation, reprojection, directed walking cost and bounded topology.</td>
</tr>
<tr>
<td><a href="/luma-contributors/docs/api/gpu-raster/fill-nodata">Fill nodata</a></td>
<td>Four-quadrant nodata filling.</td>
</tr>
<tr>
<td><a href="/luma-contributors/docs/api/gpu-raster/tile-reprojection">Tile reprojection</a></td>
<td>Explicit tile reprojection.</td>
</tr>
<tr>
<td><a href="/luma-contributors/docs/api/gpu-raster/fractional-zonal-distribution">Fractional zonal distribution</a> and <a href="/luma-contributors/docs/api/gpu-raster/fractional-categorical-statistics">categorical statistics</a></td>
<td>Weighted distributions and composition with observed support.</td>
</tr>
<tr>
<td><a href="/luma-contributors/docs/api/gpu-raster/focal-pairs">Focal pairs</a></td>
<td>Paired-valid covariance, correlation and local regression.</td>
</tr>
<tr>
<td><a href="/luma-contributors/docs/api/gpu-raster/label-surface-nets">Label surface nets</a></td>
<td>Shared triangle interfaces between labels in a 3D categorical lattice.</td>
</tr>
<tr>
<td><a href="/luma-contributors/docs/api/gpu-raster/raster-diffusion">Raster diffusion</a></td>
<td>Explicit or implicit diffusion of a persistent scalar field with optional sources and sinks.</td>
</tr>
<tr>
<td><a href="/luma-contributors/docs/api/gpu-raster/acoustic-wave-field">Acoustic wave propagation</a></td>
<td>Pressure and velocity on a planar sound-speed raster with optional receiver traces.</td>
</tr>
<tr>
<td><a href="/luma-contributors/docs/api/gpu-raster/physarum-network">Physarum transport network</a></td>
<td>Agents deposit and reinforce a shared trail raster across time steps.</td>
</tr>
<tr>
<td><a href="/luma-contributors/docs/api/gpu-raster/spectral-indices">Spectral indices</a></td>
<td>Calibrated NDWI, NBR, EVI and SAVI.</td>
</tr>
<tr>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing">Remote sensing</a></td>
<td>Remote-sensing contributors.</td>
</tr>
</tbody>
</table>
<h2 id="choose-a-task">Choose a task</h2>
<h3 id="raster-analysis-start-and-choose">Raster analysis: Start and choose</h3>
<ul>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/operations">Raster analysis operations</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/operations-analysis">GPURaster analysis contributors</a></p>
</li>
</ul>
<h3 id="raster-analysis-prepare-surfaces-and-geometry">Raster analysis: Prepare surfaces and geometry</h3>
<ul>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/expansion">Raster, terrain and geometry expansion</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/contrast-equalization">Raster contrast equalization</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/fill-nodata">Nodata filling</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/tile-reprojection">GPURasterTileReprojection</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/label-surface-nets">Label surface nets</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/expansion-lenses">Raster operation recordings</a></p>
</li>
</ul>
<h3 id="raster-analysis-summarize-zones-and-local-structure">Raster analysis: Summarize zones and local structure</h3>
<ul>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/fractional-zonal-distribution">GPURasterFractionalZonalDistribution</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/fractional-categorical-statistics">GPURasterFractionalCategoricalStatistics</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/focal-pairs">Focal cross-band statistics</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/raster-patches">Raster patch metrics and sieving</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#addrasterobjectclassificationrecipe">Raster object classification</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/isolines-tiles">GPUIsolines: seam-safe tiles and vector overlays</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/spectral-filter">Spectral raster filtering</a></p>
</li>
</ul>
<h3 id="raster-analysis-compare-spectra-and-embeddings">Raster analysis: Compare spectra and embeddings</h3>
<ul>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/spectral-indices">Calibrated spectral indices</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/raster-embedding-codecs">Embedding raster codecs</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/raster-embeddings">Embedding rasters</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing">Bounded remote-sensing contributors</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#gpurastercloudmask">Raster cloud masking</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/monocular-depth">Monocular depth</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/multiview-depth">Multiview depth</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/plane-sweep-depth">Calibrated plane-sweep depth</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/segment-anything">Promptable image segmentation</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/segment-anything-2">SAM 2.1 promptable image segmentation</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/segment-anything-2#gpuvideosegmentanything2">SAM 2.1 promptable video segmentation</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/segment-anything#gpuvideosegmentanything">Promptable video segmentation</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/segment-anything#addinstancesegmentationrecipe">Tiled instance segmentation</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/segment-anything#gputinyclipencoder">TinyCLIP text and image embeddings</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/segment-anything#addtinyclippromptextractionrecipe">Text-grounded instance extraction</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/image-feature-match">Sparse image feature matching</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/depth-odometry">Depth-assisted frame odometry</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/image-geometry">Monocular metric image geometry</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/image-dense-features">Dense image features</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/image-skyline">Image skyline detection</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/image-haze-fit">Depth-guided image dehazing</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/sky-segmentation">Sky segmentation and guided filtering</a></p>
</li>
</ul>
<h3 id="raster-analysis-compress-surfaces">Raster analysis: Compress surfaces</h3>
<ul>
<li><a href="#gpurasterblockcodec">Raster block compression</a></li>
<li><a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpurasterwavelettransform">Raster wavelet transform</a></li>
<li><a href="/luma-contributors/docs/api/gpu-raster/neural-field">Raster neural fields</a></li>
<li><a href="/luma-contributors/docs/api/gpu-raster/representation-error">Raster reconstruction error</a></li>
</ul>
<h3 id="raster-analysis-analyze-time-and-transport">Raster analysis: Analyze time and transport</h3>
<ul>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/raster-time-series">Raster time series</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/raster-change-monitoring">Raster change monitoring</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/raster-eof-analysis">Raster EOF analysis and lagged correlation</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/optical-flow">Raster optical flow</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/video-point-tracking">BootsTAPIR video point tracking</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/flow-map-and-particle-diagnostics">Flow-map and particle diagnostics</a></p>
</li>
</ul>
<h2 id="related-pages">Related pages</h2>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-raster">Raster analysis overview</a></li>
<li><a href="/luma-contributors/docs/api/gpu-terrain">GPU Terrain</a></li>
<li><a href="https://luma.gl/docs/api-reference/experimental/gpu-core">luma.gl GPU Core</a></li>
</ul>
<h2 id="gpurasterblockcodec"><code>GPURasterBlockCodec</code></h2>
<p>Import <code>GPURasterBlockCodec</code> from <code>@luma-contributors/analysis/raster-analysis</code>. Use
<code>getGPURasterBlockCodecLayout({width, height})</code> to size the caller-owned views. Add the codec with <code>mode: 'encode'</code> to the command graph to write <code>output.compressed</code> and
<code>output.maximumError</code>. Add one with <code>mode: 'decode'</code> to consume the compressed view and write
<code>output.values</code> and <code>output.validity</code>. Both modes can share a command graph with their default IDs.
Reuse the original width and height on decode, and retain the original affine, pixel interpretation,
and other grid metadata when attaching the decoded band. The codec consumes only dimensions and
keeps source row order. Per-frame updates change view contents, including the sentinel word. Mode,
dimensions, view layouts, and optional port presence are fixed at construction. Encode and decode
each use one dispatch with no scratch.</p>
<p>To use a finite raw sentinel, allocate a <code>GPUParameterBuffer</code> with format <code>'uint32'</code>, length
<code>GPU_RASTER_BLOCK_CODEC_PARAMETER_LENGTH</code>, and values from
<code>getGPURasterBlockCodecParameterValues({noDataValue})</code>. Pass its imported view as <code>parameters</code>. For
a band with a finite metadata sentinel, initialize the parameter from <code>band.noDataValue</code>. Update the
same buffer with the packer to change the sentinel on replay. With no parameter view, zero validity
and nonfinite samples still mark NoData. An omitted packer setting or a NaN sentinel disables
finite-sentinel matching.</p>
<h3 id="gpurasterblockcodecoperation"><code>GPURasterBlockCodecOperation</code></h3>
<p>For a <code>GPUGraph</code>, use <code>GPURasterBlockCodecOperation</code> with logical names in place of input and output
views. Encode publishes the named block words and per-block error, and optionally a named one-row
approximation flag. Decode consumes the same block value and publishes named values and validity.
Each port uses a single packed chunk. The graph declares the exact output lengths from the raster
dimensions.</p>
<h3 id="block-layout-and-sampling">Block layout and sampling</h3>
<p>The codec uses 16 bytes per 4×4 block. A full block occupies one quarter of its original 64 float32
value bytes before accounting for the separate error view. Edge blocks still use 16 bytes, so the
ratio depends on the raster dimensions. The two stored values are binary32 extrema in raster units,
and the explicit mode comes from a header bit. The variant uses its own storage layout and requires
ordinary GPU storage buffers. The endpoint and index organization is based on BC4. <a href="https://learn.microsoft.com/en-us/windows/win32/direct3d10/d3d10-graphics-programming-guide-resources-block-compression#bc4">Direct3D BC4 format reference</a></p>
<table>
<thead>
<tr>
<th>Word</th>
<th>Field</th>
</tr>
</thead>
<tbody>
<tr>
<td>0</td>
<td>Minimum valid input value as binary32 bits</td>
</tr>
<tr>
<td>1</td>
<td>Maximum valid input value as binary32 bits</td>
</tr>
<tr>
<td>2</td>
<td>Index bits 0–31</td>
</tr>
<tr>
<td>3</td>
<td>Index bits 32–47 in bits 0–15, six-level flag in bit 16, refinement selector in bits 17–18, and zero in bits 19–31</td>
</tr>
</tbody>
</table>
<p>Blocks and slots are stored in row-major order. Slot <code>s</code> uses index bits <code>3s</code> through <code>3s + 2</code>,
least significant bit first. Selector 0 uses the stored extrema. Selector 1 moves the lower
endpoint toward the upper endpoint by 1/32 of the span. Selector 2 moves the upper endpoint toward
the lower endpoint by the same fraction. Each move performs a binary32 blend of 1/8 of the span
followed by a 1/4 blend of that shift. Selector 3 is reserved. Each blend rounds the exact weighted
sum once to nearest-even binary32.</p>
<ul>
<li>Eight-level blocks use codes 0 and 1 for the effective low and high endpoints. Codes 2–7 are the
six interior levels at fractions 1/7 through 6/7.</li>
<li>Six-level blocks use codes 0 and 1 for the effective endpoints and codes 2–5 for the four interior
levels at fractions 1/5 through 4/5. Code 6 stores the exact source extremum displaced by the
trim. With selector 0 it duplicates the source minimum. The untrimmed endpoint retains the other
exact source extremum. Code 7 represents NoData.</li>
<li>Zero validity, nonfinite source values, and matches to the optional raw sentinel are NoData.
Signed zeros canonicalize to positive zero. Missing cells decode to quiet NaN bits <code>0x7fc00000</code>
and validity 0. All other cells decode with validity 1. An all-NoData block has both endpoint
words zero, all codes 7, and maximum error zero.</li>
<li>Edge padding uses code 0 in eight-level mode and code 7 in six-level mode. Padding never affects
the mode, extrema, or error. The caller keeps the original raster dimensions.</li>
<li>Each cell takes the code with the smallest exact absolute distance to the binary32 palette levels.
Exact ties go to the smaller code. The encoder chooses the candidate with the smallest maximum
exact distance across valid cells. Ties prefer the baseline, then the lower trim, then the upper
trim. The encoder rounds the published maximum error upward to binary32, so it bounds the error
for every valid cell in the block. If supplied, <code>output.status.approximation</code> is set to 1 on
each encode even when the block stream happens to be exact.</li>
<li>The integer arithmetic implements binary32 rounding, preserving subnormal values in storage and
keeping the result independent of shader float fusion and flushing. A shader that converts
returned bits to <code>f32</code> for subsequent calculations follows its device's float execution rules.
<a href="https://www.w3.org/TR/2026/CRD-WGSL-20261021/#floating-point-evaluation">WGSL floating-point evaluation</a></li>
</ul>
<p>For one in-bounds sample, include <code>RASTER_BLOCK_CODEC_SAMPLE_WGSL</code> in a compute kernel. The address
helper returns the block index and the cell's slot. Read the four words once and decode the
requested slot.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">let</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> address </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getRasterBlockCodecAddress</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(column, row, blockColumns);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">let</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> base </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> wordsOffset </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 4u</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> *</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> address</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">x;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">let</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> result </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> sampleRasterBlockCodec</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  vec4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">u32</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>(words[base], words[base </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 1u</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], words[base </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 2u</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], words[base </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 3u</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  address</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">y</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span></code></pre>
<p>The function returns <code>valueBits</code> and <code>validity</code>. The full decode route uses the same function.
Decode expects words from this codec with the matching dimensions. The format carries no grid
metadata or integrity check.</p>
<p>Use <a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpurasterblockcompressedstatistics"><code>GPURasterBlockCompressedStatistics</code></a>
for zonal and focal summaries or bilinear samples of an encoded raster.</p>
<p>The grid needs positive integer dimensions and at most 1,073,741,823 cells. The device can impose
lower storage-binding, allocation and dispatch limits. The input band must use identity calibration
(<code>scale = 1</code>, <code>offset = 0</code> if supplied). Views may contain trailing capacity, which remains
untouched. Read inputs and write outputs use distinct physical buffers within each operation. Output
binding ranges must be disjoint. One device storage binding must cover each view including its
aligned prefix. Use independent tiles for rasters that exceed a binding limit.</p>
<p>The <a href="/luma-contributors/docs/api/gpu-raster/representation-error#comparing-codec-size-and-error">reconstruction error lens</a>
compares block and neural tile codec payload sizes and reconstruction error on one synthetic
raster.</p>
<p>{/* lens:GPURasterBlockCodec */}</p>
<p>{/* parameters: GPURasterBlockCodec generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterblockcodec-parameters"><code>GPURasterBlockCodec</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterBlockCodec</code>.</p>
<ul>
<li>Packer: <code>getGPURasterBlockCodecParameterValues(settings?)</code>, writes <code>GPU_RASTER_BLOCK_CODEC_PARAMETER_LENGTH</code> (1) <code>uint32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterBlockCodecParameterValues</code>:</p>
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
<td><code>noDataValue</code> (optional)</td>
<td><code>number</code></td>
<td>A raw sentinel rounded to float32. Omit it or use NaN to filter only nonfinite values.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuanalysisawarecodecselection"><code>GPUAnalysisAwareCodecSelection</code></h2>
<p>Import <code>GPUAnalysisAwareCodecSelection</code> from <code>@luma-contributors/analysis/raster-analysis</code>. It
runs a caller-defined task on the source raster and the reconstructed candidates. The smallest
payload whose measured task error meets the inclusive tolerance wins. Candidate order breaks ties.</p>
<p>Supply the source grid and one identity-calibrated packed <code>float32</code> buffer band. Its values and
optional <code>uint32</code> validity each have exactly <code>width * height</code> rows. The grid affine must be finite
and invertible and passes through unchanged. An optional overview level is a nonnegative integer
and an optional level-zero origin has two finite coordinates. Use the validity mask for finite
NoData sentinels. Nonfinite samples are missing.</p>
<table>
<thead>
<tr>
<th>Candidate kind</th>
<th>Source of reconstruction</th>
<th>Payload bytes</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>'bc4'</code></td>
<td>Built-in BC4-style round trip</td>
<td>Full padded 4 × 4 blocks</td>
</tr>
<tr>
<td><code>'decoded'</code></td>
<td>Caller-supplied band from the same source frame and grid</td>
<td>Caller-supplied <code>encodedByteLength</code>, including required decoder data</td>
</tr>
<tr>
<td><code>'uncompressed'</code></td>
<td>Reuses the reference task result</td>
<td>Packed samples and any explicit validity mask</td>
</tr>
</tbody>
</table>
<p>For <code>'decoded'</code>, declare the round trip before the selector in the same graph and supply the
decoder's one-row <code>uint32</code> <code>status.complete</code>. Write it on each submission. The payload counts
exclude grid and container metadata. Use <code>'uncompressed'</code> when a raw fallback is acceptable.</p>
<p>The task adapter declares its result kind, fixed row count and upper command-node count. Its
<code>getCommandNodes</code> method receives the graph, a dedicated scratch ID prefix, the grid, the band,
declared read-only side inputs and the result destinations. Side inputs use packed, fixed-width
formats with four-byte-aligned offsets. The method runs with the captured task as its receiver.
Return nodes that respect band validity, preserve result row identity, and write the result
values, validity and <code>status.complete</code> on each submission, including incomplete downstream work.
Result destinations support storage writes and buffer copies. Set <code>task.copyRaster</code> when the
adapter copies from raster views and give caller-owned raster values and validity views
<code>Buffer.COPY_SRC</code>. The selector adds that usage to its BC4 decoded views in this mode.</p>
<table>
<thead>
<tr>
<th>Task kind</th>
<th>Error metric</th>
<th>Missing rows</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>'statistic'</code></td>
<td>Maximum absolute difference between float32 statistic values, in the task's units</td>
<td>Nonfinite values or zero validity are missing. A row present on only one side gives infinite error.</td>
</tr>
<tr>
<td><code>'classification'</code></td>
<td>Mismatched labels divided by the number of rows present in either result</td>
<td>Label <code>0xffffffff</code> or zero validity marks a missing row. A row present on only one side counts as a mismatch.</td>
</tr>
</tbody>
</table>
<p>Rows missing on both sides are excluded. Consult <code>table.withinTolerance</code> for the exact comparison
against the packed float32 tolerance. The displayed <code>table.error</code> is rounded to float32.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>table.encodedByteLength</code></td>
<td>Payload bytes for each candidate, in input order.</td>
</tr>
<tr>
<td><code>table.error</code></td>
<td>Rounded task error. An unscorable comparison has NaN error.</td>
</tr>
<tr>
<td><code>table.count</code>, <code>table.validity</code></td>
<td>Compared rows and score validity. Empty unions and incomplete task or codec results set both fields to zero.</td>
</tr>
<tr>
<td><code>table.withinTolerance</code></td>
<td>One when the candidate has a valid score within the packed tolerance.</td>
</tr>
<tr>
<td><code>selectedCandidateIndex</code></td>
<td>Candidate index or <code>0xffffffff</code> when no measured candidate passes.</td>
</tr>
<tr>
<td><code>status.complete</code></td>
<td>One when the tolerance is valid and every candidate was scored.</td>
</tr>
<tr>
<td><code>status.validity</code></td>
<td>One when a measured passing candidate was selected. A passing candidate can coexist with an incomplete table.</td>
</tr>
<tr>
<td><code>status.approximation</code></td>
<td>One when the selected candidate is lossy.</td>
</tr>
</tbody>
</table>
<p>All table columns are packed <code>uint32</code> except <code>table.error</code>, which is <code>float32</code>. Size each column
for at least <code>candidates.length</code> rows. The index and status views are one-row <code>uint32</code> buffers.
Each submission rewrites the reported rows and leaves any trailing capacity untouched. The selector
supports 1–16 candidates, up to 8,388,608 raster cells and up to 8,388,608 task rows. Device binding
and command-node limits also apply. Grid, candidate layout, payload sizes and adapter topology are
fixed. Raster content, task input values and tolerance may change between submissions. Results apply
to the supplied raster and task.</p>
<p>Selector-owned transient buffers prefer the <code>&#x3C;selector-id>-internal-</code> prefix and use the first
free numbered suffix when a preferred ID is occupied. Task adapters receive their dedicated
invocation IDs. Published reductions and adapters manage their own resource IDs. If one of those
declarations fails, use a fresh graph because earlier transients may already be reserved.</p>
<h3 id="score-a-tile-core">Score a tile core</h3>
<p>Set <code>task.core</code> to <code>{column, row, width, height}</code> to score a half-open rectangle in the supplied
grid. Use integer grid-local coordinates and extents. The core covers columns <code>[column, column + width)</code>
and rows <code>[row, row + height)</code> and must fit within the grid. An origin at <code>grid.width</code> or
<code>grid.height</code> requires zero extent on that axis.</p>
<p>Set <code>task.rowCount</code> to <code>grid.width * grid.height</code>. The adapter writes one result row per cell in
full-grid row-major order and publishes its completion certificate. The selector compares source
and candidate rows at the same core coordinates for direct BC4 and decoded candidates. Focal
windows still read the full supplied raster, including halo cells outside the core. Encoded byte
lengths still account for the full raster. Omit <code>task.core</code> to score every task row.</p>
<p>When all required completion certificates pass, <code>table.count</code> includes core rows present on either
side of the comparison. If the core has zero width or height, every candidate has NaN <code>table.error</code>
and zero <code>table.count</code>, <code>table.validity</code> and <code>table.withinTolerance</code>. The selected index is
<code>0xffffffff</code> and all three selection status words are zero.</p>
<p>The selector captures the entire core rectangle as part of the task row mapping. Changing the
origin or extent requires graph redeclaration. Tolerance remains a per-frame parameter.</p>
<h3 id="direct-bc4-focal-tasks">Direct BC4 focal tasks</h3>
<p>Set <code>task.compressedFocal</code> to <code>{radius: 1, statistic: 'minimum'}</code> or choose <code>'maximum'</code> to
score BC4 candidates directly from their encoded blocks. Set <code>task.kind</code> to <code>'statistic'</code> and
<code>task.rowCount</code> to <code>grid.width * grid.height</code>. The radius and statistic are fixed at graph
construction. The integer radius ranges from 0 to 8 pixels, for up to 289 cells per window.
Omitting <code>task.compressedFocal</code> selects the decode-then-evaluate route for BC4.</p>
<p>Write one result per grid cell in row-major order. The square window clips to the supplied grid's
outer boundary and skips cells with zero validity or nonfinite values. A missing center can have a
valid extremum when a neighbor participates. An empty window has zero validity.</p>
<p>Keep <code>task.getCommandNodes</code> for the dense source and any caller-supplied decoded candidates.
Evaluate the same statistic over the same windows, preserve the original binary32 extrema
including subnormals, and publish <code>result.status.complete</code> each submission. A dense GPU adapter
can preserve subnormal extrema by comparing ordered integer keys and writing the selected word.</p>
<p>Give each direct BC4 candidate its own packed one-row <code>uint32</code> <code>status.complete</code>. Publish it
before the selector reads it on each submission. Write 1 when the dense adapter would complete
on that candidate's decoded band and 0 otherwise. A fixed 1 works for an adapter guaranteed to
complete. This certificate is separate from the source task's completion word and also gates
scoring on the decode-then-evaluate route when supplied. A failed certificate yields NaN task
error and zero count, validity and <code>withinTolerance</code> for that candidate.</p>
<p>The selector passes the encoded words and per-block error evidence to
<a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpurasterblockcompressedstatistics"><code>GPURasterBlockCompressedStatistics</code></a>.
It scores the requested extremum and row validity against the dense task result using the same
exact tolerance comparison, candidate order and selection status as on the decode route.
The measured task error comes from comparing the task results. The direct route skips allocating
a decoded band and allocates all six full-grid focal summary views. It requires eight storage
buffer bindings per shader stage and is subject to the selector's cell, row, candidate,
storage and command-node limits above.</p>
<p>{/* lens:GPUAnalysisAwareCodecSelection */}</p>
<p>{/* parameters: GPUAnalysisAwareCodecSelection generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuanalysisawarecodecselection-parameters"><code>GPUAnalysisAwareCodecSelection</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUAnalysisAwareCodecSelection</code>.</p>
<ul>
<li>Packer: <code>getGPUAnalysisAwareCodecParameterValues({tolerance})</code>, writes <code>GPU_ANALYSIS_AWARE_CODEC_PARAMETER_LENGTH</code> (1) <code>float32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li>This consumer reads only <code>tolerance</code>; other settings in the shared layout are ignored.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUAnalysisAwareCodecParameterValues</code>:</p>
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
<td><code>tolerance</code></td>
<td><code>number</code></td>
<td>Inclusive finite nonnegative tolerance. Classification requires a packed value in <code>[0, 1]</code>.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="geographic-area-models">Geographic area models</h2>
<p>Whole-cell <code>GPURasterZonalStatistics</code> geographic outputs use the authalic-sphere latitude-strip
formula <code>R² |Δlongitude (sin(latitudeTop) - sin(latitudeBottom))|</code>, with
<code>R = 6371007.180918475</code> meters. <code>sum</code>, <code>mean</code>, and <code>sampleVariance</code> use those square-meter weights.
<code>weightSum</code> reports the total weight. <code>cellCount</code> reports the number of assigned cells.</p>
<p>Grid-derived fractional area uses WGS84 ellipsoidal meters per degree at the row center:
<code>|det(affine)| × (N cos(latitude) π/180) × (M π/180)</code>, where <code>N</code> and <code>M</code> are the prime-vertical
and meridional radii of curvature. A fully covered cell can therefore have a different area from
whole-cell zonal weighting. For a .001° square centered at 0° or 80°, fractional divided by
whole-cell area is approximately 0.995530 or 1.008584, respectively. Both formulas are preserved.
The seven-word geographic layout evaluates thin strips relative to the nearer pole at each row,
including rows near the pole opposite the grid origin. Explicit layout 1 needs at least four words;
explicit layout 2 needs at least seven. Omitting the version requires exactly seven words, and
padding never selects a layout.</p>
<p>Caller-supplied <code>cellAreas</code> instead define the full-cell area directly, in caller-declared area units
(use square meters when ground area is wanted); the fractional contributors multiply that supplied area by coverage without deriving it from the grid. Covered
and valid areas retain those units, and density/intensive integrals use input units times area.</p>
<h2 id="rasterization-composition">Rasterization composition</h2>
<p>To consume a possibly overflowing polygon rasterization on the same graph, pass its
<code>output.status.overflow</code> as <code>producerOverflow</code> to <code>GPURasterJoin</code> or
<code>GPURasterZonalStatistics</code>, and provide the new <code>output.status.incomplete</code> one-word uint32 view.
The guarded route reports 1 for a failed producer frame and suppresses every requested result
column: float columns become NaN and uint32 columns become <code>0xffffffff</code>. This includes counts-only
and per-point routes. Empty, complete input keeps ordinary empty-zone results and incomplete 0.
Both the results and incomplete flag reset on subsequent complete encodings. Existing callers
without <code>producerOverflow</code> keep their existing route; supplying the guard requires its new status
output so a suppressed per-point assignment cannot be mistaken for an ordinary unassigned point.</p>
<p>Polygon rasterization and join reject overlapping writable result ranges, including scalar status
words and distinct handles importing one physical buffer. Import each physical buffer once.
Aligned, disjoint outputs may share that handle when their dispatch bindings permit it; a join's
point-zone input to aggregation cannot share a physical buffer with its writable count columns.</p>`};export{e as default};