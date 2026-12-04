var e={slug:`api/gpu-raster/raster-patches`,title:`Raster patch metrics and sieving`,html:`<h1 id="raster-patch-metrics-and-sieving">Raster patch metrics and sieving</h1>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>.</p>
<p><code>GPURasterConnectedComponents</code> groups equal-class cells in a categorical raster. The package
<code>@luma.gl/graph/gpu-raster</code> also supplies a binary-foreground producer of the same name and
<code>GPURasterDenseComponents</code>, which converts its sparse labels to dense patch IDs.
<code>GPURasterPatchMetrics</code> and <code>GPURasterSieve</code> read dense labels (<code>0</code> is background) and take the same optional
<code>mask</code> (an input row filter: zero turns the pixel into background), <code>converged</code>, <code>componentCount</code>,
and <code>overflow</code> guards, the last three as in <code>GPURasterRegionMeasurements</code>.</p>
<ul>
<li><code>GPURasterPatchMetrics</code> writes per-patch columns, where row <code>r</code> is label <code>r + 1</code>: <code>pixelCounts</code>,
<code>areas</code>, <code>perimeterFaceCounts</code>, <code>perimeters</code> (length in CRS units through <code>grid.affine</code>), and the
inclusive bounding box <code>minColumns</code>, <code>minRows</code>, <code>maxColumns</code>, <code>maxRows</code>. Faces on the raster
edge count as perimeter unless <code>countRasterBorder</code> is <code>false</code>. <code>cellSizeMode: 'geographic'</code> (degrees)
or <code>'web-mercator'</code> (EPSG:3857 meters) turns <code>areas</code> and <code>perimeters</code> into WGS84 ground square
meters and meters, with the scale taken at each row center (axis-aligned grids only; the
default <code>'uniform'</code> keeps CRS units). The optional <code>parameters</code> view (layout of
<code>getGPURasterPatchMetricsParameterValues</code>, shared with fractional coverage) supplies affine
steps and area in every mode, plus row latitude in ground modes; without it the initial affine
stays fixed. It
also repeats the pixel count and area so shape ratios (FRAGSTATS patch metrics, GRASS
<code>r.object.geometry</code>) need one node set. Counts, extents and perimeter faces are integer atomics, so
they are exact. The ground sums are 64-bit fixed-point atomics, deterministic and independent of
pixel order, but <strong>not exact</strong>: each row's weight is rounded to a multiple of 2^-26 of the largest
scale the model can reach (equator for x, pole for y), a relative error of at most 2^-27 over the
row's weight, about 1e-7 at 60 degrees latitude and about 1e-5 at 89.95 degrees. A perimeter face
along a parallel is counted at its pixel's row center, so it differs from the geodesic length by a
second-order term (below 1e-4 for one-degree cells).</li>
<li><code>GPURasterSieve</code> (GDAL <code>gdal_sieve</code>, GRASS <code>r.reclass.area</code>) removes patches smaller than
<code>minimumPixels</code>. <code>mode: 'remove'</code> (default) turns them into background. <code>mode: 'merge'</code> gives each
small patch the label of its largest neighbor that is not small (lowest label on ties; <code>connectivity</code>
4 or 8) and removes it when it has none, where <code>gdal_sieve</code> leaves it unaltered. Background (label 0)
is never a merge target, as <code>gdal_sieve</code> never merges into masked pixels. <code>minimumPixels</code> is per-frame, written with
<code>getGPURasterSieveParameterValues</code> into <code>parameters</code>. Outputs are <code>labels</code>, optional <code>patchTargets</code>
(final label per patch) and <code>sievedCount</code>. Merging is a single pass. A clump labeling never has
touching labels, so <code>'merge'</code> is meant for segmentation label rasters.</li>
</ul>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterMetadata} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-raster'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterPatchMetrics, GPURasterSieve, getGPURasterSieveParameterValues} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> rasterMetadata</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Dense labels and mask cover the grid; the three status inputs each have one row.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> denseLabels</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> mask</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> converged</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> componentCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> overflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Per-patch columns have capacity 256. sievedLabels covers the grid; sievedCount is scalar.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> pixelCounts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> minColumns</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> minRows</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> maxColumns</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> maxRows</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sievedLabels</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sievedCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> areas</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> perimeters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sieveParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'sieve-settings'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPURasterSieveParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({minimumPixels: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">})</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterPatchMetrics</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  grid: rasterMetadata, labels: denseLabels, mask,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  status: {converged, componentCount, overflow}, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// the labeling passes' status scalars</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {pixelCounts, areas, perimeters, minColumns, minRows, maxColumns, maxRows}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterSieve</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  grid: rasterMetadata, labels: denseLabels, mask, patchCapacity: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">256</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  status: {converged, componentCount, overflow},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters: sieveParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  mode: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'merge'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, connectivity: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, output: {labels: sievedLabels, sievedCount}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Between encodings; destroy the compiled graph before sieveParameters.destroy().</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">sieveParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPURasterSieveParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({minimumPixels: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">16</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<h2 id="handoff-to-landscape-metrics">Handoff to landscape metrics</h2>
<p>Pass the complete <code>GPURasterPatchLabels</code> port as <code>denseLabels</code> to the landscape adapter.
Raster labels use zero for background and IDs <code>1..N</code>; the legacy <code>patches</code> prop instead uses
zero-based patch rows, so passing the raw raster labels under that name changes membership.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterPatchLabels} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {addLandscapeMetricsRecipe} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Three unit cells, labels [0,1,1], no mask, converged [1], overflow [0], componentCount [1].</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> patchLabels</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterPatchLabels</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// One row, class [0], for dense label 1.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> patchClasses</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> patchMetrics</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x4'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">addLandscapeMetricsRecipe</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  width: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, height: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, cellSize: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], classCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, connectivity: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  denseLabels: patchLabels, patchClasses, output: {patchMetrics}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span></code></pre>
<p><code>patchLabels</code> includes <code>grid</code>, <code>labels</code>, optional <code>mask</code>, and
<code>status: {converged, overflow, componentCount}</code> from the producer. Carry all available guards:
<code>converged = 0</code> or <code>overflow != 0</code> suppresses downstream metrics; <code>componentCount</code> bounds accepted
IDs. The complete fixture <code>[0,1,1]</code> yields area <strong>2</strong> in <code>patchMetrics</code> row 0, first component,
because the background cell contributes nothing. With unit cells and the default boundary count,
the row is <code>[2,6,2,2]</code> (area, perimeter, cell count, directed like-adjacent sides).
See <a href="/luma-contributors/docs/api/gpu-spatial-analysis/landscape-ecology">landscape metrics and proximity</a>.</p>
<h4 id="gpurasterconnectedcomponents"><code>GPURasterConnectedComponents</code></h4>
<p>Call <code>graph.add(new GPURasterConnectedComponents({grid, input, output}))</code>. Set <code>connectivity</code> to 4
for shared edges (default) or 8 to include shared corners. The packed class band follows the
grid's row-major order and keeps native <code>uint32</code> or <code>sint32</code> identity, including zero, signed
extremes and integers above float32's exact range. Zero input validity, raw nodata and the
reserved unsigned category <code>0xffffffff</code> exclude cells. The optional <code>foregroundClasses</code> view
accepts up to 64 values in the input band's native format. An empty allowlist selects no cells.
This matches SciPy <code>ndimage.label</code> with a cross or full 3 × 3 neighborhood applied to each
eligible class independently. First-cell order is row-major.</p>
<p><code>output.labels</code> and <code>output.validity</code> each hold one word per cell. With <code>labelMode: 'minimum-cell'</code>
(default), the label is the component's smallest linear cell index. With <code>labelMode: 'dense'</code>,
the label is the zero-based rank in increasing first-cell order. Excluded cells receive
<code>GPU_RASTER_COMPONENT_NO_LABEL</code> (0xffffffff) and validity zero. To pass a converged dense
result to a patch consumer, add one to valid labels and use zero for excluded cells.</p>
<p>Each component table column has the same caller-owned capacity, from zero through the number
of grid cells. <code>ids</code> holds the first cell and <code>classValues</code> holds the native integer class.
<code>cellCount</code> and the inclusive minimum and maximum row and column describe the full component.
<code>touchesRasterEdge</code> is one when any member lies on an outer grid edge. The grid affine places
the cells in the caller's coordinate system. Use disjoint output byte ranges and keep outputs
separate from input buffers. Views bound together as writable need disjoint aligned binding
ranges, and views bound read-only and writable in the same dispatch need separate buffers.
In particular, <code>output.validity</code> and <code>output.components.status.requiredCount</code> need separate
buffers for dense compaction.</p>
<p>Supply both <code>valueBand</code> and <code>output.components.values</code> for statistics over a packed float32
band on the same grid. <code>validCount</code> counts finite calibrated samples that pass the value band's
validity and raw nodata tests. The sum uses a fixed-order float32 reduction and the mean divides
it by <code>validCount</code>. A component with no value samples has sum zero and mean NaN. Missing
value samples leave component geometry and population intact.</p>
<p>For per-frame nodata or calibration, pack a five-word uint32 view with
<code>getGPURasterConnectedComponentsParameterValues</code> and upload it with a uint32
<code>GPUParameterBuffer</code>. Set <code>classFormat</code> to the categorical band's format. Set
<code>classNoDataValue</code> and <code>valueNoDataValue</code> to enable their raw nodata comparisons.
<code>valueScale</code> and <code>valueOffset</code> default to one and zero. The packed settings override
both bands' nodata and the value band's calibration. With the view omitted, the
contributor uses the band metadata captured at construction.</p>
<p>All eight <code>output.components.status</code> fields are one-row uint32 views. On convergence,
<code>componentCount</code> and <code>requiredCount</code> report the exact total, <code>count</code> is the number of rows
written, and <code>overflow</code> indicates that capacity dropped rows. Read the first <code>count</code> rows.
Overflow preserves every eligible raster label, including dense ranks beyond the retained
table. <code>complete</code> is one when the labelling converged and the full table fit.</p>
<p><code>maximumIterations</code> accepts 1–1024 rounds and defaults to 32. <code>iterationCount</code> includes the
first no-change round when one fits the budget. On exhaustion, <code>converged</code> is zero and
<code>iterationLimitReached</code> is one. The flattened partial partition can split true components.
Compact counts, overflow and dense ranks describe that partial partition. <code>componentCount</code>
holds <code>GPU_RASTER_COMPONENT_COUNT_UNAVAILABLE</code> (0xffffffff) until convergence. GPU scheduling
can affect iteration counts and partial partitions. Converged labels and table order are
deterministic.</p>
<p>The grid limit is 1,073,741,823 cells for uint32 adjacency indexing. Device storage and
dispatch limits also apply. The largest scratch binding holds up to two neighbor slots per
cell for 4-connectivity or four for 8-connectivity. Nonzero value scales must pack as normal
float32 values. Extreme magnitudes can overflow intermediate sums and give backend-dependent
results. A stored non-finite sum produces a NaN mean even when the mathematical mean fits
in float32.</p>
<p>The contributor builds equal-class adjacency for the published luma.gl weak-component
solver. Published <code>GPURasterDenseComponents</code> supplies the root scan and internal one-based
patch IDs. <code>GPURasterPatchMetrics</code> supplies integer population and bounds, and its patch-run
segmentation also supplies the optional value count. The analysis core's stable sorted
segmented reduction computes value sums.</p>
<p>{/* lens:GPURasterConnectedComponents */}</p>
<p>{/* parameters: GPURasterConnectedComponents generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpurasterconnectedcomponents-parameters"><code>GPURasterConnectedComponents</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterConnectedComponents</code>.</p>
<ul>
<li>Packer: <code>getGPURasterConnectedComponentsParameterValues(parameters)</code>, writes <code>GPU_RASTER_CONNECTED_COMPONENTS_PARAMETER_LENGTH</code> (5) <code>uint32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterConnectedComponentsParameterValues</code>:</p>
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
<td><code>classFormat</code></td>
<td><code>GPURasterComponentClassFormat</code></td>
<td>Must match the categorical input band when the packed words are used.</td>
</tr>
<tr>
<td><code>classNoDataValue</code> (optional)</td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>valueNoDataValue</code> (optional)</td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>valueScale</code> (optional)</td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>valueOffset</code> (optional)</td>
<td><code>number</code></td>
<td>-</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="gpurasteroccupancyfrontiers"><code>GPURasterOccupancyFrontiers</code></h4>
<p>Call <code>graph.add(new GPURasterOccupancyFrontiers({grid, input, connectivity, output}))</code> to label
observed free cells that touch unknown space. Supply a buffer-backed packed <code>uint32</code> occupancy
band with identity scale and offset. The reserved <code>GPU_RASTER_OCCUPANCY_UNKNOWN</code> word (<code>0xffffffff</code>),
the effective native nodata word, and a zero <code>input.validity</code> flag each mark a cell as unknown.
Among observed cells, <code>GPU_RASTER_OCCUPANCY_FREE</code> (<code>0</code>) means free and every other word means
occupied. A packed <code>sint32</code> log-odds band uses negative values for free cells, zero or
positive values for occupied cells, and zero <code>input.validity</code> for unknown cells. Bind any
contiguous XY slice of <code>GPUVolumeOccupancyFusion</code> log odds and validity directly, using
the slice dimensions and a view offset at its first cell. For signed bands, omit <code>parameters</code>
and native nodata. Use <code>4</code> for edge adjacency or <code>8</code> to include corners. The same rule detects unknown
neighbors and joins frontier cells. A map edge alone creates no frontier.</p>
<p>Allocate one packed <code>uint32</code> word per cell for <code>output.labels</code> and <code>output.validity</code>. A frontier
cell has validity one and the smallest zero-based row-major index in its region as the label.
The input lattice determines row order, including on a negative or sheared affine. Other cells
have validity zero and label <code>GPU_RASTER_COMPONENT_NO_LABEL</code>.</p>
<p>The three packed <code>uint32</code> table columns share a caller-owned capacity from zero through the grid
cell count. <code>output.frontiers.ids</code> holds the representative indices in ascending order, <code>cellCount</code>
holds region sizes, and <code>sourceIds</code> holds the optional per-cell input ID at each representative.
Omit <code>sourceIds</code> on input to publish the representative indices as source IDs. Caller IDs are
opaque and may repeat. Read only the table prefix <code>[0, status.count)</code>.</p>
<p>Each <code>output.frontiers.status</code> view holds one <code>uint32</code>. <code>requiredCount</code> counts rows before truncation
and <code>overflow</code> flags capacity loss. Truncation drops the largest representative indices and the
raster outputs still cover every frontier cell. <code>maximumIterations</code> accepts 1–1024 rounds and
defaults to 32. <code>iterationCount</code> includes the first no-change round when the budget allows. On
exhaustion, <code>converged</code> is zero, <code>iterationLimitReached</code> is one and <code>componentCount</code> is
<code>GPU_RASTER_COMPONENT_COUNT_UNAVAILABLE</code>. Labels and table rows then describe a partial partition
that can split true regions. The frontier mask stays exact. GPU scheduling can affect iteration
counts and partial partitions. After convergence, <code>componentCount</code> is exact even when the table
overflows. <code>complete</code> is one when the partition converged and the full table fit.</p>
<p>For categorical occupancy, supply a packed two-word <code>uint32</code> <code>parameters</code> view to change native
nodata between submissions. Upload <code>getGPURasterOccupancyFrontiersParameterValues(noDataValue)</code>
before encoding. The words
are <code>[flags, nativeNodata]</code>, with bit zero indicating that the comparison is enabled. Omit the
packer argument to disable native nodata. The settings override <code>input.noDataValue</code>. With the
view omitted, the band supplies its construction default. The reserved unknown word and any
validity mask apply with or without those parameters.</p>
<p>The grid, connectivity, iteration budget, view shapes and optional ports are fixed at
construction. Occupancy words, validity flags, source IDs and packed settings can change between
submissions. Use distinct input and output buffers and nonoverlapping output destinations.
Separate buffers for each output column and status word satisfy the delegated binding constraints.
The grid is limited to 1,073,741,823 cells for uint32 adjacency indexing, subject to device storage
and dispatch limits. The classifier delegates grouping and table compaction to
<a href="#gpurasterconnectedcomponents"><code>GPURasterConnectedComponents</code></a> and shares its device preflight.
Results stay resident in the caller's GPU views.</p>
<h5 id="score-frontier-representatives-by-information-gain">Score frontier representatives by information gain</h5>
<p>Supply both <code>informationGain</code> and <code>output.informationGain</code>. The raster-analysis entry point
exports <code>GPURasterFrontierInformationGainOptions</code> and <code>GPURasterFrontierInformationGainOutput</code>
for these ports. Bind <code>informationGain.rayOffsets</code> as a packed <code>sint32x2</code> view with one
<code>[columnOffset, rowOffset]</code> endpoint per row. All retained representatives share these offsets.
Each ray goes from the center of the representative cell to the center of the offset cell.
Offsets follow raster order, including on negative or sheared affines. At an exact corner
crossing, both axes advance and the ray skips cells touched only at that corner. Rays exclude
the origin, include the endpoint if reached, and stop at the first occupied cell or at the
raster boundary. A zero offset visits no cells.</p>
<p>With <code>sensorRule: 'first-unknown'</code>, each ray counts its first unknown cell and stops. With
<code>sensorRule: 'through-unknown'</code>, it continues through unknown cells. Each visible unknown cell
counts once per representative, even when several rays visit it. Scoring uses the same
occupancy, validity and native nodata rules as extraction.</p>
<p>Supply 1–256 rays and a <code>maximumRayOffset</code> from 1 to 64 raster cells per axis. Each ray takes
at most twice <code>maximumRayOffset</code> cell crossings. The compiled graph fixes the ray count,
offset bound and sensor rule. Upload changed offset values between submissions. The scorer
skips any ray with either component outside the configured bound and counts that ray once per
submission in <code>output.informationGain.status.invalidCount</code>.</p>
<p>Give the packed <code>uint32</code> <code>output.informationGain.visibleUnknownCellCount</code> the same capacity as
<code>output.frontiers.ids</code>. The scorer writes the live prefix of <code>output.frontiers.status.count</code>
rows in compact table order and leaves the tail untouched. Bind one <code>uint32</code> each for
<code>output.informationGain.bestRepresentative</code>, <code>output.informationGain.status.complete</code> and
<code>output.informationGain.status.invalidCount</code>. Use separate buffers for these destinations and
for the score column to satisfy the scoring binding constraints. The highest score wins,
including when every score is zero. Ties select the smallest row-major representative index.
An empty table publishes <code>0xffffffff</code> as the winner.</p>
<p>Scoring <code>status.complete</code> is one when the partition converged, the full table fit, and every
supplied ray was in bounds. When it is zero, the scores and winner describe the retained
rows and in-bounds rays and can be provisional.</p>
<p>Scoring caps table capacity at 67,108,863 rows, subject to the grid size and device storage
and dispatch limits. With a positive capacity, it adds one <code>uint32</code> scratch word per grid
cell, one per table slot and reduction scratch. Scoring uses up to 3,072 bytes of workgroup
storage per pass. At zero capacity it checks ray bounds and writes the scalar outputs.
Results stay in the caller's GPU views.</p>
<p>{/* lens:GPURasterOccupancyFrontiers */}</p>
<p>{/* parameters: GPURasterOccupancyFrontiers generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpurasteroccupancyfrontiers-parameters"><code>GPURasterOccupancyFrontiers</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterOccupancyFrontiers</code>.</p>
<ul>
<li>Packer: <code>getGPURasterOccupancyFrontiersParameterValues(noDataValue?)</code>, writes <code>GPU_RASTER_OCCUPANCY_FRONTIERS_PARAMETER_LENGTH</code> (2) <code>uint32</code> values.
<ul>
<li><code>noDataValue</code> (<code>number</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h4 id="gputileseamreconciliation"><code>GPUTileSeamReconciliation</code></h4>
<p>Use <code>GPUTileSeamReconciliation</code> to join tile-local raster labels across seams. Provide one global
<code>grid</code> and 1–256 disjoint, halo-free tile cores. Each <code>tiles[i].pixelBounds</code> is
<code>[minimumColumn, minimumRow, maximumColumn, maximumRow]</code> in the grid's integer lattice.
The maxima are exclusive. Pass packed <code>uint32</code> labels and packed <code>uint32</code> or <code>sint32</code> classes,
with one class format across all tiles. Both bands use identity calibration and follow the
input affine's row order. Gaps remain uncovered.</p>
<p>Within a tile, the default <code>localRegionKey: 'label-and-class'</code> groups cells by valid label and
native class. Use <code>localRegionKey: 'label'</code> when each tile label already identifies one connected
region that can contain several classes. Local IDs can be zero and can repeat on different tiles.
Each band's validity and nodata exclude cells. The unsigned value <code>0xffffffff</code> is always excluded.
A signed class of <code>-1</code> is eligible unless explicitly excluded. Set label nodata to zero when a
label producer uses zero for background.</p>
<p>The solver checks equal-class contacts across actual tile borders. <code>connectivity: 4</code> (default)
uses shared edges. <code>connectivity: 8</code> also includes shifted side diagonals and corner-only contacts.
Omitting <code>tiles[].seamEvidence</code> everywhere uses the equal-class rule alone. To gate joins, supply
one packed <code>uint32</code> evidence word per cell in core row order, with one common mode on every tile.
In <code>neighbor-mask</code> mode, the source cell's <code>GPU_TILE_SEAM_NEIGHBOR_BITS.east</code>, <code>.south</code>,
<code>.southeast</code> or <code>.southwest</code> bit approves the corresponding neighbour. Diagonal bits apply in
eight-neighbour mode and are stored on the upper endpoint. In <code>watershed-equivalence</code> mode, two
matching global basin keys approve a pair. Key zero is valid and <code>0xffffffff</code> carries no evidence.
Evidence contents can change between submissions. The mode and <code>localRegionKey</code> are fixed at
construction.</p>
<p>Each seam round reads a fixed parent snapshot before updating the forest. A deeper parent chain
can require an extra round to certify convergence. A converged solve agrees with untiled
<a href="#gpurasterconnectedcomponents"><code>GPURasterConnectedComponents</code></a> in minimum-cell mode when the
supplied local components use the same class, connectivity and eligibility rules and the seam
policy admits the matching contacts. For segmentation labels, supply evidence that identifies the
same instance across each border pair. Tiled cleanup uses these evidence ports in
<a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gputiledsegmentationtopologycleanup"><code>GPUTiledSegmentationTopologyCleanup</code></a>.</p>
<p>Pass distinct caller-owned packed <code>uint32</code> views in <code>output.tiles[i].labels</code> and
<code>output.tiles[i].validity</code> for every cell in the corresponding input core. Output views must
be disjoint from input views. A retained cell's label is the smallest <code>row * grid.width + column</code>
of its published region. Excluded cells receive <code>GPU_TILE_SEAM_NO_LABEL</code> (<code>0xffffffff</code>) and validity
zero. On exhaustion, the published groups contain whole local regions connected by the joins
committed so far. With no geometric seam pairs, the operator publishes local minimum-cell IDs
with zero solve rounds.</p>
<p>All five views in <code>output.status</code> hold one packed <code>uint32</code> value.</p>
<table>
<thead>
<tr>
<th>Status view</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>iterationCount</code></td>
<td>Number of executed solver rounds, including a round that observes convergence.</td>
</tr>
<tr>
<td><code>converged</code></td>
<td>One when the solver reached a fixed point.</td>
</tr>
<tr>
<td><code>iterationLimitReached</code></td>
<td>One when the budget ran out before convergence was confirmed.</td>
</tr>
<tr>
<td><code>inputIncomplete</code></td>
<td>One when any supplied <code>tiles[i].inputComplete</code> value is zero.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>One when the solve converged and all supplied input certificates report completion.</td>
</tr>
</tbody>
</table>
<p>An omitted certificate leaves that tile's prior computation under the caller's contract.
<code>maximumIterations</code> accepts 1–1024 and defaults to 32, subject to the graph command limit.
The grid has at most 4,294,967,295 cells. Covered cells and geometric seam candidates are
each limited to 2,147,483,648 by sorting and uint32 addressability. Device limits also apply.
For a 128 MiB storage binding, a four-byte cell plane holds at most 33,554,432 cells and the
eight-byte candidate-pair plane holds at most 16,777,216 candidates, including filtered pairs.
These binding sizes are individual ceilings and total temporary memory depends on the scene.</p>
<p>Grid, tile bounds, connectivity, round budget, port shapes and band metadata are fixed at
construction. The contents of input views may change between submissions. To change nodata,
pack a tile's optional <code>parameters</code> view with <code>getGPUTileSeamReconciliationParameterValues</code>.
The <code>GPU_TILE_SEAM_PARAMETER_LENGTH</code> (3) words are flags, label nodata and native class nodata
bits. Flag bits 1 and 2 enable the corresponding comparisons. The view overrides both bands'
metadata nodata values. Omitting a setting in the packer disables that comparison. The reserved
unsigned value and validity masks apply in either route.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterMetadata} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-raster'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUTileSeamReconciliation,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUTileSeamReconciliationOutput,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUTileSeamReconciliationTile</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> tiles</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> readonly</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTileSeamReconciliationTile</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTileSeamReconciliationOutput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTileSeamReconciliation</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({grid, tiles, connectivity: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, output}));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> compiled</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">compile</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span></code></pre>
<p>{/* lens:GPUTileSeamReconciliation */}</p>
<p>{/* parameters: GPUTileSeamReconciliation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gputileseamreconciliation-parameters"><code>GPUTileSeamReconciliation</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUTileSeamReconciliation</code>.</p>
<ul>
<li>Packer: <code>getGPUTileSeamReconciliationParameterValues(parameters)</code>, writes the <code>uint32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTileSeamReconciliationParameterValues</code>:</p>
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
<td><code>classFormat</code></td>
<td><code>'uint32' | 'sint32'</code></td>
<td>-</td>
</tr>
<tr>
<td><code>labelNoDataValue</code> (optional)</td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>classNoDataValue</code> (optional)</td>
<td><code>number</code></td>
<td>-</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="gpurasterwatershedseamevidence"><code>GPURasterWatershedSeamEvidence</code></h4>
<p>Add <code>GPURasterWatershedSeamEvidence</code> after <a href="/luma-contributors/docs/api/gpu-raster/expansion#watershed-methods">marked raster watershed segmentation</a>
for each halo-free tile core. Use the watershed's <code>output.labels</code> and <code>output.status.converged</code> as
<code>labels</code> and <code>inputComplete</code>. Supply the same global identity for a shared marker wherever it
appears across tiles. The adapter preserves the original tile labels.</p>
<p>Each table row applies to every occurrence of its local label in the tile, including disconnected
markers. Before flooding, assign distinct local labels to markers that need different evidence.
For example, label a known marker and an unknown marker separately and omit the unknown marker's
mapping.</p>
<p>Pass the original labels as the tile's label-band values and <code>output.validity</code> as that band's
validity. Set <code>seamEvidence: {kind: 'watershed-equivalence', values: output.keys}</code> and
<code>inputComplete: output.status.complete</code> on each tile. <a href="#gputileseamreconciliation">The reconciler</a>
still checks equal classes and actual border adjacency. Its default local identity groups cells
by label and class within each tile.</p>
<p>As an example, two adjacent cells with local label <code>7</code> and keys <code>101</code> and <code>202</code> supply no evidence
for a join. Cells with different local labels and key <code>0</code> on both sides supply equivalence
evidence. A resolved cell with a missing key retains its local basin membership.</p>
<h5 id="gpurasterwatershedseamevidence-parameters"><code>GPURasterWatershedSeamEvidence</code> parameters</h5>
<p>Import <code>GPURasterWatershedSeamEvidence</code> from <code>@luma-contributors/analysis/raster-analysis</code>.
All ports are packed <code>uint32</code> views on the target WebGPU graph.</p>
<table>
<thead>
<tr>
<th>Port</th>
<th>Shape and meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>labels</code></td>
<td>One watershed label per cell in tile-core row order. Local labels <code>0</code>, <code>0xfffffffe</code> and <code>0xffffffff</code> are excluded.</td>
</tr>
<tr>
<td><code>inputComplete</code></td>
<td>One watershed convergence word. The value <code>1</code> certifies convergence.</td>
</tr>
<tr>
<td><code>markerLabels</code></td>
<td>Strictly increasing, unique local labels in <code>[1, 0xfffffffd]</code>. An empty table is allowed.</td>
</tr>
<tr>
<td><code>globalMarkerIds</code></td>
<td>One global ID per <code>markerLabels</code> row. Use <code>0xffffffff</code> for unknown IDs or omit their rows. ID zero is valid.</td>
</tr>
<tr>
<td><code>output.keys</code></td>
<td>One global key per cell, or <code>0xffffffff</code> when evidence is unavailable.</td>
</tr>
<tr>
<td><code>output.validity</code></td>
<td>One flag per cell. A resolved local label has validity <code>1</code> regardless of key availability.</td>
</tr>
<tr>
<td><code>output.status.complete</code></td>
<td>One word. The value <code>1</code> certifies both input convergence and a well-formed marker table.</td>
</tr>
</tbody>
</table>
<p>The certificate covers the mapping under the supplied identities. Fixed markers that remain
resolved when the watershed exhausts its budget can still publish keys with <code>complete = 0</code>. A
duplicate, descending or reserved table label clears the certificate and suppresses every key in
that tile while retaining resolved local validity.</p>
<p>View lengths and layouts are fixed at construction. Contents can change between submissions.
The tile contains 1 to 4,294,967,295 cells and the table has at most 4,294,967,293 rows, subject to
WebGPU storage and dispatch limits. Each bound empty table view needs backing storage for one
<code>uint32</code> word. Outputs use separate buffers from inputs and disjoint logical byte ranges.
<code>keys</code> and <code>validity</code> also need disjoint aligned binding ranges. The status may share a buffer
with either output at a separate logical byte range.</p>
<p>The contributor uses one four-byte graph scratch word and no CPU readback. Its largest pass
binds six storage buffers. It declares four dispatches with a nonempty table and three with an
empty table, fusing binary search with key and validity publication.</p>
<p>{/* lens:GPURasterWatershedSeamEvidence */}</p>
<h4 id="gpurasterpatchmetrics"><code>GPURasterPatchMetrics</code></h4>
<p>Measures pixel count, area and perimeter of each labelled patch of the burn mask.</p>
<p>Pass <code>parameters</code> packed by <code>getGPURasterPatchMetricsParameterValues(grid)</code> to update the affine
between encodings. The eight-word layout matches fractional coverage. Uniform mode reads the
absolute determinant for area and both affine axis lengths for perimeter, including rotated and
sheared cells. Ground modes also read each row's latitude; they require axis-aligned grids on every
encoding. Their fixed-point weights and perimeter normalization follow the new resolution.
The ten-word layout from
<code>getGPURasterFractionalCoverageParameterValues(absoluteGrid, {localOrigin})</code> is also accepted:
word 7 stays ignored legacy padding, word 8 is <code>2</code>, and word 9 restores absolute Y for ground
areas/perimeters. Subtract the same local origin in binary64 before uploading polygon vertices;
reuse those ten words for clipping and area consumers, as in the
<a href="/luma-contributors/docs/api/gpu-raster/expansion#geometry-and-coverage">shared-frame example</a>. Legacy padded packets retain their
absolute origin in word 1; nonzero padding never shifts their row latitude.
Dimensions, pixel interpretation and <code>cellSizeMode</code> stay fixed. Without <code>parameters</code>, the initial
affine remains fixed for compatibility.
The packer requires a nonsingular packed affine and a physical area determinant that remains
finite and nonzero after float32 rounding. It validates before writing any target word. A legacy
write into a reused target of at least ten words clears words 8 and 9, deactivating a previous
version-2 absolute-Y extension. The parameter-driven path requires a nonsingular affine representable in float32.
Fixed-affine pixel counts do not depend on that packing, so an underflowing determinant does
not prevent counting patches.</p>
<p><a href="/luma-contributors/fn/patch-metrics">View Patch metrics (result)</a></p>
<p>{/* parameters: GPURasterPatchMetrics generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpurasterpatchmetrics-parameters"><code>GPURasterPatchMetrics</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterPatchMetrics</code>.</p>
<ul>
<li>Packer: <code>getGPURasterPatchMetricsParameterValues(grid)</code>, writes <code>GPU_RASTER_PATCH_METRICS_PARAMETER_LENGTH</code> (8) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): Raster grid whose affine will be measured. The physical determinant is rounded from the declared affine, separately from packed-axis coordinate metadata. It must be finite and nonzero in float32; validation precedes all writes. Reusing a ten-word version-2 target clears its discriminator and absolute-Y offset.</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes">How it computes</h4>
<p>{/* lens:GPURasterPatchMetrics */}</p>
<p><a href="/luma-contributors/fn/patch-metrics">View Patch metrics (datum)</a></p>
<p><a href="/luma-contributors/fn/patch-metrics">View Patch metrics (formula)</a></p>
<p><a href="/luma-contributors/fn/patch-metrics">View Patch metrics (kernel)</a></p>
<p><a href="/luma-contributors/fn/patch-metrics">View Patch metrics (graph)</a></p>
<h4 id="gpurastersieve"><code>GPURasterSieve</code></h4>
<p>Removes patches smaller than a pixel threshold from a patch label raster.</p>
<p><a href="/luma-contributors/fn/sieve">View Sieve (result)</a></p>
<p>{/* parameters: GPURasterSieve generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpurastersieve-parameters"><code>GPURasterSieve</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterSieve</code>.</p>
<ul>
<li>Packer: <code>getGPURasterSieveParameterValues(settings)</code>, writes <code>GPU_RASTER_SIEVE_PARAMETER_LENGTH</code> (4) <code>uint32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterSieveParameterValues</code>:</p>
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
<td><code>minimumPixels</code></td>
<td><code>number</code></td>
<td>Patches with fewer pixels than this are sieved. Integer from 1 through 2^32 - 1.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="how-it-computes-1">How it computes</h4>
<p>{/* lens:GPURasterSieve */}</p>
<p><a href="/luma-contributors/fn/sieve">View Sieve (datum)</a></p>
<p><a href="/luma-contributors/fn/sieve">View Sieve (formula)</a></p>
<p><a href="/luma-contributors/fn/sieve">View Sieve (kernel)</a></p>
<p><a href="/luma-contributors/fn/sieve">View Sieve (graph)</a></p>
<h4 id="gpuinstancededuplication"><code>GPUInstanceDeduplication</code></h4>
<p>Use <code>graph.add(new GPUInstanceDeduplication(props))</code> from
<code>@luma-contributors/analysis/raster-analysis</code>. Bind a three-word packed float32
<code>parameters</code> view written with <code>getGPUInstanceDeduplicationParameterValues</code> and update
it between submissions. Mode, bindings, capacities, and tile placement are construction
settings. The contributor publishes results and status on the GPU.</p>
<p><strong>Box mode.</strong> Set <code>mode: 'boxes'</code>. Each box is
<code>[minimumX, minimumY, maximumX, maximumY]</code> in a shared planar frame, with a float32
score and a uint32 class ID. By default, compare boxes of the same class and exclude
the missing class <code>0xffffffff</code>. Set <code>classAgnostic: true</code> to compare across classes.</p>
<p>Hard non-maximum suppression walks detections by descending score, breaking ties by
lowest input row. A kept box suppresses later boxes only when intersection over union
(IoU) is strictly greater than <code>intersectionOverUnionThreshold</code>. The GPU builds a
pairwise bitmask and accumulates suppression from the kept rows. With
<code>suppression: 'linear'</code>, overlap at or above the threshold decays the score by
<code>1 - IoU</code>. With <code>suppression: 'gaussian'</code>, positive overlap decays it by
<code>exp(-IoU² / gaussianSigma)</code> with sigma 0.5 by default. Gaussian evaluates strong decay in log space to preserve representable adjusted
scores when the decay factor alone underflows. Both soft modes rerank after decay
and apply the inclusive <code>minimumScore</code> floor, which defaults to 0.001.</p>
<p>Allocate equally sized <code>output.ids</code> and <code>output.scores</code> views for the selected rows
and their original or adjusted scores. Read the first <code>output.status.count</code> rows.
<code>requiredCount</code> reports the full selection, <code>overflow</code> signals truncation, and
<code>invalidCount</code> counts rejected boxes. <code>complete</code> certifies usable parameters, zero
rejected boxes, and sufficient capacity. Unusable parameters give an empty selection.</p>
<p><code>maximumBoxes</code> bounds both the input count and output capacity. It defaults to
1,024 for hard NMS or 256 for Soft-NMS. Coordinates must be zero or normal float32
values with magnitude at most 2^60. Each rounded span and the rounded area must be
at least 2^-126. Scores must be finite and soft-mode scores must be nonnegative.
The float64 CPU box computation can differ from the GPU near float32 rounding boundaries.</p>
<p><strong>Mask mode.</strong> Set <code>mode: 'masks'</code> and supply a shared area-pixel <code>grid</code> with an
invertible affine. Each tile provides integer column and row offsets, dimensions,
a declared <code>instanceCount</code>, and a raw uint32 label band backed by a packed buffer
or sampled native texture. The grid affine governs tile placement. Background
uses <code>DEDUPLICATION_BACKGROUND</code> (<code>0xffffffff</code>). Nodata and validity omit observations.
Other observed labels outside the declared range contribute to <code>invalidCount</code>.</p>
<p>For a pair of tiles, IoU counts only cells in their overlap observed by both tiles.
An intersecting pair qualifies when its exact IoU exceeds the encoded float32
threshold. The GPU retains up to <code>pairCapacity</code> qualifying edges in lexicographic
global input-row order. Each union round reads a fixed snapshot of roots, combines
proposals by integer minimum, and then follows the resulting hooks. An instance's
global input row is its local label plus the declared counts of preceding tiles.</p>
<p>Allocate a uint32 <code>output.globalIds</code> and <code>output.mergedArea</code> row for each declared
instance. Each row gives its component's lowest global input row and the number of
distinct observed common-grid cells in that component, including cells outside match
windows. Conflicting components count shared cells independently. Unobserved
declared instances remain isolated with zero area.</p>
<p>Mask mode supports 16 tiles, 256 declared instances, 4,194,304 total tile cells and
32,640 retained pair slots. <code>maximumInstances</code> defaults to 256.
<code>maximumIterations</code> accepts 1–64 and defaults to 16. <code>iterationCount</code> includes the
no-change round that certifies convergence. An empty retained graph certifies with
zero rounds. <code>candidateOverflow</code> signals discarded edges, and
<code>iterationLimitReached</code> signals a budget exit before convergence. The result describes
the current forest. <code>complete</code> requires a usable threshold, zero invalid labels,
zero lost edges and convergence. All status destinations in both modes are
one-word uint32 views.</p>
<p>{/* lens:GPUInstanceDeduplication */}</p>
<p>{/* parameters: GPUInstanceDeduplication generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h5 id="gpuinstancededuplication-parameters"><code>GPUInstanceDeduplication</code> parameters</h5>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPUInstanceDeduplication</code>.</p>
<ul>
<li>Packer: <code>getGPUInstanceDeduplicationParameterValues(options)</code>, writes the <code>float32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUInstanceDeduplicationParameterValues</code>:</p>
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
<td><code>intersectionOverUnionThreshold</code></td>
<td><code>number</code></td>
<td>Strict for hard NMS and mask merging. Inclusive for linear Soft-NMS.</td>
</tr>
<tr>
<td><code>minimumScore</code> (optional)</td>
<td><code>number</code></td>
<td>Inclusive soft-NMS score floor. Defaults to 0.001. Ignored by hard NMS and mask merging.</td>
</tr>
<tr>
<td><code>gaussianSigma</code> (optional)</td>
<td><code>number</code></td>
<td>Positive normal float32 Gaussian decay scale. Defaults to 0.5. Only used by Gaussian NMS.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h4 id="gpuinstancededuplicationoperation"><code>GPUInstanceDeduplicationOperation</code></h4>
<p>The named-resource GPU graph form constructs the box route with the declared
<code>boxCount</code> and <code>capacity</code>. It shares its input and output ports with the CPU graph form.</p>
<h4 id="cpuinstancededuplicationoperation"><code>CPUInstanceDeduplicationOperation</code></h4>
<p>The CPU graph form uses the same packed box inputs, class policy, modes and status
ports. IoU and score decay use float64 arithmetic before the selected scores are
written as float32.</p>
<h4 id="computeboxinstancededuplicationoncpu"><code>computeBoxInstanceDeduplicationOnCPU</code></h4>
<p>The standalone CPU box form accepts packed typed arrays and optional class policy,
suppression mode and output capacity. Capacity defaults to the score count. Only
the prefix below <code>count[0]</code> is live. The CPU forms support box counts beyond the GPU
limits subject to host memory and uint32 shape limits.</p>
<h2 id="related-pages">Related pages</h2>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-raster/operations-analysis">GPURaster analysis contributors</a></li>
<li><a href="https://luma.gl/docs/api-reference/experimental/gpu-raster">luma.gl GPU Raster</a></li>
</ul>`};export{e as default};