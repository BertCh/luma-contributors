var e={slug:`api/geospatial`,title:`Geospatial analysis`,html:`<h1 id="geospatial-analysis">Geospatial analysis</h1>
<p><code>@luma-contributors/analysis/geospatial-analysis</code> adds geospatial contributors that luma.gl does not
provide. Projection, distance, point-in-polygon, nearest-feature, grid-index and spatial-query
kernels are owned by luma.gl: see <a href="https://luma.gl/docs/api-reference/experimental/geospatial"><code>@luma.gl/graph/geospatial</code></a>
and <a href="https://luma.gl/docs/api-reference/experimental/gpu-project"><code>@luma.gl/graph/gpu-project</code></a>.</p>
<table>
<thead>
<tr>
<th>Export</th>
<th>Use it for</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>GPUDatumGridTransform</code></td>
<td>Bilinear horizontal and vertical datum corrections from caller-decoded grids, with optional velocity and paging.</td>
</tr>
<tr>
<td><code>GPUGeoParquetTable</code></td>
<td>GPU decoding of framed GeoParquet pages into packed XY geometry and row-aligned scalar columns.</td>
</tr>
<tr>
<td><a href="#tilefeaturemergeplan"><code>TileFeatureMergePlan</code></a> and <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gputilefeaturemerge">tile feature merge</a></td>
<td>Reconcile decoded vector tile footprints in a common planar frame and retain group-wide attribution.</td>
</tr>
<tr>
<td><code>prepareGeoArrowGeometryPort</code>, <code>uploadGeoArrowGeometryPort</code>, <code>materializeGeoArrowGeometryPort</code>, <code>materializeGPUGeoArrowGeometryPort</code></td>
<td>Round trips between loaders.gl GeoArrow tables and packed point, line and polygon views.</td>
</tr>
<tr>
<td><code>exportGeoArrowResult</code></td>
<td>Write a materialized GeoArrow table as Arrow IPC or GeoParquet with spatial metadata and computation provenance.</td>
</tr>
<tr>
<td><code>PartitionedTableScan</code></td>
<td>Ordered Parquet dataset scans uploaded as resident numeric, validity and file-row chunks.</td>
</tr>
<tr>
<td><code>MeshArrowIngress</code></td>
<td>Upload reusable Mesh Arrow triangle primitives to indexed mesh ports and keep scene placements separately.</td>
</tr>
<tr>
<td><code>exportGPUIndexedMeshToOBJ</code></td>
<td>Write one submitted indexed mesh, optionally with a baked placement, as OBJ.</td>
</tr>
<tr>
<td><code>GPUPointBuffer</code></td>
<td>Inscribed circle vertices around points in geographic or planar coordinates.</td>
</tr>
<tr>
<td><code>CPUA5PointToCellOperation</code>, <code>computeA5PointToCellOnCPU</code></td>
<td>Reference A5 0.8 keys and validity from WGS84 longitude and latitude.</td>
</tr>
<tr>
<td><code>GPUA5PointToCell</code>, <code>GPUA5PointToCellOperation</code></td>
<td>GPU lookup of A5 0.8 keys with row validity, flags and batch status.</td>
</tr>
<tr>
<td><code>GPUA5CellAggregation</code>, <code>GPUA5CellAggregationOperation</code></td>
<td>Counts and optional numeric statistics per native A5 cell.</td>
</tr>
<tr>
<td><code>createA5DGGSJSON</code>, <code>createOGCHealpixDGGSJSON</code></td>
<td>Numeric zone data for a caller-defined A5 DGGRS or OGC HEALPix.</td>
</tr>
<tr>
<td><code>GPUAdaptiveS2PredicateFilter</code></td>
<td>Certifies orientation and proper minor-arc crossing in packed direction rows.</td>
</tr>
<tr>
<td><code>createAdaptiveS2PredicateOperations</code>, <code>CPUAdaptiveS2PredicateOperation</code>, <code>computeAdaptiveS2PredicatesOnCPU</code></td>
<td>Resolves uncertain spherical predicates and reports validity and fallback counts.</td>
</tr>
<tr>
<td><code>CPUS2CoveringMinimizationOperation</code>, <code>computeS2CoveringMinimizationOnCPU</code></td>
<td>Coarsens a complete S2 cell union within a cell budget.</td>
</tr>
<tr>
<td><code>GPUS2CoveringMinimization</code>, <code>GPUS2CoveringMinimizationOperation</code></td>
<td>Normalizes and coarsens a complete S2 cell union on the GPU.</td>
</tr>
<tr>
<td><code>getGeographicViewportBounds</code></td>
<td>Padded geographic viewport bounds from explicitly packed XY or XYZ batches.</td>
</tr>
</tbody>
</table>
<p>Contributors implement <code>GPUCommandNodeProducer</code>. <code>graph.add(contributor)</code> declares their work on a
caller-owned <code>GPUCommandGraph</code>; it does not compile the graph, submit commands, or read results
back.</p>
<p>Source implementations live in the <code>a5-cells</code>, <code>datum-grid-transform</code>, <code>geoparquet-table</code>,
<code>point-buffer</code> and
<code>viewport-bounds</code> family folders. The package entry exposes their public exports.</p>
<p>The <code>partitioned-table</code> family provides host ingress through <code>upload(device)</code>. Import its
resident vectors into a caller-owned graph for chunked analysis.</p>
<h2 id="gpudatumgridtransform"><code>GPUDatumGridTransform</code></h2>
<p>Shifts longitude, latitude and height with ordered regular grids. For unpaged grids, coverage
extends <code>1e-5</code> beyond the bounds in grid coordinates. Covered positions outside the bounds are
clamped to the grid edge for interpolation. The first covering grid wins, including on shared
edges and within that margin. Nodata in the selected grid fails the row. Each row gets a status
word from <code>GPU_DATUM_GRID_TRANSFORM_STATUS</code> (<code>success</code>, <code>invalid</code>, <code>noCoverage</code>, <code>nodata</code>,
<code>inverseExhausted</code>) or <code>GPU_DATUM_GRID_TILE_NOT_RESIDENT</code> for a paged miss.</p>
<p>The horizontal inverse can apply up to <code>maximumIterations</code> updates (default 16, maximum 1024)
to bring the residual <code>forward(result) - input</code> within <code>tolerance</code> degrees (default <code>5e-9</code>,
about 0.56 mm, with a minimum of four float32 spacings of the shift itself). The inverse always
takes at least one update, so a shift smaller than the tolerance is still applied. Pass
<code>positionsLow</code> and <code>output.positionsLow</code> to retain detail below the float32 spacing of a
coordinate. Packed position and status views or identically chunked rows are supported.</p>
<p>The constructor copies and validates the ordered grid records. Each origin and spacing tuple must
contain two components. Samples and masks are borrowed packed GPU views, decoded by the caller.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Buffer, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {readPackedBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUDatumGridTransform,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  decodeGPUDatumGridTransformPositions</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/geospatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> positions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x3'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// longitude/latitude degrees, height in metres</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> positionsLow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x3'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// residuals aligned with positions</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> samples</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x3'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// shifts in degrees/degrees/metres</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> mask</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// one nodata flag per grid sample</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> outputUsage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Buffer.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">STORAGE</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Buffer.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">COPY_SRC</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> shiftedPositionsBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> device.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'shifted'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, byteLength: Math.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">max</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, positions.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">*</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 12</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, usage: outputUsage</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> shiftedPositionsLowBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> device.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'shifted-low'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, byteLength: Math.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">max</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, positions.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">*</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 12</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, usage: outputUsage</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> statusBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> device.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'datum-status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, byteLength: Math.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">max</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, positions.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">*</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, usage: outputUsage</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> shiftedPositions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'shifted'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, byteLength: shiftedPositionsBuffer.byteLength, usage: outputUsage}, shiftedPositionsBuffer),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  {format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x3'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: positions.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> shiftedPositionsLow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'shifted-low'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, byteLength: shiftedPositionsLowBuffer.byteLength, usage: outputUsage}, shiftedPositionsLowBuffer),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  {format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x3'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: positions.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> statusWords</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'datum-status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, byteLength: statusBuffer.byteLength, usage: outputUsage}, statusBuffer),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  {format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: positions.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUDatumGridTransform</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    positions, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GraphDataView&#x3C;'float32x3'>: longitude, latitude, height</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    positionsLow,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    samples, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GraphDataView&#x3C;'float32x3'>: longitude, latitude, height shifts</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    mask, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GraphDataView&#x3C;'uint32'>: zero marks nodata</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    grids: [{width: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, height: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, sampleOffset: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, origin: [</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], spacing: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]}],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    operation: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'combined'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    direction: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'forward'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">    // Replace these IDs with the vertical references of the decoded grid.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    sourceVerticalReference: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'source-height-datum'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    targetVerticalReference: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'target-height-datum'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    heightUnitMeters: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {positions: shiftedPositions, positionsLow: shiftedPositionsLow, status: statusWords}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Call only after encoding and submitting this graph's work.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">async</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> readShiftedOutput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">() {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">high</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">low</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">status</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> Promise</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">all</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">    readPackedBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(shiftedPositionsBuffer, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, positions.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> *</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">    readPackedBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(shiftedPositionsLowBuffer, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, positions.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> *</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">    readPackedBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(statusBuffer, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, positions.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  ]);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> decodeGPUDatumGridTransformPositions</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({positions: high, positionsLow: low, status});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// After the reads and compiled-graph destruction, destroy all three caller-owned output buffers.</span></span></code></pre>
<p>The output buffers above are caller-owned and declare <code>Buffer.COPY_SRC</code> for host readback;
<code>readPackedBuffer</code> uses the buffer's asynchronous read path. Storage usage alone does not permit
a staging copy. See the <a href="/luma-contributors/docs/api#shared-first-run-lifecycle">shared first-run lifecycle</a>
for compilation, submission and cleanup. Combined and vertical operations require explicit source
and target vertical-reference IDs; grid height shifts are metres and <code>heightUnitMeters</code> declares
the input/output height unit.</p>
<p>Grid and position longitudes are compared as plain numbers, so a grid spanning the antimeridian is
expressed on one continuous branch (for example 170 to 190) with positions on that branch.</p>
<h3 id="epoch-aware-datum-grid-transforms">Epoch-aware datum grid transforms</h3>
<p>Give a grid a <code>velocity</code> descriptor with a <code>sampleOffset</code> into the same packed <code>samples</code> and
<code>mask</code> views and a <code>referenceEpoch</code> in decimal years. The velocity plane uses the base grid's
lattice. Convert raw rates to longitude degrees, latitude degrees and signed height metres per
decimal year. A velocity-only model uses a valid zero-valued base plane. Static and epoch-aware
grids can share the same ordered list.</p>
<p>Supply <code>epochParameters</code> exactly when a descriptor has a velocity plane. It is a packed
two-word <code>GraphDataView&#x3C;'float32'></code> from <code>getGPUDatumGridEpochParameterValues(targetEpoch)</code>.
Write new words to a <code>GPUParameterBuffer</code> to replay the graph at a different decimal year.
At each sampled location, the transform adds the bilinear velocity multiplied by
<code>targetEpoch - referenceEpoch</code> to the bilinear base correction. The inverse uses that same
field in horizontal iteration and evaluates the vertical correction at the recovered source.</p>
<p>Equal encoded epochs require only the four base corners. Distinct encoded epochs require all
four base and all four velocity corners to be finite and usable, including corners with zero
weight. A selected resident velocity grid reports status 1 for a nonfinite target epoch or
elapsed interval before checking corner masks. A nonfinite adjusted correction also reports
status 1. Epoch equality is limited by the two-word encoding. Elapsed years and adjusted
corrections use float32 arithmetic. This model uses constant rates. Event steps, rate changes
and conversion from geocentric velocity are caller preparation.</p>
<h3 id="gpudatumgridtilecache"><code>GPUDatumGridTileCache</code></h3>
<p>Construct <code>GPUDatumGridTileCache</code> with <code>device</code>, immutable <code>grids</code> in global priority order, an
application-owned <code>readTile(tileIndex, signal)</code> decoder, <code>maximumResidentTiles</code> and
<code>maximumResidentBytes</code>. The cache accepts 1–512 tile descriptors and a resident tile cap of
1–512. Each tile needs every sample row and column required to interpolate its outer cells.
Declare a tile's <code>referenceEpoch</code> to require a velocity plane from its decoder. The decoder
can return typed-array subarrays, including from another realm. The cache copies their declared
byte windows.</p>
<p>Decoded CPU and uploaded GPU pages each obey the byte cap. Least-recently-used unpinned pages
are evicted under either the tile or byte cap. A request must fit around the current pins.
Each upload and each working set binding is also limited by the device. Inspect <code>stats</code> for
residency, bytes, hits, misses, evictions and pins.</p>
<p>Acquire a working set with <code>await cache.acquireTiles(tileIndices)</code>. Import it with
<code>pages.importToGraph(graph)</code> and spread the returned <code>grids</code>, <code>samples</code> and <code>mask</code> into
<code>new GPUDatumGridTransform(...)</code> before calling <code>graph.add</code>. A compiled graph has a fixed
working set. Choose the set using the input footprint and include tiles that an inverse update
may visit. A single selected page is used in place. With several pages, the graph adds one
packing dispatch per page. It owns 16 bytes of transient storage per packed base or velocity
sample, separate from the cache's uploaded-page budget.</p>
<p>In a paged grid descriptor, <code>resident: true</code> or <code>resident: false</code> selects the closed footprint
between the first and last sample coordinates. The endpoints are compared before rounding the
interpolation index and must have finite float32 high words. Adjacent tiles need coincident
encoded endpoints for a shared edge. Global descriptor order resolves an exact shared edge
or overlap, then interpolation clamps for rounding. The first covering descriptor also wins
when its page is absent, including on a later inverse update. That row gets NaN positions and
status 16 (<code>GPU_DATUM_GRID_TILE_NOT_RESIDENT</code>). The status decoder exposes
<code>tileNotResident: true</code> for a miss. Status 2 indicates no covering descriptor, and status 4 indicates nodata.
Select a new working set and retry missed rows as needed.</p>
<p>Keep each page set leased through all submissions using its graph. Release an unused or
completed set with <code>pages.release()</code>, or call <code>pages.releaseAfter(fence)</code> with a
post-submission completion promise. Destroy stale compiled graphs to reclaim their scratch.
Call <code>cache.destroy()</code> when retiring the cache.</p>
<h3 id="read-split-positions-without-losing-the-residual">Read split positions without losing the residual</h3>
<p>With both low ports supplied, read back high and low XYZ components and the row statuses together.
<code>decodeGPUDatumGridTransformPositions({positions, positionsLow, status})</code> returns
<code>{positions: Float64Array, status: Uint32Array}</code> in source row order. Longitude and latitude are
degrees; height retains the grid's height unit. Each chunk has three components per row and one
status per row; low chunks must match the high chunks exactly. Typed arrays, <code>Uint8Array</code> byte
windows and <code>ArrayBuffer</code> readbacks are accepted. Misaligned lengths or chunk counts reject.
Failed rows retain their values, normally NaNs: consult the unchanged status word before use.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  decodeGPUDatumGridTransformPositions,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPU_DATUM_GRID_TRANSFORM_STATUS</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/geospatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Two aligned one-row readbacks: one success and one failed row with NaN coordinates.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> high</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">120</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">30</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> low</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.000001</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> decoded</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> decodeGPUDatumGridTransformPositions</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  positions: [high, Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">NaN</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">NaN</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">NaN</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  positionsLow: [low, Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  status: [Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">GPU_DATUM_GRID_TRANSFORM_STATUS</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">.noCoverage)]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Complete result: six coordinates [about 120.000001, 30, 0, NaN, NaN, NaN], statuses [0, 2].</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> oneChunkEquivalent</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Float64Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">from</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(high, (</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">value</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">index</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> value </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> low[index]);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// decoded.positions[0] and oneChunkEquivalent[0] are about 120.000001.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> roundedAgain</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> high.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">map</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">((</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">value</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">index</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> value </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> low[index]);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// roundedAgain[0] is 120: Float32Array.map stores its result back into float32.</span></span></code></pre>
<p>{/* lens:GPUDatumGridTransform */}</p>
<p>{/* parameters: GPUDatumGridTransform generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpudatumgridtransform-parameters"><code>GPUDatumGridTransform</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/geospatial-analysis</code>: <code>GPUDatumGridTransform</code>.</p>
<ul>
<li>Packer: <code>getGPUDatumGridEpochParameterValues(targetEpoch)</code>, writes the <code>float32</code> parameter view.
<ul>
<li>Input port: <code>epochParameters</code>.</li>
<li><code>targetEpoch</code> (<code>number</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gpugeoparquettable"><code>GPUGeoParquetTable</code></h2>
<p>{/* lens:GPUGeoParquetTable */}</p>
<p>Decode one framed Parquet row group and materialize one GeoParquet geometry column as packed
XY positions and offsets. A caller-owned Parquet reader supplies the framed page batch, row
group row count and footer <code>geo</code> JSON. Use luma.gl’s published planner and immutable upload.
Supply all physical leaves of the selected geometry. Without <code>geometryColumn</code>, the contributor
selects the <code>primary_column</code> in the footer. The page plan, upload and destinations are fixed at
construction. Keep the upload and the output storage alive through submission.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  createGPUParquetEncodedPageBatchInputBuffer,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  planGPUParquetEncodedPageBatch,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> LoadersGLParquetEncodedPageBatch</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-parse'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUGeoParquetTable,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUGeoParquetTableOutput,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUGeoParquetTableProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/geospatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> framedPages</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> LoadersGLParquetEncodedPageBatch</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> rowCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> geo</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> string</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> nativeOffsetIndex</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGeoParquetTableProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'nativeOffsetIndex'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGeoParquetTableOutput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// packed destination views on graph</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> pageBatch</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> planGPUParquetEncodedPageBatch</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(framedPages, {requireGPU: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> createGPUParquetEncodedPageBatchInputBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, pageBatch);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> table</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGeoParquetTable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  pageBatch, inputBuffer, rowCount, geo, nativeOffsetIndex, output</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(table);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Add downstream command nodes before compiling and submitting the graph.</span></span></code></pre>
<p>The contributor keeps input axis order and rounds coordinates to float32. <code>table.metadata</code>
describes the selected column. <code>readGeoParquetGeometryMetadata(geo, geometryColumn?)</code> reads the
same metadata without a graph. An omitted CRS means <code>OGC:CRS84</code>. An explicit <code>null</code> means the
CRS is unknown. Explicit PROJJSON, the edge model and any coordinate epoch are carried through.
Choose the downstream spatial context from that metadata.</p>
<h3 id="geometry-layout-and-status">Geometry layout and status</h3>
<p><code>output.validity</code> and <code>output.sourceFeatureRows</code> have exactly <code>rowCount</code> entries. Source indices
are zero-based within the row group. Valid empty features retain validity 1 and have equal
adjacent offsets. Null and rejected features have validity 0. <code>geometry.featureOffsets</code> has
exactly <code>rowCount + 1</code> entries. Each terminal offset equals the live count at the next depth.
Secondary offset tails repeat their terminal value.</p>
<p>Use <code>kind: 'points'</code> with <code>positionCapacity</code> and the live prefix in <code>status.vertexCount</code>, or
<code>kind: 'lines'</code> with <code>positions</code>, <code>lineOffsets</code> and <code>status.lineCount</code>. The <code>'polygons'</code> layout
uses <code>positions</code>, <code>polygonOffsets</code>, <code>ringOffsets</code>, <code>status.polygonCount</code> and <code>status.ringCount</code>.
If a point consumer requires an exact-length view, import the same backing storage in its
graph and call <code>createGeoParquetPointGeometryView(graph, geometry, vertexCount)</code> with the
published or independently known live count. The adapter reuses the storage bytes.
Consumers that require complete geometry must check <code>status.complete</code>.</p>
<p>For WKB, let <code>bytes</code> be the decoded value byte length summed over the selected geometry pages.
Provide at least <code>max(1, floor(bytes / 16))</code> positions, <code>floor(bytes / 9) + 1</code> line or polygon
offsets, and <code>floor(bytes / 4) + 1</code> ring offsets as applicable. For native XY, provide at least
the planned physical count on one axis (one position for an empty group) and <code>slotCount + 1</code>
for each secondary offset array. Destination views have distinct backing storage. Each status
view is a one-word <code>uint32</code> buffer.</p>
<p>WKB publishes accepted features and counts rejected rows in <code>status.invalidCount</code>.
The native path clears <code>status.complete</code> and suppresses live geometry for the group when it
rejects any feature or detects a layout failure. A native Point with two NaN coordinates is
an empty Point with validity 1 and zero vertices in a complete group. A Point with a NaN on
only one axis counts as a rejected feature. If native layout damage makes feature ownership
indeterminate, <code>status.layoutInvalid</code> is 1 and <code>status.invalidCount</code> is 0.</p>
<h3 id="scalar-attributes">Scalar attributes</h3>
<p>For each requested column, supply <code>output.attributes[columnName]</code> with <code>rowCount</code> packed
<code>values</code> and <code>uint32</code> validity entries and a one-word <code>uint32</code> <code>complete</code>. Flat physical INT32
uses <code>sint32</code> and FLOAT uses <code>float32</code>. Both support PLAIN and BYTE_STREAM_SPLIT. Nulls publish
zero with validity 0. Values follow source row order across independent attribute page
boundaries. A layout failure clears validity for the affected page and sets that column’s
<code>complete</code> to 0. To normalize other attributes yourself, call <code>table.getDecodedAttributePages(graph)</code>
after adding the table.</p>
<h3 id="limits">Limits</h3>
<p>One row group and one materialized geometry column per graph. At most 32 planned pages,
32 projected physical leaves, 1,048,576 source rows or native geometry slots, 64 MiB each for
the immutable upload and the sum of planned decoded values, and 8,192 WKB bytes per feature.
Device binding limits also apply.</p>
<p>WKB supports XY Point, LineString and Polygon, including their multi-geometry equivalents,
with one family per column. A top-level empty Point is valid and has no vertices. Empty
MultiPoint members are rejected.</p>
<p>Native XY uses PLAIN or BYTE_STREAM_SPLIT pages. X and Y may have different page types and
boundaries within a row group. The table pairs leaf slots in row-group order and tracks present
values separately on each page, including pages containing only null slots. A slot represents
a row for Point and a definition and repetition level entry for nested geometry. The leaves
must cover the same slots with matching levels and have equal cumulative physical value counts
at every shared page end, including the row-group end.</p>
<p>For direct native input, verify the original Parquet schema before constructing the table.
The <code>status.complete</code> certificate assumes canonical LIST nesting where applicable and exactly
two required DOUBLE coordinate leaves. Only the outer geometry may be optional. Leaf paths and
maximum levels alone cannot distinguish a null geometry from null coordinates.</p>
<p>On each leaf, V2 and offset-indexed V1 pages must start at feature boundaries. An unindexed
V1 page may continue a feature if the preceding page is V1 and its final slot defines the
continued ancestor. If either leaf is indexed, direct callers must pass <code>nativeOffsetIndex</code>
with <code>x</code> and <code>y</code> booleans indicating which leaves have offset indexes for this row group.
The page reader is responsible for validating the index contents.</p>
<p>Dictionary-encoded native coordinates and scalar destinations, optional native children, mixed
geometry families, geometry collections, and Z coordinates are outside this path.</p>
<ul>
<li><a href="https://geoparquet.org/releases/v1.1.0/">GeoParquet 1.1</a></li>
<li><a href="https://geoarrow.org/format.html#memory-layouts">GeoArrow memory layouts</a></li>
<li><a href="https://parquet.apache.org/docs/file-format/nestedencoding/">Parquet nested encoding</a></li>
</ul>
<h3 id="frame-and-upload-a-complete-geoparquet-file">Frame and upload a complete GeoParquet file</h3>
<p><code>frameGeoParquetFile</code> takes a complete <code>Blob</code> or <code>Uint8Array</code> and a factory for a fresh,
unfiltered page source. Use <code>ParquetSource</code> from <code>@loaders.gl/tables/parquet/bundled</code> in the
factory. The source supplies decompressed encoded pages and the original Thrift schema from
<code>getMetadata({formatSpecificMetadata: true})</code>. Framing closes the source on success, refusal,
or cancellation. <code>geometryColumn</code> defaults to the footer's primary geometry column. For WKB
without declared geometry types, supply <code>geometryKind</code> when the caller knows the XY family.
<code>scalarColumns</code> defaults to an empty list. Pass <code>signal</code> to cancel framing.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  frameGeoParquetFile,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GeoParquetFileOptions</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/geospatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> file</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Blob</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint8Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> openSource</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GeoParquetFileOptions</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'openSource'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> frame</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> frameGeoParquetFile</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(file, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  openSource,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  scalarColumns: [</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'population'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span></code></pre>
<p>The frame reports the selected geometry kind, CRS, edge model, coordinate epoch, and row groups
in file order. For each group, use <code>pageBatch</code> to create the immutable input buffer and use
<code>outputLengths</code>, <code>rowCount</code>, and <code>attributes</code> to allocate the caller-owned buffers. The lengths
are in elements and include terminal offset slots. Allocate the offset views for the selected
geometry kind. <code>attributes</code> maps each selected scalar name to its packed format. Pass the
group's <code>pageBatch</code>, <code>geo</code>, <code>geometryColumn</code>, <code>rowCount</code>, and any <code>nativeOffsetIndex</code> to
<code>GPUGeoParquetTable</code> with those buffers. Keep the buffers alive through GPU submission and check
geometry and scalar status before publishing. GPU coordinates keep source axis order and use
float32. Add <code>rowOffset</code> to each group-local source row for file lineage. When concatenating
geometry offsets, add the preceding groups' live count at the corresponding offset depth.</p>
<p>The file route checks the footer before reading data pages. It accepts top-level scalar
columns with bare or explicitly signed INT32 or unannotated FLOAT. It refuses unsigned INT32,
decimal, dates, and other logical interpretations of those physical types. The existing
framed constructor accepts physical words as described above. File framing accepts PLAIN or
BYTE_STREAM_SPLIT where the geometry and scalar layouts admit them. WKB can also use supported
dictionary and DELTA_LENGTH_BYTE_ARRAY pages. The file planner refuses DELTA_BYTE_ARRAY.
File framing accepts independently paginated native X and Y leaves and checks cumulative
physical value counts at shared page ends before upload. It reports <code>nativeOffsetIndex</code> per
native group from the source's normalized column metadata. Custom sources must supply each
indexed native leaf's column path and index offset or byte length so the table can check row
boundaries. The geometry can have a nullable outer field. Optional native children, fixed-width
dictionary output, mixed geometry families, and Z remain outside the GPU file path.</p>
<p>File framing caps the source file and retained binary frame storage separately at 256 MiB
and accepts at most 1,024 row groups. The retained budget counts each distinct backing buffer
for pages, descriptors, and uploads. Before planning, framing checks column, page, and
dictionary value counts and bounds upload and descriptor storage. The reader may allocate
transient storage while reading the footer and decompressing pages. Each group has the limits
listed above, including at most 32 data pages, 32 projected physical leaves, 1,048,576 rows
or slots, and 64 MiB each of upload and decoded value bytes, plus graph and device limits.</p>
<p><code>routeGeoParquetFileUpload</code> preflights every projected group before calling <code>uploadFramed</code>.
On framing refusal it gives <code>uploadFallback</code> the original file and the reason. Keep the original
bytes stable through the call. Cancellation and GPU callback failures propagate to the caller.
The caller owns the resources it allocates and can supply a whole-file fallback decoder.</p>
<p>Kepler's local and URL upload paths use this route for eligible declared WKB XY Point geometry
roles. The GPU route checks geometry and selected scalar status in every group, then reads back
the scalars for the existing Arrow publisher. Framing refusal uses the whole-file loaders.gl CPU
decoder. A failed GPU certificate withholds publication. Both routes retain binary64 WKB-derived
map coordinates across scalar selections. With an omitted CRS, the map uses OGC:CRS84. Recognized
OGC:CRS84 and EPSG:4326 declarations use source XY as longitude and latitude. EPSG:3857 WKB is
converted to longitude and latitude in binary64. The derived map field carries OGC:CRS84, and the
original WKB and footer preserve the source CRS and epoch. Unknown or unsupported CRS keeps the
source table and withholds the associated geometry role.</p>
<h3 id="kepler-csv-and-geoparquet-import">Kepler CSV and GeoParquet import</h3>
<p>Full-file CSV previews, resumed CSV records and the demo probe use <code>CSVLoader</code> from
<code>@loaders.gl/tables/csv/bundled</code> in array-row mode with text cells. When the caller leaves the
delimiter unset, the first-line policy tries comma, semicolon, tab and pipe in that tie order.
The demo probe supplies a comma explicitly. The row helper accepts headerless input. The source
workspace treats its first record as the header, gives duplicate and unnamed columns unique
names, and keeps original cell text for role selection. It infers Bool, Int32, Float64 or Utf8.
Empty and missing cells become null.</p>
<p>Quoted line breaks stay in cell values. On resume, the CSV framer carries partial records across
network chunks and emits fixed-size row chunks for deduplication on restart. The framer preserves
whether the last record had a terminator. Its offsets assume valid UTF-8 and include consumed BOM
bytes and both bytes of CRLF. HTTP Range resume uses a separate raw byte counter. CSV rows are
held in memory until table construction, and Parquet downloads are buffered before decoding.
The remote input cap defaults to 128 MiB.</p>
<p><code>ParquetLoader</code> from <code>@loaders.gl/tables/parquet/bundled</code> produces Arrow tables with binary values
retained for both previews and the whole-file CPU fallback. Codec and logical-type coverage
follow the installed reader. The adapter restores compatible top-level temporal hints that can
reuse the decoded value buffers. Durations publish in seconds. Ordinary Int64 and Uint64 columns
publish as exact decimal text while the original values remain in the source table. Compatible
native GeoArrow hints restore interleaved XY or XYZ coordinates after checking each live tuple's
width and validity. A conflicting batch leaves the field in its physical Arrow List layout.
The file's <code>geo</code> metadata supplies map roles and coordinate reference information. The example's
<code>decodeParquetToArrowTable(bytes, footerGeo?, signal?)</code> preserves the caller's abort reason when
the signal aborts during decode.</p>
<h2 id="geoarrow-geometry-ports">GeoArrow geometry ports</h2>
<p>Use these hosted adapters with a loaders.gl Apache Arrow table or a compatible geometry result.
The adapters work on one geometry column and use the published <code>@luma.gl/graph/arrow</code> upload.
They preserve source axes and units. Reproject or validate geometry separately when required by
the consumer.</p>
<h3 id="adapter-ownership">Adapter ownership</h3>
<p>Pass decoded inputs from loaders.gl to the analysis adapters. A <code>prepare…</code> helper
or host class describes or packs those inputs without allocating device storage.
<code>MeshArrowIngress</code>, <code>LASPointCloud</code>, <code>COPCPointCloudPages</code>, <code>TileFeatureMergePlan</code>
and <code>PartitionedTableScan</code> follow this host convention. A streaming scan can pack and
upload one batch at a time to keep memory bounded.</p>
<p>An <code>upload…</code> function or method returns a resident owner. Keep that owner alive
through dependent submissions and call its <code>destroy()</code> when the views are no longer
needed. Graph contributors such as <code>GPURasterWindow</code> and <code>GPURasterExportTiles</code> take
caller-owned destinations. <code>materialize…</code> reconstructs host geometry or columns from
available data, and <code>export…</code> writes bytes through loaders.gl.</p>
<h2 id="tilefeaturemergeplan"><code>TileFeatureMergePlan</code></h2>
<p>Import <code>TileFeatureMergePlan</code> from <code>@luma-contributors/analysis/geospatial-analysis</code>.
Construct it on the CPU with decoded Polygon or MultiPolygon tiles, a common planar
<code>spatialContext</code> and a power-of-two <code>vertexTolerance</code>. The plan normalizes coordinates,
clips to the declared tile cores and groups retained fragments by provider, layer and stable
feature ID. Fragments without trusted identity remain in separate groups.</p>
<p>Each immutable group carries its normalized geometry, original tile and feature rows, and an
<code>approximation</code> flag for moved vertices or potential snap rounding of oblique edges. Pass the
plan and a group index to dissolve that group's fragments.
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gputilefeaturemerge">GPU tile merge inputs, limits and output geometry</a></p>
<h2 id="preparegeoarrowgeometryport"><code>prepareGeoArrowGeometryPort</code></h2>
<p>The adapter selects <code>geometryColumn</code>, the GeoParquet primary column, or the sole declared geometry
column, in that order. It accepts homogeneous Point, MultiPoint, LineString, MultiLineString,
Polygon and MultiPolygon with interleaved or separated Float32 or Float64 XY. It checks each
physical chunk, including sliced batches. Schema-only tables are supported. For WKB or WKT, supply
a native <code>encoding</code>. The loaders.gl conversion must preserve top-level validity and row order.
Only feature-level nulls and planar or undeclared edges are supported.</p>
<p><code>localOrigin</code> is a finite XY pair in source units. It defaults to the relative origin of the
supplied <code>frame</code>, or <code>[0, 0]</code>. A supplied frame must agree with the translation. The adapter
subtracts the origin in binary64, rounds relative XY to float32, and reports
<code>roundedCoordinateCount</code>, <code>collapsedPositionCount</code>, <code>maximumLocalError</code> and <code>maximumAbsoluteError</code>.
<code>precision</code> defaults to <code>'allow-loss'</code>. Use <code>'reject-loss'</code> to refuse rounding of relative
ordinates, or <code>maximumAbsoluteError</code> to bound the source ordinate error after restoration.
Stored and restored coordinates must be finite, apart from the two-NaN empty point representation.</p>
<p>The frame retains source CRS, edge and epoch declarations. Comparable authority identifiers from
the field, footer and caller frame must agree. An equivalent inline footer PROJJSON definition is
retained. Opaque definitions use field, footer, then caller precedence when no comparable identifier
establishes a conflict. An omitted GeoParquet CRS defaults to OGC:CRS84. An explicit null CRS is
unknown and permits a known declaration from another source to supply it.</p>
<p><code>sourceRowOffset</code> defaults to zero and gives the original row index of the first feature in the
supplied slice. The adapter emits a <code>sourceFeatureRows</code> index for each row and keeps optional
feature-aligned <code>sourceIds</code> separately. <code>0xffffffff</code> is reserved for source row indices. Packed
feature counts and offset terminals are limited to 2,147,483,647 by signed 32-bit Arrow List offsets.
Host packing and storage grow with the geometry, including a map of distinct positions for the
collapse diagnostic.</p>
<h3 id="uploadgeoarrowgeometryport"><code>uploadGeoArrowGeometryPort</code></h3>
<p>The upload validates mutable host hierarchy and feature-aligned lengths, snapshots frame and
precision, and imports the buffers with the requested resource ID prefix. The shared scratch
allocator suffixes conflicting labels. Each buffer must fit <code>maxBufferSize</code> and
<code>maxStorageBufferBindingSize</code>.</p>
<p>The resident geometry uses <code>float32x2</code> positions and <code>uint32</code> offsets, validity and lineage.
Offsets are zero-based with a terminal. MultiPoint uses feature-to-point offsets. MultiLineString
adds feature-to-line offsets before line-to-vertex offsets. Polygon and MultiPolygon use feature,
polygon, ring and vertex levels. Null features have validity 0. Empty geometries are valid and
use repeated offsets or two NaNs for an empty Point tuple. A null Point also uses two NaNs and is
distinguished through validity. Filter or mask empty point tuples for operators requiring finite
vertices. Keep the upload alive through all graph uses. Finish GPU work and destroy executions
that refer to the upload before calling <code>destroy()</code>.</p>
<h3 id="materializegeoarrowgeometryport"><code>materializeGeoArrowGeometryPort</code></h3>
<p>The host materializer takes packed arrays, optional status and feature-aligned validity and
lineage. It builds a table with a nullable native Float64 XY geometry field and the supplied
<code>sourceIds</code>, <code>sourceFeatureRows</code>, <code>sourceFeatureIds</code> and <code>sourcePartRows</code> columns. It widens
positions and adds the origin in binary64. It rejects distinct resident line or ring edge endpoints
that collapse during restoration. Ring order is preserved and open rings close once. An empty
clipped shell becomes an empty Polygon or removes that part from a MultiPolygon. Empty holes are
omitted. Nonempty rings need at least four coordinates after closing. Closing vertices count
toward the output's signed 32-bit limit. Source metadata such as CRS is retained, with stale
extent and geometry-shape annotations removed. Unknown CRS and planar edges omit their keys.
Set <code>geometryColumn</code> to rename the output field from its default <code>geometry</code>.</p>
<p>Point and line multiplicity defaults to the presence of feature offsets. Polygon ports default
to MultiPolygon. Supply a single-geometry <code>encoding</code> for a compatible grouped port with at most
one part per valid feature. Carry the prepared encoding for an unchanged round trip. Empty
features and Arrow nulls remain distinct within the selected family.</p>
<p>Both materializers expose the live count in <code>status.count</code>. Each live offset terminal determines
the next prefix. Supplied live <code>ringCount</code> and <code>vertexCount</code> must agree with the hierarchy.
Incomplete results retain their rows and producer loss evidence. <code>producerStatus</code> carries the
original evidence for an unchanged round trip, including counters for the original layout.
Supplied evidence is written to <code>luma-contributors:geometry-status</code> in the Arrow schema. An
inferred count alone leaves that metadata key absent. Read and export work and host storage grow
with the live geometry.</p>
<h3 id="materializegpugeoarrowgeometryport"><code>materializeGPUGeoArrowGeometryPort</code></h3>
<p>Pass the packed submitted geometry and resolve each view to the actual stable buffer used by
that submission, including overrides. Each read needs <code>COPY_SRC</code> or <code>MAP_READ</code>. The adapter
captures named status views once, reads <code>status.count</code> when supplied, and uses the port's outer
length otherwise. It reads the live offsets, positions, validity and lineage before calling the
host materializer. Wait for submission completion and keep the contents stable through readback.
Direct WebGPU mappings of the same native buffer are serialized.
For split and clip producers with per-piece line counts and lineage, expose a single-line piece
layout without grouping offsets, or translate the status and lineage to feature rows first.</p>
<p>This example round trips an upload using the imported buffers as the readback sources. A generated
result uses its own submitted buffer mapping and feature-aligned status.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> *</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> as</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'apache-arrow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  materializeGPUGeoArrowGeometryPort,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  prepareGeoArrowGeometryPort,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  uploadGeoArrowGeometryPort</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/geospatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> table</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> arrow</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Table</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> prepared</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> prepareGeoArrowGeometryPort</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(table, {geometryColumn: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'geometry'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> upload</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> uploadGeoArrowGeometryPort</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, prepared, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'source-geometry'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">try</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> materializeGPUGeoArrowGeometryPort</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(upload, {</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">    resolveBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">: </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">handle</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> upload.buffers.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">get</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(handle)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  });</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  console.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(output.table.numRows, output.status, output.precision);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">finally</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  upload.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">destroy</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>The acceptance fixture compares production Arrow IPC with PyArrow, GeoPandas and Shapely
for sliced multipart polygons, holes, empty geometries, nulls, CRS and lineage. Set
<code>LUMA_GEOARROW_ORACLE_PYTHON</code> to an interpreter with those packages to enable that Node case.</p>
<h2 id="exportgeoarrowresult"><code>exportGeoArrowResult</code></h2>
<p>Pass the native GeoArrow table from <code>materializeGeoArrowGeometryPort</code> or
<code>materializeGPUGeoArrowGeometryPort</code> after the producer completes and its live result is
available. Keep the table’s buffers stable until export resolves. The function returns the
complete file in a caller-owned <code>ArrayBuffer</code> for writing to disk or downloading.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Table} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'apache-arrow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUComputationRecord} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/computation-record'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {exportGeoArrowResult} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/geospatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> materialized</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">table</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Table</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> record</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUComputationRecord</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> file</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> exportGeoArrowResult</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(materialized.table, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'geoparquet'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  sourceDatasetIds: [</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'synthetic:survey/footprints'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  computationRecord: record</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span></code></pre>
<h3 id="file-formats-and-limits">File formats and limits</h3>
<p><code>format: 'arrow'</code> writes an Arrow IPC file with the native geometry encoding.
<code>format: 'geoparquet'</code> converts the geometry to WKB and writes GeoParquet 1.1 using the
published loaders.gl converters and writers. The <code>geo</code> footer identifies the primary
column and its geometry type. The embedded Arrow schema describes the stored WKB layout
and carries the geometry field’s metadata. Ring hierarchy, feature IDs, nulls and valid
empty geometries keep their row positions. Both paths buffer the complete file in memory.</p>
<p>The table must have unique, nonempty field names and exactly one top-level native GeoArrow
XY Point, LineString, Polygon or corresponding multi-geometry column. A retained <code>geo</code>
footer must name that same sole geometry column as its primary column. WKB conversion
uses signed 32-bit offsets per Arrow batch. GeoParquet export also reserves the field name
<code>__proto__</code>. With loaders.gl 5.0.3, use Arrow IPC for List, LargeList, FixedSizeList, Date,
Timestamp, TimeSecond, Decimal and Map attributes, including nested attributes and dictionary
values. The exporter rejects these types before Parquet encoding because the writer can
lose list values, change temporal units or precision, rescale decimals or change map keys.</p>
<h3 id="crs-and-provenance">CRS and provenance</h3>
<p>The geometry field’s CRS takes precedence. The matching retained <code>geo</code> entry fills in
missing spatial semantics, and IPC reconciles the retained footer’s CRS to the selected
field CRS. A string field CRS other than <code>OGC:CRS84</code> needs equivalent inline PROJJSON
for GeoParquet. Supply a valid <code>geoParquetCRS</code> definition or use the inline definition in the
retained column metadata. The exporter checks the top-level type and required members of inline
CRS objects in the field, footer and options. If both declarations have comparable authority
identifiers, their normalized codes must match. IPC can retain a string on the field without an inline
definition and writes <code>null</code> to the retained footer’s CRS in that case. In the GeoParquet
footer, omission means <code>OGC:CRS84</code> and <code>null</code> means unknown. Planar edges omit the GeoArrow
metadata key and retain an explicit <code>planar</code> value in the GeoParquet footer. Coordinates
stay in their original units and axes.</p>
<p><code>VECTOR_EXPORT_PROVENANCE_METADATA_KEY</code> names a JSON value in the IPC schema or Parquet
footer. It contains the caller’s ordered <code>sourceDatasetIds</code> and the computation record’s
<code>id</code>, <code>runId</code> and optional <code>executionId</code>, including for zero-row results. Provide at least
one nonempty source identity and nonempty computation identities. Each export writes the
provenance for that call. Per-feature IDs stay in their original columns, and any supplied
<code>luma-contributors:geometry-status</code> schema metadata carries the producer’s completeness and
loss evidence.</p>
<p>The vector-export Node qualification reads both formats with independent libraries. Set
<code>LUMA_VECTOR_EXPORT_ORACLE_PYTHON</code> to an interpreter with PyArrow, GeoPandas, Shapely and
DuckDB installed. DuckDB must be able to load its <code>spatial</code> extension.</p>
<p><a href="https://geoparquet.org/releases/v1.1.0/">GeoParquet 1.1 specification</a> ·
<a href="https://geoarrow.org/extension-types.html#extension-metadata">GeoArrow extension metadata</a> ·
<a href="https://proj.org/schemas/v0.7/projjson.schema.json">PROJJSON v0.7 schema</a></p>
<h2 id="partitionedtablescan"><code>PartitionedTableScan</code></h2>
<p>{/* lens:PartitionedTableScan */}</p>
<p><code>PartitionedTableScan</code> consumes a loaders.gl Parquet dataset scan in provider order. Each nonempty
Arrow batch becomes one chunk for the projected values, per-column validity and absolute file rows.
Empty batches consume no chunk budget. An empty selection returns typed empty vectors. Use Apache
Arrow 21.2.0 or later and share the Arrow instance between the loader and the uploader.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {ParquetDatasetSource, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> ParquetDatasetFile} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@loaders.gl/tables/parquet/bundled'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {PartitionedTableScan} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/geospatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> files</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> readonly</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ParquetDatasetFile</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> source</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ParquetDatasetSource</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(files);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">try</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> ingress</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> PartitionedTableScan</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    source,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    columns: {population: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    query: {bbox: [</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">125</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">32</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">114</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">42</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], partitions: {year: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2024</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2025</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  });</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> uploaded</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> ingress.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">upload</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  try</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> population</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importGPUVector</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'population'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, uploaded.columns.population);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> validity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importGPUVector</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'population-validity'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, uploaded.validity.population);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">    // Attach a chunk-capable consumer and await its final submission before destroying the upload.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  } </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">finally</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    uploaded.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">destroy</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">finally</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> source.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">close</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<h3 id="partitionedtablescan-parameters"><code>PartitionedTableScan</code> parameters</h3>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>source</code></td>
<td>Caller-owned <code>ParquetDatasetSource</code> or compatible ordered scan. Each nonempty batch must carry loaders.gl file and row provenance. The caller closes the source.</td>
</tr>
<tr>
<td><code>columns</code></td>
<td>One to 64 top-level Arrow Float32, Int32 or Uint32 columns, or two- to four-component fixed-size lists of those scalar types. Match scalar types with <code>float32</code>, <code>sint32</code> or <code>uint32</code> and lists with the corresponding vector format.</td>
</tr>
<tr>
<td><code>query</code></td>
<td>Optional <code>bbox</code>, <code>partitions</code>, <code>geometryColumn</code>, <code>predicate</code>, <code>batchSize</code>, <code>fileConcurrency</code> and <code>signal</code>. The default batch size is 65,536 rows.</td>
</tr>
<tr>
<td><code>maximumResidentBytes</code></td>
<td>Combined value, validity and source-row buffer payload budget. Defaults to 256 MiB. Loader decode storage and graph scratch have their own limits.</td>
</tr>
<tr>
<td><code>maximumChunks</code></td>
<td>Maximum number of nonempty batches, from 1 to 32,768. Defaults to 32,768.</td>
</tr>
</tbody>
</table>
<p>The adapter delegates filtering to the source. Missing descriptor bounding boxes or partition
keys keep a file eligible. Explicit null partition values are compared with the accepted values.
The source determines how file statistics and row coverings apply, including axis order and
longitude wrapping. Retained rows may include conservative bounding-box or partition candidates.</p>
<p><code>uploaded.chunks</code> records the file ID, provider index, row-group index, original partition
values when present, and the dense row offset and count for each chunk in the current scan.
Each row in <code>sourceRows</code> stores an absolute file row as two uint32 words, low word first.
Reconstruct it as <code>low + high * 2**32</code>, exact through <code>Number.MAX_SAFE_INTEGER</code>. Pair that
row with the chunk's <code>datasetFileId</code> within the scan. The identity scope is <code>'scan-local'</code>.
Cross-scan joins require unique file IDs backed by stable descriptors or immutable URIs.
The adapter rejects overlapping or out-of-order file rows and conflicting file IDs.</p>
<p>Upload completion publishes the whole snapshot. Failure or cancellation releases unpublished
buffers. Keep a successful upload alive through the last submission that borrows its vectors,
then call <code>destroy()</code>. The logical row limit is 4,294,967,294, and each chunk must fit the
device's per-buffer and storage-binding limits. The loader decodes the Arrow batches before
upload. The framed GPU page decode path is described under <a href="#gpugeoparquettable">GPUGeoParquetTable</a>.</p>
<h2 id="mesharrowingress"><code>MeshArrowIngress</code></h2>
<p>{/* lens:MeshArrowIngress */}</p>
<p>Use the loaders.gl 5.0.3 <code>convertGLTFToMeshArrow(parsedScene)</code> result to prepare a static glTF
scene. The host adapter writes to imported views through <code>upload</code>, outside <code>graph.add</code>.
<code>ingress.geometries</code> lists the reusable source primitives. Each record includes <code>meshIndex</code>,
<code>primitiveIndex</code>, <code>vertexCount</code>, triangle <code>count</code> and <code>hasNormals</code>. Each record in
<code>ingress.placements</code> has its own <code>nodeIndex</code>, <code>nodePath</code> and column-major affine <code>worldMatrix</code>.
Several placements can point to the same <code>geometryIndex</code>. Finite zero-scale placements are retained.</p>
<h3 id="parameters">Parameters</h3>
<table>
<thead>
<tr>
<th>Call</th>
<th>Inputs and ownership</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>new MeshArrowIngress(scene, id?)</code></td>
<td>Supply the converted Mesh Arrow scene. <code>id</code> defaults to <code>mesh-arrow-ingress</code>. Construction snapshots each primitive and placement.</td>
</tr>
<tr>
<td><code>ingress.upload(graph, outputs, resolveBuffer)</code></td>
<td>Supply one caller-owned imported mesh port per geometry, in geometry order. The resolver maps its graph handles to live <code>COPY_DST</code> buffers.</td>
</tr>
</tbody>
</table>
<p>Use the primitive-local Cartesian frame for each port. Allocate packed <code>float32x3</code> positions and
<code>uint32x3</code> triangle rows. Supply packed <code>float32x3</code> normals exactly when <code>hasNormals</code> is true.
Optional <code>vertexSourceRows</code> and <code>triangleSourceRows</code> receive the zero-based row in that primitive.
Provide the six one-row <code>uint32</code> views <code>vertexCount</code>, <code>requiredVertexCount</code>, <code>count</code>,
<code>requiredCount</code>, <code>overflow</code> and <code>complete</code>. Upload preflights all destinations for sufficient
capacity, buffer lifetime, graph and device ownership, and disjoint ranges, including through
different wrappers of one native allocation. It copies the live prefixes, sets both pairs of live
and required counts equal, writes <code>overflow = 0</code> and <code>complete = 1</code>, and returns the borrowed mesh
descriptors. Keep those buffers alive and order their use and reuse around GPU submissions.</p>
<p>The input topology is <code>triangle-list</code>, with mode <code>4</code> when present. Position and optional normal
columns must be non-null, finite <code>FixedSizeList&#x3C;Float32, 3></code> with no normalized or deferred
attribute transforms. Indexed input uses a <code>List&#x3C;Uint32></code> only in row zero, with indices in the
vertex domain. Unindexed input receives sequential indices. Vertex rows are limited by the
unsigned 32-bit count, and the scalar index count must be divisible by three and no greater than
<code>2,147,483,647</code>. Device and caller allocation limits also apply. The adapter transfers positions,
triangles and optional normals. Additional channels, materials and tiled content are outside
this interface.</p>
<p>{/* Lens coverage deferred to a mesh I/O scenario and record. Upload is a host adapter with no command nodes. */}</p>
<h2 id="exportgpuindexedmeshtoobj"><code>exportGPUIndexedMeshToOBJ</code></h2>
<p>Pass the submitted mesh and its graph with <code>{resolveBuffer}</code>. Keep the mesh and buffers alive and
stable until the promise resolves. Positions, triangles, optional normals and status must resolve to
live imported <code>COPY_SRC</code> or <code>MAP_READ</code> buffers. Export requires <code>complete = 1</code>, <code>overflow = 0</code> and
no reported smoothing iteration exhaustion. Only the live geometry prefixes are read. Vertex and
normal values must be finite and face indices must address the live vertex prefix. The same signed
32-bit scalar index-count limit applies. Concurrent calls through this adapter serialize direct
mappings per physical buffer.</p>
<p>Optionally pass <code>worldMatrix</code> to bake one placement. Supply a finite column-major affine matrix
with last row <code>[0, 0, 0, 1]</code>. If <code>A</code> is its linear part, <code>det(A)</code> must be finite and
<code>abs(det(A)) / maxAbsCoefficient^3</code> must be at least <code>16 * Number.EPSILON</code>, with or without vertex
normals. Positions use float64 arithmetic. Nonzero normals use the normalized inverse transpose.
A reflection swaps the last two indices of each face to preserve the source front side. With no
matrix, the writer uses the stored XYZ order. Vertex and face row order are preserved. OBJWriter
encodes one-based face and normal references. A mesh with zero live faces emits no face records.
The result is an <code>ArrayBuffer</code> containing positions, optional normals and faces. Coordinate
metadata, source rows, reusable placements and materials remain with the caller.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GLTFWithBuffers} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@loaders.gl/scene/gltf'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {convertGLTFToMeshArrow} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@loaders.gl/scene/gltf/mesh-arrow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUIndexedMeshPort} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  MeshArrowIngress,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  exportGPUIndexedMeshToOBJ,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> MeshBufferResolver</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/geospatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parsedScene</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GLTFWithBuffers</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> resolveBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> MeshBufferResolver</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> ingress</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> MeshArrowIngress</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">convertGLTFToMeshArrow</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(parsedScene));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Allocate outputs using ingress.geometries and import their buffers into graph.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> outputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> readonly</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUIndexedMeshPort</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> meshes</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> ingress.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">upload</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, outputs, resolveBuffer);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> placement</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> ingress.placements[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> obj</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> exportGPUIndexedMeshToOBJ</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, meshes[placement.geometryIndex], {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  resolveBuffer,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  worldMatrix: placement.worldMatrix</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span></code></pre>
<h2 id="gpupointbuffer"><code>GPUPointBuffer</code></h2>
<p>Writes <code>verticesPerRing</code> vertex offsets per point, with bearing <code>2 pi v / verticesPerRing</code>
clockwise from north. Geographic offsets are degrees of longitude and latitude, so a consumer holding
float64 centers adds them without losing the float32 precision of a small radius. The radius is a
per-frame parameter. In planar mode both radius and offsets use the input XY unit. In geographic
mode centers are longitude/latitude degrees, radius is metres, and offsets are degrees. The
spherical formula uses <code>GPU_POINT_BUFFER_EARTH_RADIUS_METERS = 6371008.8</code>. For radii above 10 km,
the kernel computes the latitude offset from the destination's horizontal projection. This
preserves precision for small latitude changes, including eastward and westward vertices on large
rings. The contributor exposes a frozen <code>props</code> snapshot for ring resolution, spatial context and
view bindings. The radius can be updated by writing to the borrowed <code>parameters</code> view's buffer.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {createTransientView, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCommandGraph, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSpatialContext} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUPointBuffer,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUPointBufferParameterValues</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/geospatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> points</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// longitude/latitude degrees</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> offsets</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> createTransientView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'buffer-offsets'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, points.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> *</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 32</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> radiusParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'buffer-radius'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUPointBufferParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">250</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// metres</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sphericalContext</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialContext</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  coordinateSpace: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'longitude-latitude'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, metric: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'great-circle'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, units: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'meters'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// For planar XY, use this context with radius and offsets in the native XY unit:</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> planarContext</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialContext</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  coordinateSpace: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'planar'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, metric: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'native'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, units: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'native'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPointBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    points, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GraphDataView&#x3C;'float32x2'></span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    parameters: radiusParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    offsets, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GraphDataView&#x3C;'float32x2'>, verticesPerRing rows per point</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    verticesPerRing: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">32</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    spatialContext: sphericalContext</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// On later frames: radiusParameters.write(getGPUPointBufferParameterValues(newRadiusMeters)).</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Destroy the compiled graph before radiusParameters.destroy().</span></span></code></pre>
<p>Supply <code>spatialContext</code> at construction. A planar context may declare <code>units: 'meters'</code> when XY
itself is in metres. A geographic context may omit <code>sphereRadius</code> or specify exactly 6371008.8
metres and uses the great-circle metric in metres.</p>
<p>Antimeridian wrapping is left to the consumer, which must wrap <code>center longitude + offset</code> into
[-180, 180]. Latitude offsets are clamped so that <code>center + offset</code> stays within [-90, 90].</p>
<p>{/* parameters: GPUPointBuffer generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpupointbuffer-parameters"><code>GPUPointBuffer</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/geospatial-analysis</code>: <code>GPUPointBuffer</code>.</p>
<ul>
<li>Packer: <code>getGPUPointBufferParameterValues(radius)</code>, writes <code>GPU_POINT_BUFFER_PARAMETER_LENGTH</code> (2) <code>float32</code> values.
<ul>
<li><code>radius</code> (<code>number</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="geographic-viewport-bounds">Geographic viewport bounds</h2>
<p><code>getGeographicViewportBounds(positionBatches, positionSize: 2 | 3)</code> returns
<code>[west, south, east, north] | null</code>, in degrees. Size 2 reads every XY pair; size 3 reads every
XYZ triple and ignores Z. Each batch length must be a multiple of the declared size. Empty
input returns <code>null</code>. XY must be finite and longitudes canonical in [-180, 180].</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {getGeographicViewportBounds} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/geospatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> bounds</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGeographicViewportBounds</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">20</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">11</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">21</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">12</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">22</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)], </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Geometry envelope: [10, 20, 12, 22]; returned viewport bounds: [9.9, 19.9, 12.1, 22.1].</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> emptyBounds</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGeographicViewportBounds</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([], </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// null</span></span></code></pre>
<p>Viewport bounds include a 5% margin on each axis, at least a float32 relative epsilon, clipped
to longitude [-180, 180] and latitude [-90, 90]. They are not an unpadded geometry envelope.
Pass the position size explicitly for all batches. For continuous longitude branches or a compact
antimeridian fit, use <code>getGeographicViewportFit(batches, size)</code> and its center/span output.</p>
<h2 id="a5-point-lookup">A5 point lookup</h2>
<p>Use <code>computeA5PointToCellOnCPU(positions, {resolution, mask})</code> from
<code>@luma-contributors/analysis/geospatial-analysis</code>. It accepts packed <code>Float32Array</code> or
<code>Float64Array</code> longitude/latitude pairs in degrees and returns one little-endian <code>uint32x2</code>
key and one <code>uint32</code> validity word per row. Longitude must lie in [−180°, 180°] and latitude
in [−90°, 90°]. A masked, nonfinite or out-of-range row writes zero for both outputs. The
optional spatial context accepts WGS84 datum aliases. The A5 0.8.0 binary64 reference
chooses faces, quintants and boundaries at resolution 0–29. The row limit is 1,048,576.</p>
<h3 id="cpua5pointtocelloperation"><code>CPUA5PointToCellOperation</code></h3>
<p><code>CPUA5PointToCellOperation</code> accepts a named packed <code>float32x2</code> position input, optional named
<code>uint32</code> mask, <code>rowCount</code>, and <code>output: {cells, validity}</code> destination names. The mixed
executor materializes GPU-resident inputs for CPU lookup and uploads keys for downstream
GPU consumers. Use <code>GPUCellGeometry</code> with <code>family: 'a5'</code> for centres and boundaries.
A5 topology and A5 1.x keys remain open.</p>
<h2 id="gpua5pointtocell"><code>GPUA5PointToCell</code></h2>
<p>Import <code>GPUA5PointToCell</code> from <code>@luma-contributors/analysis/geospatial-analysis</code> to
classify GPU-resident positions into A5 0.8 cells. The outputs have one key,
validity word and flag per input row.</p>
<h3 id="gpua5pointtocell-parameters"><code>GPUA5PointToCell</code> parameters</h3>
<ul>
<li><code>positions</code> is a packed <code>float32x2</code> view of 0–1,048,576 WGS84 longitude/latitude
pairs in degrees. Longitude spans −180° to 180° and latitude spans −90° to 90°,
inclusive.</li>
<li><code>resolution</code> is an integer from 0 to 29. Resolution 29 is the last globally
uniform A5 0.8 layout.</li>
<li><code>spatialContext</code> defaults to WGS84 longitude/latitude. A supplied datum must
identify WGS84 (EPSG:4326).</li>
<li>Optional <code>mask</code> is an equal-length packed <code>uint32</code> view. Nonzero selects the row.</li>
<li><code>output</code> holds caller-owned views. Use packed <code>uint32x2</code> for <code>cells</code> and packed
<code>uint32</code> for <code>validity</code> and <code>flags</code>, each with the same length as <code>positions</code>.
Supply one-row <code>uint32</code> views for <code>output.status.invalidCount</code>,
<code>output.status.unresolvedCount</code> and <code>output.status.complete</code>.</li>
</ul>
<p>Position and mask values can change between submissions. Resolution, spatial
context, row count, view layouts and port presence are fixed at construction.
Packed-view validation errors identify the contributor, operation ID and port path.</p>
<p>A resolved row has validity 1 and its native A5 0.8 key in low-word, high-word
order. All other rows have validity 0 and two <code>0xffffffff</code> words in the key.
The row flags are mutually exclusive.</p>
<table>
<thead>
<tr>
<th>Flag</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td>0</td>
<td>Resolved</td>
</tr>
<tr>
<td>1</td>
<td>Masked</td>
</tr>
<tr>
<td>2</td>
<td>Selected with a nonfinite or out-of-range coordinate</td>
</tr>
<tr>
<td>4</td>
<td>Selected and in range, with an unresolved cell assignment</td>
</tr>
</tbody>
</table>
<p><code>invalidCount</code> counts flag 2 and <code>unresolvedCount</code> counts flag 4.
<code>complete = 1</code> means every selected, in-range point has a key. Check
<code>invalidCount</code> separately for rejected coordinates.</p>
<p>The lookup maps WGS84 geodetic latitude to the authalic sphere, scores 12 faces and
up to five quintants, then searches at most 50 local candidates when checking
pentagon containment. It uses the published <code>dggs</code> and integer <code>fp64</code> shader
modules and the <a href="https://github.com/felixpalmer/a5/tree/v0.8.0/modules">A5 0.8 projection and tiling</a>.
The local search stays within one face and quintant. Near ties, pentagon edges
and rows that need a reflected-face or cross-quintant search can be unresolved.
Exact poles resolve to polar base faces at resolution 0 and are unresolved at
deeper resolutions. Use <code>computeA5PointToCellOnCPU</code> for the binary64 reference's
boundary and fallback choices.</p>
<p>For a nonempty batch, pass <code>output.cells</code> to <code>GPUA5CellAggregation</code> as <code>cells</code>
and <code>output.validity</code> as <code>mask</code>, using the same resolution. The table represents
resolved points. Lookup status tracks input coverage, while aggregation status
tracks acceptance and capacity at the aggregation stage. An empty batch reports
zero invalid and unresolved rows and <code>complete = 1</code>. For that batch, skip
aggregation and return an empty cell table. If exposing table status, report
<code>complete = 1</code> and zero for <code>count</code>, <code>requiredCount</code>, <code>invalidCount</code> and <code>overflow</code>.</p>
<h3 id="gpua5pointtocelloperation"><code>GPUA5PointToCellOperation</code></h3>
<p>The named operation takes graph value names for <code>positions</code>, optional <code>mask</code>,
and every destination in <code>output</code>. Supply <code>rowCount</code> to declare the input, key,
validity and flag lengths. For nonempty batches, use the same named key and
validity values as <code>cells</code> and <code>mask</code> for <code>GPUA5CellAggregationOperation</code>.</p>
<p>{/* lens:GPUA5PointToCell */}</p>
<h2 id="gpua5cellaggregation"><code>GPUA5CellAggregation</code></h2>
<p>Supply a single packed <code>uint32x2</code> view of native A5 0.8 keys and their <code>resolution</code> (0–29).
An optional packed <code>uint32</code> <code>mask</code> keeps nonzero rows. An optional packed <code>float32</code> <code>values</code>
view enables any of <code>output.sum</code>, <code>output.minimum</code> and <code>output.maximum</code>. Aggregation excludes
malformed or wrong-resolution keys, masked rows and rows with a nonfinite supplied value.</p>
<p>Each caller-owned per-cell view holds exactly <code>cellCapacity</code> rows. The input and capacity
each accept 1–1,048,576 rows, subject to device limits. Stable sorting on both key words, a
run-start scan and fixed-order reductions publish distinct cells in ascending unsigned key
order with exact <code>uint32</code> <code>rowCount</code> values. Unused rows are zero. A float32 sum can overflow
on large finite inputs.</p>
<table>
<thead>
<tr>
<th>Status view</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>count</code></td>
<td>Number of written cell rows.</td>
</tr>
<tr>
<td><code>requiredCount</code></td>
<td>Number of distinct accepted cells before truncation.</td>
</tr>
<tr>
<td><code>overflow</code></td>
<td>One if capacity dropped cells.</td>
</tr>
<tr>
<td><code>invalidCount</code></td>
<td>Number of excluded input rows, including masked rows.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>One if the output contains every accepted cell.</td>
</tr>
</tbody>
</table>
<p>Supply all five one-row <code>uint32</code> views. On overflow, the lowest unsigned keys keep their full
per-cell statistics. Resolution, capacity and port presence are fixed when the graph is built.
Buffer contents can change on each submission.</p>
<h3 id="gpua5cellaggregationoperation"><code>GPUA5CellAggregationOperation</code></h3>
<p>In a mixed graph, use <code>GPUA5CellAggregationOperation</code> with named inputs and destinations.
For nonempty lookup batches, pass the CPU or GPU lookup's <code>output.cells</code> to
<code>cells</code> and its <code>output.validity</code> to <code>mask</code>.</p>
<p>{/* lens:GPUA5CellAggregation */}</p>
<h2 id="dggs-json-zone-data">DGGS-JSON zone data</h2>
<p><code>createA5DGGSJSON</code> and <code>createOGCHealpixDGGSJSON</code> accept exact bigint keys or little-endian
aggregation readback and numeric property columns aligned to the live keys. Readback that reports
capacity loss, unresolved work or an incomplete certificate throws. Keys must be unique and
belong to the chosen ancestor at the requested depth. Each property has one entry per descendant,
with <code>null</code> for missing or nonfinite data. Each document has one depth and up to 1,048,576 slots
per property.</p>
<p>For A5, supply a DGGRS definition URI with native A5 0.8 hexadecimal zone IDs and ascending
unsigned key order. A resolution-zero face has five children. Subsequent refinements have four.
The exporter serializes the parsed URI with escapes.</p>
<p>For OGC HEALPix, use <code>getWGS84AuthalicLatitude</code> to convert geodetic latitude before HEALPix
indexing. Pass <code>latitudeModel: 'WGS84-authalic'</code> and use keys indexed on that latitude model at
the zero-degree prime meridian. Set <code>scheme</code> to <code>'nested'</code> or <code>'uniq'</code>. The <code>ancestor</code> is
always a nested key. The exporter remaps root IDs and emits Annex B.8 text ZIRS and scanline
order. Ancestor orders 0–25 use text levels A–Z. Cell order is at most 26 and at most ten
levels finer than the ancestor. <a href="https://docs.ogc.org/is/21-038r1/21-038r1.html">OGC API – DGGS Part 1, Annex B.8</a></p>
<p>OGC Requirement 24F specifies <code>null</code> for missing slots. The published schema uses
<code>type: "number"</code> with <code>nullable: true</code> for data items. Draft 2020-12 validators enforce the
numeric type on those items and reject sparse packets with <code>null</code>. Dense finite packets and
sparse packets have separate tests for the numeric item rule and the required missing-value
representation. Full-document validation is a separate qualification.
<a href="https://docs.ogc.org/is/21-038r1/21-038r1.html#_req_data-json_content">OGC Requirement 24</a> ·
<a href="https://github.com/opengeospatial/ogcapi-discrete-global-grid-systems/blob/master/core/schemas/dggs-json/dggs-json.json">Published DGGS-JSON schema</a></p>
<h2 id="gpuadaptives2predicatefilter"><code>GPUAdaptiveS2PredicateFilter</code></h2>
<p>Import the filter from <code>@luma-contributors/analysis/geospatial-analysis</code>. Each of <code>first</code>,
<code>second</code> and <code>third</code> is a packed <code>GraphDataView&#x3C;'float32x3'></code> with the same 1–262,144 rows.
Supply <code>fourth</code> only for <code>predicate: 'crossing'</code>. Directions represent longitude and latitude
as finite nonzero xyz vectors with each component in [-1, 1]. Unit length is optional. The
spatial context uses longitude/latitude with great-circle edges.</p>
<p>For <code>'orientation'</code>, the predicate is the sign of <code>dot(cross(first, second), third)</code>. For
<code>'crossing'</code>, <code>first</code>–<code>second</code> and <code>third</code>–<code>fourth</code> are the two minor arcs. A proper interior
crossing has relation 1. Disjoint arcs, touches, overlaps, and coincident or antipodal
endpoints have relation 0.</p>
<p>The filter writes one <code>sint32</code> band code per row to the caller-owned <code>output</code>. Certified
orientation signs are -1 and 1. Certified crossing relations are 0 and 1. Code 2 requests a
CPU recheck. Code 3 marks an invalid direction. The filter uses a float32 determinant band of
<code>2 ** -17</code>. A certified sign contradiction resolves a crossing pair as disjoint even if
another determinant falls inside the band.</p>
<p>{/* lens:GPUAdaptiveS2PredicateFilter */}</p>
<h3 id="adaptive-predicate-operation-forms">Adaptive predicate operation forms</h3>
<p>Add the stages returned by <code>createAdaptiveS2PredicateOperations(props)</code> to a mixed <code>GPUGraph</code>
in returned order. Set <code>rowCount</code> to the common length of the direction columns. Give <code>band</code>
an unused logical graph value name and use distinct output
names for <code>relation</code>, <code>validity</code>, <code>status.uncertainCount</code> and <code>status.invalidCount</code>. The mixed
executor materializes the band vector and can read back GPU-resident input directions. The
CPU stage rechecks uncertain rows with guarded float64 determinants and uses exact dyadic
arithmetic when float64 still cannot certify a sign.</p>
<h3 id="cpuadaptives2predicateoperation"><code>CPUAdaptiveS2PredicateOperation</code></h3>
<p>For CPU-only execution, add <code>new CPUAdaptiveS2PredicateOperation(props)</code> with the same input
and final output names and omit <code>band</code>. <code>computeAdaptiveS2PredicatesOnCPU(predicate, input)</code>
accepts packed <code>Float32Array</code> direction columns and returns <code>Int32Array</code> <code>relation</code>,
<code>Uint32Array</code> <code>validity</code>, and two one-row <code>Uint32Array</code> status values. An invalid row has
relation 0 and validity 0. <code>uncertainCount</code> includes exact degeneracies that reach the resolver.
The CPU and mixed paths can report different fallback counts near the band boundary while
producing the same relation and validity.</p>
<h3 id="symbolic-s2-orientation-and-crossing">Symbolic S2 orientation and crossing</h3>
<p>Set <code>signConvention: 's2-symbolic'</code> at construction in <code>createAdaptiveS2PredicateOperations</code>
or <code>CPUAdaptiveS2PredicateOperation</code>, or pass <code>'s2-symbolic'</code> as the optional third argument
of <code>computeAdaptiveS2PredicatesOnCPU</code>. The default, <code>'geometric'</code>, returns zero for exact
coplanar orientations and tests strict minor-arc crossings on the supplied directions.</p>
<p>An unsupported convention raises <code>AnalysisValidationError</code> with code <code>INVALID_OPTION</code>,
path <code>signConvention</code>, the supplied value in <code>received</code>, and both accepted conventions
in <code>expected.values</code>.</p>
<p>On a CPU fallback row, symbolic mode resolves an exact zero determinant between distinct
points using S2's coordinate perturbation. It orders the supplied binary32 xyz triples
lexicographically. Equal triples, including signed-zero variants, still give orientation
zero. Cycling the points preserves the orientation sign and swapping two reverses it.
Opposite directions are distinct, and positive rescaling can change a tie because the
rule uses the supplied coordinates. Every nonzero exact determinant keeps its sign.</p>
<p>Symbolic crossing tests the interiors of the perturbed arcs. Shared vertices and duplicate
edge endpoints give relation 0. Four distinct coplanar vertices can give relation 1, and
distinct antipodal endpoints select an arc under the same perturbation. Use geometric mode
for proper interior crossings of the original minor arcs.</p>
<p>Both conventions use the same input limits, validity rules and status counts on a given
execution path. The standalone GPU filter emits the same band codes in either mode.
A certified sign contradiction still rules out a crossing even when another determinant
is uncertain. The mixed executor materializes the band and any GPU-resident directions
needed by the CPU resolver.</p>
<p><a href="https://github.com/google/s2geometry/blob/master/src/s2/s2predicates.h">S2 orientation</a> ·
<a href="https://github.com/google/s2geometry/blob/master/src/s2/s2edge_crossings.h">S2 edge crossing</a>.</p>
<h2 id="cpus2coveringminimizationoperation"><code>CPUS2CoveringMinimizationOperation</code></h2>
<p>Minimize one complete S2 cell union using named graph values in
<code>CPUS2CoveringMinimizationOperation</code> or packed arrays in
<code>computeS2CoveringMinimizationOnCPU(input, options)</code>, both from
<code>@luma-contributors/analysis/geospatial-analysis</code>.</p>
<p>Provide low/high words as packed <code>uint32x2</code> <code>input.cells</code>, one <code>uint32x2</code> <code>input.counts</code> row
(<code>[written, required]</code>), and one legacy <code>uint32</code> <code>input.status</code> word. These can come from
<code>GPUS2PolygonCoveringOperation</code> or a <code>GPUS2CapCoveringOperation</code> with <code>capCount: 1</code>. For a
caller-prepared union supply matching counts and a zero status. <code>inputCapacity</code> is 1–65,536,
<code>maximumCellCount</code> is 0–65,536, and <code>minimumLevel</code> is 0–30 with a default of 0. Only the live
input prefix is inspected. Nonzero producer status, mismatched counts or counts above the
input capacity set <code>inputIncomplete = 1</code>. Malformed live IDs and IDs shallower than
<code>minimumLevel</code> increment <code>invalidCount</code>. Both conditions suppress the output.</p>
<p>Both modes remove duplicates and covered descendants, then replace complete groups of four
siblings with their parent. Exterior mode can also promote incomplete descendant groups. It
tries deeper ancestors first and ascending cell ID at each level. Each promotion can add
area, sets <code>approximation = 1</code> when used, and collapses newly formed sibling quartets before
testing the budget again. Interior mode uses only union-preserving merges.</p>
<p>The result is sorted, disjoint, and zero-padded through <code>maximumCellCount</code>. <code>requiredCount</code>
counts the selected cover before the final capacity clamp. On overflow, <code>count</code> describes the
available prefix, <code>overflow = 1</code> and <code>complete = 0</code>. An incomplete exterior prefix can leave
input cells uncovered. <code>complete = 1</code> certifies that the exterior union contains the supplied
union or that the interior union equals it. The producer's guarantee governs the original
region. Graph status destinations are seven one-row <code>uint32</code> values. The standalone function
exposes the same seven fields as numbers.</p>
<p>See the <a href="https://s2geometry.io/devguide/s2cell_hierarchy">S2 cell hierarchy</a> and
<a href="https://github.com/google/s2geometry/blob/master/src/s2/s2predicates.h">S2 predicate definitions</a>.</p>
<h2 id="gpus2coveringminimization"><code>GPUS2CoveringMinimization</code></h2>
<p>{/* lens:GPUS2CoveringMinimization */}</p>
<p>Import from <code>@luma-contributors/analysis/geospatial-analysis</code> and add
<code>new GPUS2CoveringMinimization(props)</code> to a GPU command graph with caller-owned views.
This reference route uses the integer S2 hierarchy across all six faces. It sorts packed
keys on the GPU and uses a single ordered lane over at most 4,096 input rows and 30 parent
levels. The command-node estimate is at most 165 with a positive output capacity. The
stopping rule stays on the GPU.</p>
<p>Both modes remove duplicates and covered descendants and merge complete sibling quartets
down to <code>minimumLevel</code>. When the normalized union exceeds the budget in exterior mode,
the contributor promotes groups of at least two cells, deepest parent first and then by
ascending unsigned parent CellId within a level. Newly completed quartets merge in
Hilbert sibling order before the next budget check. Exterior promotion can add coverage.
Interior mode uses only exact normalization. Region-aware optimal covering remains open.</p>
<h3 id="parameters-1">Parameters</h3>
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
<td>Optional graph node prefix. Defaults to <code>'s2-covering-minimization'</code>.</td>
</tr>
<tr>
<td><code>mode</code></td>
<td>Required. <code>'exterior'</code> permits greedy promotion. <code>'interior'</code> preserves the union during normalization.</td>
</tr>
<tr>
<td><code>inputCapacity</code></td>
<td>1–4,096 packed input rows.</td>
</tr>
<tr>
<td><code>maximumCellCount</code></td>
<td>0–65,536 output rows. Also sets the cell budget.</td>
</tr>
<tr>
<td><code>minimumLevel</code></td>
<td>0–30, default 0. Bounds promotion and validation of live input IDs.</td>
</tr>
<tr>
<td><code>input</code></td>
<td><code>cells</code> is packed <code>uint32x2</code> with low/high words. <code>counts</code> is one <code>uint32x2</code> row <code>[written, required]</code>. <code>status</code> is one legacy producer <code>uint32</code> word. Use matching counts and zero status for a caller-prepared union.</td>
</tr>
<tr>
<td><code>output</code></td>
<td><code>cells</code> is packed <code>uint32x2</code> with exactly <code>maximumCellCount</code> rows. <code>status</code> supplies the seven one-row <code>uint32</code> destinations below.</td>
</tr>
</tbody>
</table>
<p>Only the written prefix participates, and its rows can arrive in any order. The
contributor preserves the input words. View lengths and options are fixed at construction.
Buffer contents can change on replay. Writable outputs must be disjoint from inputs and
from each other. The seven status views also require disjoint aligned binding ranges
because one dispatch binds them together. Cells and status may occupy adjacent bytes of
the same buffer because separate dispatches publish them. The status dispatch requires
eight storage buffer bindings including its internal result buffer.</p>
<table>
<thead>
<tr>
<th>Status field</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>count</code></td>
<td>Rows written. The disjoint ascending CellId prefix is followed by zero padding.</td>
</tr>
<tr>
<td><code>requiredCount</code></td>
<td>Selected cell count before clipping to the output budget.</td>
</tr>
<tr>
<td><code>overflow</code></td>
<td>Capacity clipped the selected cells.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>A valid, untruncated result. The exterior union contains the input union, or the interior union equals it.</td>
</tr>
<tr>
<td><code>approximation</code></td>
<td>Exterior promotion was used.</td>
</tr>
<tr>
<td><code>inputIncomplete</code></td>
<td>The producer signaled failure, counts disagreed, or the written count exceeded input capacity.</td>
</tr>
<tr>
<td><code>invalidCount</code></td>
<td>Malformed live IDs or IDs shallower than <code>minimumLevel</code> on a complete input.</td>
</tr>
</tbody>
</table>
<p>Incomplete producer evidence or invalid live IDs suppress all output cells. An exterior
overflow prefix may omit input coverage even if promotion added coverage elsewhere.
Any claim about the original region depends on the producer's guarantee.</p>
<h2 id="gpus2coveringminimizationoperation"><code>GPUS2CoveringMinimizationOperation</code></h2>
<p>Use the same subpath and option names for the resident <code>GPUGraph</code> operation. Pass
logical graph value names in <code>input.cells</code>, <code>input.counts</code>, <code>input.status</code>,
<code>output.cells</code>, and the seven <code>output.status</code> destinations. The operation exposes the
cell result as the <code>minimizedCells</code> port, including a zero-row result when the budget
is zero. The GPU input capacity is 1–4,096 rows. The
<a href="#cpus2coveringminimizationoperation"><code>CPUS2CoveringMinimizationOperation</code></a> uses the
same options and port names and accepts up to 65,536 input rows.</p>
<h2 id="related-pages">Related pages</h2>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis">GPU Spatial Analysis</a></li>
<li><a href="https://luma.gl/docs/api-reference/experimental/gpu-project">luma.gl GPU Project</a></li>
<li><a href="https://luma.gl/docs/api-reference/experimental/geospatial">luma.gl geospatial kernels</a></li>
</ul>`};export{e as default};