var e={slug:`api/gpu-raster/expansion-lenses`,title:`Raster operation recordings`,html:`<h1 id="raster-operation-recordings">Raster operation recordings</h1>
<p><a id="expansion-computation-lenses"></a></p>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>.</p>
<p>These executable examples use an explicit synthetic 3 × 3 grid. Each graph runs the named public contributor and records real GPU inputs and outputs. The graph rung exposes procedural stages and completeness evidence.</p>
<h2 id="recordings-by-task">Recordings by task</h2>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-raster/expansion#morphology-and-surface-preparation">Raster morphology and surface preparation</a>: reconstruction, holes, skeletons, rank and medial axis.</li>
<li><a href="/luma-contributors/docs/api/gpu-raster/expansion#costs-and-travel">Cost surfaces and travel</a>: directed walking costs.</li>
<li><a href="/luma-contributors/docs/api/gpu-terrain/expansion-lenses">Terrain hydrology</a>: downstream distance and compact stream reaches.</li>
<li><a href="/luma-contributors/docs/api/gpu-raster/expansion#geometry-and-coverage">Geometry and coverage</a>: fractional coverage and polygon integration.</li>
<li><a href="/luma-contributors/docs/api/gpu-raster/tile-reprojection">Reprojection</a>: resident tile assembly, sampling and validity.</li>
<li><a href="#flow-diagnostics-recordings">Flow diagnostics</a>: ridge, particle and streamline recordings, plus separate flow-map/FTLE catalog examples.</li>
</ul>
<p>Historical capability IDs and class fragments below remain stable.</p>
<h2 id="gpurasterfillnodata">GPURasterFillNoData</h2>
<p><a href="/luma-contributors/docs/api/gpu-raster/fill-nodata">Inputs, outputs and limits</a>.</p>
<p>{/* lens:GPURasterFillNoData */}</p>
<p>Disk search uses original valid donors only; nearest or inverse-distance weighted interpolation preserves observed samples.</p>
<p><a href="/luma-contributors/fn/fill-nodata">View Fill nodata (graph)</a></p>
<h2 id="gpurasterrankfilter">GPURasterRankFilter</h2>
<p><a href="/luma-contributors/docs/api/gpu-raster/expansion#morphology-and-surface-preparation">Inputs, outputs and limits</a>.</p>
<p>{/* lens:GPURasterRankFilter */}</p>
<p>Select sorted[min(floor(q*n),n-1)] from the finite square neighborhood; invalid centers remain invalid.</p>
<p><a href="/luma-contributors/fn/rank-filter">View Rank filter (graph)</a></p>
<h2 id="gpurasterfractionalcoverage">GPURasterFractionalCoverage</h2>
<p><a href="/luma-contributors/docs/api/gpu-raster/expansion#geometry-and-coverage">Inputs, outputs and limits</a>.</p>
<p>{/* lens:GPURasterFractionalCoverage */}</p>
<p>Coverage is polygon-cell intersection area divided by affine cell area, assembled from clipped triangles.</p>
<p><a href="/luma-contributors/fn/fractional-coverage">View Fractional coverage (graph)</a></p>
<h2 id="gpurasterfractionalzonalstatistics">GPURasterFractionalZonalStatistics</h2>
<p><a href="/luma-contributors/docs/api/gpu-raster/expansion#fractional-quantities">Inputs, outputs and limits</a>.</p>
<p>{/* lens:GPURasterFractionalZonalStatistics */}</p>
<p>Extensive totals sum value times fraction; density integrals additionally multiply cell area. Means divide weighted values by observed fractions.</p>
<p><a href="/luma-contributors/fn/fractional-zonal-statistics">View Fractional zonal statistics (graph)</a></p>
<h2 id="gpurasterreconstruction">GPURasterReconstruction</h2>
<p><a href="/luma-contributors/docs/api/gpu-raster/expansion#morphology-and-surface-preparation">Inputs, outputs and limits</a>.</p>
<p>Reconstruction accepts raster bands through the CPU/GPU operation wrappers; caller-owned geometry
and raster metadata remain explicit.</p>
<p>{/* lens:GPURasterReconstruction */}</p>
<p>Geodesic dilation iterates min(mask, neighborhood maximum) until a verified fixed point; erosion is the dual.</p>
<p><a href="/luma-contributors/fn/morphological-reconstruction">View Morphological reconstruction (graph)</a></p>
<h2 id="gpurasterfillholes">GPURasterFillHoles</h2>
<p><a href="/luma-contributors/docs/api/gpu-raster/expansion#morphology-and-surface-preparation">Inputs, outputs and limits</a>.</p>
<p>{/* lens:GPURasterFillHoles */}</p>
<p>Reconstruct boundary-connected background and complement it to fill enclosed background components.</p>
<p><a href="/luma-contributors/fn/fill-holes">View Fill holes (graph)</a></p>
<h2 id="gpurasterreprojection">GPURasterReprojection</h2>
<p><a href="/luma-contributors/docs/api/gpu-raster/expansion#gpurasterreprojection">Inputs, outputs and limits</a>.</p>
<p>{/* lens:GPURasterReprojection */}</p>
<p>Map destination centers through the inverse projection and source affine, then sample the supplied source support.</p>
<p><a href="/luma-contributors/fn/raster-reprojection">View Raster reprojection (graph)</a></p>
<h2 id="gpurasterwalkingcost">GPURasterWalkingCost</h2>
<p><a href="/luma-contributors/docs/api/gpu-raster/expansion#costs-and-travel">Inputs, outputs and limits</a>.</p>
<p>{/* lens:GPURasterWalkingCost */}</p>
<p>Directed least costs obey D(v)=min(D(v),min_u(D(u)+cost(u,v))); Tobler speed is 6 exp(-3.5 abs(slope+0.05)) km/hour.</p>
<p><a href="/luma-contributors/fn/walking-cost">View Walking cost (graph)</a></p>
<h2 id="gpurasterwatershedsegmentation">GPURasterWatershedSegmentation</h2>
<p>This example shows the default FIFO priority flood, which selects the smallest path maximum
elevation and breaks ties by discovery age.</p>
<p>{/* lens:GPURasterWatershedSegmentation */}</p>
<p>Priority flood selects the smallest path maximum elevation, breaking ties by FIFO discovery age.</p>
<p><a href="/luma-contributors/fn/watershed-segmentation">View Watershed segmentation (graph)</a></p>
<h2 id="gpurasterskeleton">GPURasterSkeleton</h2>
<p><a href="/luma-contributors/docs/api/gpu-raster/expansion#morphology-and-surface-preparation">Inputs, outputs and limits</a>.</p>
<p>{/* lens:GPURasterSkeleton */}</p>
<p>Zhang-Suen alternates two deletion phases preserving connectivity until no foreground cell changes.</p>
<p><a href="/luma-contributors/fn/skeleton">View Skeleton (graph)</a></p>
<h2 id="addroadextractionrecipe"><code>addRoadExtractionRecipe</code></h2>
<p>Call <code>addRoadExtractionRecipe(graph, props)</code> from <code>@luma-contributors/analysis/raster-analysis</code>
with a packed float32 road-probability band and its grid. Pack <code>thresholds</code> using
<code>getGPURoadExtractionThresholdValues({lowThreshold, highThreshold})</code>. Pack <code>parameters</code> using
<code>getGPURasterSkeletonNetworkParameterValues({grid, minimumSpurLength})</code>, including the matching
<code>cellSizeMode</code>, <code>spatialContext</code> and <code>localOrigin</code> when supplied. Both views can be updated between
submissions. The raster affine determines placement and row order. Coordinates are relative to
<code>localOrigin</code>. Use a zero spur length to disable pruning.</p>
<p>An eight-neighbour flood grows from valid cells at or above <code>highThreshold</code> through cells at or
above <code>lowThreshold</code>. Invalid, nodata, nonfinite and out-of-range probabilities are missing.
Square closing fills small gaps using clamped boundaries and preserves missing centres. The
skeleton stage thins the mask, contracts adjacent junction cells and removes short terminal
branches. Zhang–Suen thinning can erase isolated 2 × 2 blocks and some two-pixel-wide strokes,
even when it converges.</p>
<table>
<thead>
<tr>
<th>Setting</th>
<th>Accepted range or required capacity</th>
</tr>
</thead>
<tbody>
<tr>
<td>Raster cell count</td>
<td>1 to 262,144.</td>
</tr>
<tr>
<td>Thresholds</td>
<td><code>0 &#x3C;= lowThreshold &#x3C;= highThreshold &#x3C;= 1</code>.</td>
</tr>
<tr>
<td><code>closingRadius</code></td>
<td>0 to 8 pixels, default 1. Zero bypasses closing.</td>
</tr>
<tr>
<td><code>maximumHysteresisIterations</code></td>
<td>1 to 1,024, default 64.</td>
</tr>
<tr>
<td><code>maximumThinningIterations</code></td>
<td>1 to 1,024, default 64.</td>
</tr>
<tr>
<td><code>maximumIterations</code></td>
<td>0 to 64 spur-pruning rounds, default 8.</td>
</tr>
<tr>
<td>Skeleton nodes, undirected edges and vertices</td>
<td>Independent capacities from 1 up to one, four and eight times the cell count, respectively.</td>
</tr>
<tr>
<td>CSR offsets, neighbors and weights</td>
<td>Node capacity plus one offsets and exactly twice the undirected edge capacity neighbor and weight slots.</td>
</tr>
<tr>
<td>Noding offsets and positions</td>
<td>Undirected edge capacity plus one offsets and raw vertex capacity plus twice the undirected edge capacity positions.</td>
</tr>
</tbody>
</table>
<p>Supply distinct packed caller-owned output views. The recipe requires WebGPU and eight storage
bindings per shader stage. Device binding sizes and the inherited affine precision checks apply.</p>
<p><code>result.outputs.skeleton</code> retains traced polylines, attachment cells, segment lengths and required
counts. Costs sum the distances between traced cell centres, excluding travel inside contracted
junctions. The default uses affine units. Geographic and Web Mercator modes use latitude-scaled
ground metres and set the skeleton approximation flag.</p>
<p><code>result.outputs.csrStorage</code> has a slot in each direction for ordinary edges and one slot for a
self-loop. Parallel edges are retained. Rows are sorted by source node and preserve original
skeleton edge order within each row. The last offset and <code>result.outputs.status.count</code> both give
the live slot count. Spare node rows repeat the terminal offset and unused slots contain missing
node indices and NaN weights. <code>result.outputs.status.complete</code> certifies the thresholds,
convergence and capacity. <code>result.outputs.status.overflow</code> reports capacity loss independently.
Iteration or capacity limits can publish a partial network. Raw invalid GPU threshold pairs
publish an empty network with <code>complete = 0</code>.</p>
<p><code>result.outputs.stitchingMask</code> exposes the binary post-hysteresis, post-closing values and
validity as packed <code>uint32</code> views before local thinning. Pass the tile's <code>result.outputs</code> to
<a href="#gpuroadendpointstitching"><code>GPURoadEndpointStitching</code></a> to reconcile seams.</p>
<p>For planar <code>GPUNetworkNoding</code>, pass <code>lines: result.outputs.lines</code>. This packed geometry adds
straight connectors between displaced attachments and their contracted junction representative.
Spare line offsets repeat the terminal vertex offset. Geometric noding can split crossings, and
its lengths include the added connectors. Carry the extraction certificate separately alongside
noding. Road probability inference, grade inference, travel restrictions and other traversal
costs are application or follow-on work.</p>
<p>{/* lens:addRoadExtractionRecipe */}</p>
<h2 id="gpuroadtilepreparation"><code>GPURoadTilePreparation</code></h2>
<p><a href="/luma-contributors/docs/api/gpu-raster/expansion#gpuroadtilepreparation">Inputs, outputs and limits</a>.</p>
<p>{/* lens:GPURoadTilePreparation */}</p>
<p>{/* parameters: GPURoadTilePreparation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuroadtilepreparation-parameters"><code>GPURoadTilePreparation</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURoadTilePreparation</code>.</p>
<ul>
<li>Packer: <code>getGPURoadExtractionThresholdValues({lowThreshold, highThreshold})</code>, writes the <code>float32</code> parameter view.
<ul>
<li>Input port: <code>thresholds</code>.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURoadExtractionThresholdValues</code>:</p>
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
<td><code>lowThreshold</code></td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>highThreshold</code></td>
<td><code>number</code></td>
<td>-</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="addpreparedroadextractionrecipe"><code>addPreparedRoadExtractionRecipe</code></h2>
<p>For each core call <code>addPreparedRoadExtractionRecipe(graph, props)</code> from
<code>@luma-contributors/analysis/raster-analysis</code>. Supply the core-local grid and affine shifted
to the core's top-left pixel, the same trace options and output views as
<a href="#addroadextractionrecipe"><code>addRoadExtractionRecipe</code></a>, and
<code>preparation: {...output.tiles[tileIndex], status: output.status}</code> from the tile preparation.
The prepared core supplies the masks in place of the probability input, threshold view,
closing radius and hysteresis budget.</p>
<p>The recipe returns the same skeleton, line, mask and routing ports as
<code>addRoadExtractionRecipe</code>. Its routing completeness includes the preparation batch certificate.
Forward <code>{pixelBounds, grade, network: traced.outputs}</code> to
<a href="#gpuroadendpointstitching"><code>GPURoadEndpointStitching</code></a> to build a cross-tile routing network.
The trace inherits the original recipe's affine, capacity, thinning and pruning limits.
Zhang–Suen thinning can erase isolated 2 × 2 blocks and some two-pixel strokes.
Costs exclude travel within contracted junctions.</p>
<p>{/* lens:addPreparedRoadExtractionRecipe */}</p>
<h2 id="gpuroadendpointstitching"><code>GPURoadEndpointStitching</code></h2>
<p><a href="/luma-contributors/docs/api/gpu-raster/expansion#gpuroadendpointstitching">Inputs, outputs and limits</a>.</p>
<p>{/* lens:GPURoadEndpointStitching */}</p>
<p>{/* parameters: GPURoadEndpointStitching generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuroadendpointstitching-parameters"><code>GPURoadEndpointStitching</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURoadEndpointStitching</code>.</p>
<ul>
<li>Packer: <code>getGPURasterSkeletonNetworkParameterValues(options)</code>, writes the <code>float32</code> parameter view.
<ul>
<li>Input port: <code>parameters</code>.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterSkeletonNetworkParameterValues</code>:</p>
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
<td><code>grid</code></td>
<td><code>GPURasterMetadata</code></td>
<td>-</td>
</tr>
<tr>
<td><code>cellSizeMode</code> (optional)</td>
<td><code>GPURasterCellSizeMode</code></td>
<td>-</td>
</tr>
<tr>
<td><code>spatialContext</code> (optional)</td>
<td><code>GPUSpatialContext</code></td>
<td>-</td>
</tr>
<tr>
<td><code>localOrigin</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>Additional float64 origin subtracted from the affine in its declared frame. Defaults to [0, 0].</td>
</tr>
<tr>
<td><code>minimumSpurLength</code> (optional)</td>
<td><code>number</code></td>
<td>Remove terminal branches shorter than this value. Zero disables pruning.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="addroadextractioncostmatrix"><code>addRoadExtractionCostMatrix</code></h2>
<p>Import from <code>@luma-contributors/analysis/gpu-network</code>.</p>
<p>Call <code>addRoadExtractionCostMatrix(graph, result.outputs.routing, props)</code> before compiling the
same graph. Supply <code>props.output.status.sourceComplete</code> as a one-word <code>uint32</code> view. The helper
routes over the live node count and combines the extraction certificate with the cost matrix
source diagnostics. The routing port shares the extraction <code>complete</code> and <code>overflow</code> views.</p>
<p>For a stitched network, pass <code>stitching.outputTopology</code> in place of <code>result.outputs.routing</code>.</p>
<p>For a consumer requiring plain CSR, materialize exact-sized views after obtaining the live node
count and carry the build certificate separately.</p>
<p>Use <a href="/luma-contributors/docs/api/gpu-raster/expansion#gpurasterskeletonnetwork">raster skeleton network extraction</a> to turn the
thinned mask into junctions, endpoints and edge polylines.</p>
<h2 id="addphysarumtrailnetworkrecipe"><code>addPhysarumTrailNetworkRecipe</code></h2>
<p>Call <code>addPhysarumTrailNetworkRecipe(graph, props)</code> from <code>@luma-contributors/analysis/raster-analysis</code>
after declaring the stage that writes the trail and its diagnostics. Pass the same grid and raw
<code>float32</code> band from <code>state.trail</code>. When the simulation publishes combined <code>output.validity</code>, pass
<code>{...state.trail, validity: output.validity}</code>. Advancing submissions deposit NaNs in excluded cells,
so those cells are background even without a combined validity view. Zero-step submissions preserve
the existing trail and validity. Initialize both for the first submission or pass a previously
published snapshot. The recipe borrows the simulation buffers read-only.</p>
<p>A valid cell enters Zhang–Suen thinning when its finite concentration is strictly above the
threshold. An integer-bit guard clears classifications for nonfinite concentrations. A nonfinite
threshold clears the entire mask and its stage certificate. Thinning can erase isolated 2 × 2 blocks
and some two-pixel strokes.</p>
<h3 id="parameters">Parameters</h3>
<table>
<thead>
<tr>
<th>Setting</th>
<th>Accepted range or required layout</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>grid</code></td>
<td>Source grid and authoritative affine, with 1 to 262,144 cells. Grid shape and pixel interpretation are fixed for the compiled graph.</td>
</tr>
<tr>
<td><code>input</code></td>
<td>Packed raw <code>float32</code> concentrations and optional packed <code>uint32</code> validity, each with one row per cell. Omit <code>scale</code>, <code>offset</code> and <code>noDataValue</code>.</td>
</tr>
<tr>
<td><code>inputStatus</code></td>
<td>One-word <code>uint32</code> views for <code>iterationCount</code>, <code>iterationLimitReached</code> and <code>invalidCount</code>. An optional one-word <code>complete</code> must certify the exact retained or newly deposited snapshot.</td>
</tr>
<tr>
<td><code>threshold</code></td>
<td>One packed <code>float32</code> row. Update between submissions.</td>
</tr>
<tr>
<td><code>parameters</code></td>
<td>Dedicated caller-owned <code>GPUParameterBuffer&#x3C;'float32'></code> of length 10. The recipe initializes it from the grid, placement and initial spur length.</td>
</tr>
<tr>
<td><code>minimumSpurLength</code></td>
<td>Initial finite nonnegative pruning threshold in edge length units. Defaults to zero.</td>
</tr>
<tr>
<td><code>maximumThinningIterations</code></td>
<td>1 to 1,024, default 64.</td>
</tr>
<tr>
<td><code>maximumIterations</code></td>
<td>0 to 64 pruning rounds, default 8.</td>
</tr>
<tr>
<td><code>cellSizeMode</code>, <code>spatialContext</code>, <code>localOrigin</code></td>
<td>Inherited coordinate options. <code>uniform</code> is the default.</td>
</tr>
<tr>
<td><code>output</code></td>
<td>Packed caller-owned skeleton-network views. Node, edge and vertex capacities range from 1 up to one, four and eight times the grid cell count, respectively.</td>
</tr>
</tbody>
</table>
<p>Write new values from <code>getGPURasterSkeletonNetworkParameterValues</code> to update the affine or
spur length while retaining the compiled grid conventions. The recipe requires WebGPU, eight
storage bindings per shader stage and the inherited dispatch, storage and affine precision limits.
The skeleton schedule estimate plus three recipe commands must fit the shared 32,768-command
budget. See the <a href="/luma-contributors/docs/api/gpu-raster/expansion#gpurasterskeletonnetwork">skeleton network parameters and output layouts</a>.
Use distinct scalar status destinations. Disjoint writable views that share a physical buffer must
use one graph handle and satisfy the skeleton stage's binding alignment rules. Ground-step
components must fit the inherited float32 bound of 2^126.</p>
<h3 id="geometry-and-completeness">Geometry and completeness</h3>
<p>Read the node, edge and vertex counts to delimit the live prefixes. Each edge's ordered vertices
follow source cell centers using the full affine and pixel interpretation, relative to <code>localOrigin</code>.
<code>edges.sourceFeatureRows</code> and <code>edges.endAttachmentCells</code> are the row-major cells of the first and
last vertex. Decode a cell as <code>column = cell % width</code> and <code>row = floor(cell / width)</code>. An attachment
can differ from its contracted junction representative. A degree-two cycle yields a single self-edge
with matching start and end cells. Edge costs omit travel inside a contracted junction. The default
cost mode uses affine units. The <code>web-mercator</code> and <code>geographic</code> modes use midpoint scale on
axis-aligned affines and publish approximate ground metres. The recipe performs no reprojection.</p>
<p><code>output.status.complete</code> requires a finite threshold, a complete skeleton network, and source
snapshot evidence with zero request-limit and invalid-agent diagnostics. If <code>inputStatus.complete</code>
is supplied it must equal one, including on an advancing submission. Otherwise the recipe requires
positive <code>inputStatus.iterationCount</code>. Physarum refreshes diagnostics even on a zero-step replay,
so the caller must preserve any prior loss in the retained snapshot certificate. Use <code>result.status.stages</code>
to inspect <code>physarum</code>, <code>threshold</code>, <code>skeleton-network</code>, <code>nodes</code>, <code>edges</code> and <code>trail-network</code>.
The other top-level status words retain the skeleton network's meaning. The recipe publishes
available geometry when incomplete. The simulation's finite-horizon <code>converged</code> field is independent
of recipe completeness.</p>
<p>{/* lens:addPhysarumTrailNetworkRecipe */}</p>
<h2 id="gpurastermedialaxis">GPURasterMedialAxis</h2>
<p><a href="/luma-contributors/docs/api/gpu-raster/expansion#exact-medial-disk-containment">Inputs, outputs and limits</a>.</p>
<p>{/* lens:GPURasterMedialAxis */}</p>
<p>Retain Euclidean foreground disks that are not contained in another foreground disk, including exterior background.</p>
<p><a href="/luma-contributors/fn/medial-axis">View Medial axis (graph)</a></p>
<h2 id="gpurastertilereprojection"><code>GPURasterTileReprojection</code></h2>
<p><a href="/luma-contributors/docs/api/gpu-raster/tile-reprojection">Inputs, outputs and limits</a>.</p>
<p>The recording shows full-grid mosaic assembly and bilinear sampling. The automatic route can select a smaller window over the same resident source lattice on each submission.</p>
<p>{/* lens:GPURasterTileReprojection */}</p>
<p><a href="/luma-contributors/fn/tile-mosaic-reprojection">View Tile mosaic reprojection (result)</a></p>
<p><a href="/luma-contributors/fn/tile-mosaic-reprojection">View Tile mosaic reprojection (graph)</a></p>
<h2 id="flow-diagnostics-recordings">Flow diagnostics recordings</h2>
<p>Recorded GPU examples:</p>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-raster/flow-map-and-particle-diagnostics#gpuscalarfieldridges">Scalar-ridge recordings</a>: result, formula, datum, kernel and graph captures.</li>
<li><a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpuparticleadvection">Particle-advection recordings</a>: persistent particle positions and trails.</li>
<li><a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpustreamlines">Streamline recordings</a>: traced lines, pruning and compact publication.</li>
</ul>
<p>Separate catalog examples: <a href="/luma-contributors/fn/lagrangian-flow-map">Lagrangian flow-map run</a> and
<a href="/luma-contributors/fn/lagrangian-finite-time-lyapunov-exponent">FTLE run</a>. These catalog examples are not dedicated
recording directives on this guide. No dedicated connectivity or residence-time recording is
available here; use the <a href="/luma-contributors/docs/api/gpu-raster/flow-map-and-particle-diagnostics#connectivity-matrix">connectivity contract</a>
and <a href="/luma-contributors/docs/api/gpu-raster/flow-map-and-particle-diagnostics#gpulagrangianflowmap">residence-time contract</a>.</p>`};export{e as default};