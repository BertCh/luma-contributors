var e={slug:`api/gpu-spatial-analysis/gpu-flow-cartogram`,title:`GPUFlowCartogram`,html:`<h1 id="gpuflowcartogram">GPUFlowCartogram</h1>
<p>Import <code>GPUFlowCartogram</code> and <code>GPUFlowCartogramOperation</code> from
<code>@luma-contributors/analysis/gpu-spatial-analysis</code>. The contributor deforms polygon or
multipolygon features through a shared planar flow. Each feature's target area is the total
original area multiplied by its share of the target weights. Identical input vertices
follow the same trajectories.</p>
<p>{/* lens:GPUFlowCartogram */}</p>
<h2 id="geometry-and-density-for-gpuflowcartogram">Geometry and density for <code>GPUFlowCartogram</code></h2>
<p>Supply packed <code>float32x2</code> world positions and <code>uint32</code> GeoArrow feature-to-polygon,
polygon-to-ring and ring-to-vertex offsets. Each offset view starts at zero and includes
a terminal offset. Each feature and polygon is nonempty. Rings close implicitly, have
at least three vertices and list shells first within polygons. Supply one <code>float32</code>
target weight in <code>[1e-12, 1e12]</code> per feature. Features form a non-overlapping coverage
with optional gaps. Each initial feature area must be at least <code>1e-6</code> square cells.
Pad the raster around the region of interest and sample shared edges consistently.
<code>edgeSubdivisionCount</code> supplies 1, 2 or 4 equally spaced samples per input edge and
defaults to 4. Sample 0 is the original edge start. Matching segments along shared
boundaries produce matching samples in reverse traversal order. The solver checks
the published polyline for proper crossings within and across rings.</p>
<p>The polygon route builds density from each target weight divided by the current
feature area and normalizes it by the covered-area mean. Uncovered fractions use the
mean. The first density phase uses the original shape. Each correction uses the
subdivided, moved shape. With up to 16 cells, eight features and 128 vertices in
the geometry entering a phase, the solver clips polygons to cells and mixes by
intersection area. Larger inputs or an explicit
<code>crossingCapacity</code> select the scanline rasterizer's cell-center assignment. Both routes
count positive-weight features without raster support. Fractional coverage also
reports features that share the same sole supporting cell.</p>
<p>An optional <code>densityRaster</code> supplies a packed <code>float32</code> buffer band in place of
polygon rasterization. Calibrated usable samples must be nonnegative, with positive
values in <code>[1e-12, 1e12]</code> and at least one positive usable sample. The band honors
validity and a float32 or NaN raw no-data marker. Missing cells use the mean of
usable samples. The band drives one flow. Feature weights still define area targets.</p>
<h2 id="flow-and-bounds">Flow and bounds</h2>
<p>The solver uses the mirrored density and <code>GPUFFT2D</code> to solve a discrete Neumann
Poisson problem for a steady face flux. Velocity divides this flux by the density as
it interpolates toward its mean. Each adaptive trial compares one midpoint step with
two half steps. It accepts the refined trajectory when the maximum coordinate
difference is at most 0.002 cells and displacement on each axis is at most 0.5 cells.
Rejected trials shrink the step and consume one attempt. When a polygon flow reaches
unit time above the area tolerance, the solver can rerasterize the moved geometry,
halve its smoothing blend and continue the vertex and cell-center trajectories.</p>
<p>Use a planar axis-aligned raster affine with positive column steps and signed row
steps. Both sides must be powers of two in <code>[2, 1024]</code>. Absolute pixel steps are
in <code>[1e-12, 1e12]</code> with at most a 16:1 aspect ratio. Each absolute corner origin
must be at most 1,048,576 cells from zero. Use local projected coordinates to
retain float32 precision.</p>
<ul>
<li>The input vertex limit is 1,048,576. Polygon mode bounds <code>crossingCapacity</code> to
<code>[2, 1048576]</code> and defaults the scanline budget to
<code>min(positions.length * edgeSubdivisionCount * grid.height, 1048576)</code>.
Omit it in caller-band mode.</li>
<li><code>maximumIterations</code> allows 0–512 attempts per flow and defaults to 96.
<code>maximumCorrections</code> allows 0–5 additional polygon flows and defaults to five.
In caller-band mode, omit <code>maximumCorrections</code> or set it to zero.</li>
<li>The largest reflected complex plane holds <code>4 * width * height</code> rows of eight bytes
each. Device storage limits also apply.</li>
</ul>
<p>Use <code>graph.add(new GPUFlowCartogram(props))</code>. Import the eight <code>float32</code> words
from <code>getGPUFlowCartogramParameterValues(grid, options)</code> through <code>GPUParameterBuffer</code>.
The packer accepts <code>areaErrorTolerance</code> (0–0.5, default 0.05),
<code>minimumDensity</code> (1/1024–1 relative to the mean, default 0.05), <code>smoothing</code>
(0–1, default 0), and <code>maximumTimeStep</code> (1/256–1/4 of unit time, default 1/8).
Buffer contents and packed raster placement can change between encodings. Raster
shape, spatial context, budgets, capacities, band metadata, optional ports and
view layouts are fixed for a compiled graph.</p>
<h2 id="outputs-and-status">Outputs and status</h2>
<p>Allocate <code>output.positions</code> as <code>positions.length * edgeSubdivisionCount</code> rows of
<code>float32x2</code>. Allocate <code>output.ringOffsets</code> as <code>ringOffsets.length</code> rows of <code>uint32</code>.
The output ring offsets equal the input offsets multiplied by <code>edgeSubdivisionCount</code>
and are zero for malformed geometry or affine. Reuse the input feature and polygon
offsets. Provide one <code>float32x2</code> <code>displacement</code> row per raster cell in world units
from the original cell center, in stored row order.
Provide one <code>uint32</code> <code>sourceFeatureRows</code> row per feature and one <code>float32</code>
<code>maxAreaError</code> row. The diagnostic measures the published float32 geometry and
reports the largest absolute relative difference between a moved area and its target.
Measured areas are float32. Totals and the cross-product difference are exact for
those measured areas and float32 weights up to the final division. A nonzero error
below normal float32 range is reported at the minimum normal value.</p>
<table>
<thead>
<tr>
<th>Status field</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>validity</code></td>
<td>1 when the inputs define a usable flow, including a partial result at budget exit.</td>
</tr>
<tr>
<td><code>iterationCount</code></td>
<td>Attempted adaptive trials across all flows, including rejections. Uniform density requires zero trials.</td>
</tr>
<tr>
<td><code>converged</code></td>
<td>1 when integration completed, area error is within tolerance and absence of proper crossings is certified.</td>
</tr>
<tr>
<td><code>crossingDetected</code></td>
<td>1 when two published float32 edges cross in both interiors. An uncertifiable crossing check also clears convergence.</td>
</tr>
<tr>
<td><code>iterationLimitReached</code></td>
<td>1 when a flow exhausts its attempt budget or polygon correction ends above tolerance.</td>
</tr>
<tr>
<td><code>candidateOverflow</code></td>
<td>1 when the scanline rasterizer exceeds <code>crossingCapacity</code>.</td>
</tr>
<tr>
<td><code>approximation</code></td>
<td>1 for a valid raster-discretized result.</td>
</tr>
<tr>
<td><code>unresolvedCount</code></td>
<td>Positive-weight features without usable raster support in the latest phase. Zero in caller-band mode.</td>
</tr>
</tbody>
</table>
<p>Every status has one <code>uint32</code> row. An invalid frame writes NaN positions,
displacement and area error and still writes the source rows and status. A budget
exit publishes the current geometry. A nonzero <code>unresolvedCount</code> stops further
correction and prevents convergence. Use a raster that resolves those features.
A completed caller-band flow can exceed the area tolerance with both convergence
and iteration-limit flags zero.</p>
<h2 id="gpuflowcartogramoperation"><code>GPUFlowCartogramOperation</code></h2>
<p><code>GPUFlowCartogramOperation</code> binds the same inputs, outputs and status by graph
value name, with declared <code>vertexCount</code>, <code>ringCount</code> and <code>featureCount</code>. Its optional density
band takes the graph value name of <code>values</code> and optional <code>validity</code>, plus the band
calibration and no-data metadata. See
<a href="/luma-contributors/docs/api/operation-forms-and-cpu-twins">operation forms and CPU twins</a> for graph
compilation and execution.</p>
<p>The flow follows <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC5877977/">Gastner, Seguy and More (2018)</a>.</p>
<p>{/* parameters: GPUFlowCartogram generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h2 id="gpuflowcartogram-parameters"><code>GPUFlowCartogram</code> parameters</h2>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUFlowCartogram</code>.</p>
<ul>
<li>Packer: <code>getGPUFlowCartogramParameterValues(grid, options?)</code>, writes <code>GPU_FLOW_CARTOGRAM_PARAMETER_LENGTH</code> (8) <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUFlowCartogramParameterValues</code>:</p>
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
<td><code>areaErrorTolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Maximum acceptable relative area error per feature, from 0 to 0.5. Default 0.05.</td>
</tr>
<tr>
<td><code>minimumDensity</code> (optional)</td>
<td><code>number</code></td>
<td>Floor relative to the mean source density, from 1/1024 to 1. Default 0.05.</td>
</tr>
<tr>
<td><code>smoothing</code> (optional)</td>
<td><code>number</code></td>
<td>Initial blend with a separable three-tap binomial blur, from 0 to 1. Halved per correction. Default 0.</td>
</tr>
<tr>
<td><code>maximumTimeStep</code> (optional)</td>
<td><code>number</code></td>
<td>Upper time step in the unit-time flow, from 1/256 to 1/4. Default 1/8.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>`};export{e as default};