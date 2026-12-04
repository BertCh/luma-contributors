var e={slug:`api/gpu-network/origin-destination-flow-models`,title:`Flow models on origin-destination aggregation`,html:`<h1 id="flow-models-on-origin-destination-aggregation">Flow models on origin-destination aggregation</h1>
<p>Import from <code>@luma-contributors/analysis/gpu-network</code>.</p>
<p>Two contributors work on zone-level flows. <code>GPURadiationFlowModel</code> predicts flows from
populations and distances, and <code>GPUKernelFlowSmoothing</code> smooths observed flows. Both are
reference-tier and can require cubic work in the zone count. The radiation model accepts up to
1,024 zones, and the smoother accepts up to 2,048 zones.</p>
<p>Both take zone centroids, planar or great-circle (<code>spatialContext</code>). Their inputs match what
<code>GPUFlowAggregation</code> writes: <code>zoneOutWeights</code> is the <code>outflows</code> of the radiation model when the
aggregation runs with <code>excludeSelfFlows: true</code> (<code>T_i</code> is the trips that leave zone <code>i</code>; without the
option the zone totals also count trips that stay inside it), and the
smoother reads <code>flowOriginZoneIds</code>, <code>flowDestinationZoneIds</code> and <code>flowWeights</code> directly, with
producer status <code>{count, overflow, pairOverflow}</code> (and <code>candidateOverflow</code> when available).
<code>status.count</code> bounds the readable compact pair prefix; forward both candidate-loss words when present.</p>
<h2 id="gpuradiationflowmodel"><code>GPURadiationFlowModel</code></h2>
<p>The radiation model (Simini, Gonzalez, Maritan and Barabasi, Nature 2012). A trip leaving zone <code>i</code>
is absorbed by zone <code>j</code> with probability <code>m_i n_j / ((m_i + s_ij)(m_i + n_j + s_ij))</code>, where <code>m_i</code>
and <code>n_j</code> are the populations of the origin and destination and <code>s_ij</code> is the population of the
zones strictly nearer to <code>i</code> than <code>j</code>, excluding both. The output is <code>T_i</code> times that probability,
the expected flow, laid out <code>flows[i * zoneCount + j]</code> with a zero diagonal. It draws no random
integers, unlike scikit-mobility's <code>Radiation.generate</code>.</p>
<p>For a tiled radiation model supporting up to 4,096 zones, use
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/movement-semantics#gpuscalableradiationflowmodel"><code>GPUScalableRadiationFlowModel</code></a>
from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>.</p>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>positions</code>, <code>populations</code>, <code>outflows</code></td>
<td>One row per zone. <code>outflows</code> is <code>T_i</code>, the trips leaving each zone, not counting trips that stay inside it</td>
</tr>
<tr>
<td><code>normalization</code></td>
<td><code>'none'</code> (default), or <code>'finite-size'</code>, which divides by <code>1 - m_i / M</code> so each row sums to <code>T_i</code> when no two destinations are at the same distance from the origin (with a tie the row sum can differ: zones at x = 0, -1, +1 with unit populations and <code>T_0</code> = 10 give 7.5 to each of the other two); evaluated as <code>M / (M - m_i)</code> with <code>M - m_i</code> summed over the other zones, so an origin holding nearly all of the population keeps its outflow</td>
</tr>
<tr>
<td><code>output.flows</code></td>
<td><code>zoneCount^2</code> rows</td>
</tr>
</tbody>
</table>
<p>Positions must be valid in the chosen spatial context. CPU radiation rejects invalid zone
coordinates with the zone index. Resident invalid coordinates invalidate all origin rows:
<code>output.status.invalidInput</code> has one uint32 word per origin, off-diagonal flows become NaN and the
diagonal remains zero. The GPU operation exposes this as the optional named destination
<code>output.invalidInput</code> (<code>zoneCount</code> uint32 rows), lowered to the resident <code>output.status.invalidInput</code>.
Valid CPU operation calls requesting <code>output.invalidInput</code> receive a zero word per origin; invalid
CPU centroids still throw with the zone index. Operation names, options and spatial context are
captured at construction. In JavaScript, an explicit <code>normalization: null</code> resolves to <code>'none'</code>,
as does omission, in both graph operations and the resident/pure CPU forms. Other values outside
<code>'none'</code> and <code>'finite-size'</code> are rejected. Finite-size normalization independently sums the population outside the
origin, avoiding subtraction cancellation when the origin holds nearly all population.
Positions are planar context units or longitude/latitude degrees; populations and outflows are
nonnegative population and trip weights, and flows have the outflow unit.</p>
<p>Ties in distance: zones at exactly the distance of the destination do not count in <code>s_ij</code>.
Implementations that sort by distance count one of two tied zones and not the other, so they differ
there.</p>
<p>Verified against a hand-computed three-zone case, against a binary64 reference that sorts the
zones per origin and takes a prefix sum of population (a different route from the kernel), and
against the closed-form row sum <code>T_i (1 - m_i / M)</code>. scikit-mobility was not run.</p>
<p>{/* lens:GPURadiationFlowModel */}</p>
<h2 id="gpukernelflowsmoothing"><code>GPUKernelFlowSmoothing</code></h2>
<p><code>GPUKernelFlowSmoothing</code> computes a Nadaraya–Watson mean using the product of two adaptive
Gaussian zone kernels, one for each endpoint.</p>
<ol>
<li>The neighbourhood of zone <code>i</code> is every zone within the smallest distance <code>h_i</code> at which the
<code>locationWeights</code> of the zones within <code>h_i</code> (zone <code>i</code> included) sum to at least
<code>neighborhoodSize</code>. The radius includes the complete boundary shell. If no complete shell
qualifies, the radius is the farthest comparable distance. Signed location weights can make
the cumulative sum decrease as the radius grows. The reference route can compare exact sums
of encoded finite weights when float32 rounding could affect the threshold decision. The
tiled route uses exact sums of encoded finite weights to select the shell.</li>
<li>The weight pass admits distances up to <code>1.000001 * h_i</code> to absorb float32 rounding between
passes. Within that bound the Gaussian weight is <code>exp(-(d_ik / sigma_i)^2 / 2)</code> with
<code>sigma_i = bandwidthRatio * h_i</code>. Distance-zero neighbours, including coincident zones, get
weight one before any division. If the bandwidth underflows, the kernel retains the
distance-zero weights.</li>
<li>Divide each row of Gaussian weights by its sum to get <code>W</code>. The result is <code>S = W M Wᵀ</code>,
where <code>M</code> is the input flow matrix. Absent flows count as zero. The result includes the
diagonal and pairs with overlapping neighbourhoods. In the reference route, each pass scales
the running sum by a power of two when a same-sign weighted addition would overflow, returns
to unscaled accumulation once cancellation brings it back in range, and restores the scale
after division.</li>
</ol>
<p>The smoother generally changes total flow because the rows of <code>W</code> sum to one and its columns
need not. With zones at x = 0, 1 and 10, unit weights, <code>neighborhoodSize</code> 2 and <code>bandwidthRatio</code>
0.5, a flow of 100 within the middle zone sums to 125.3 after smoothing. A flow of 100 within
the far zone sums to 77.6.</p>
<p>A nonpositive <code>neighborhoodSize</code> reproduces the input when location weights are finite and
nonnegative and distinct zones have no computed zero-distance ties. When all zones are in each
neighbourhood and the Gaussian weights approach one, each smoothed entry approaches the overall mean.</p>
<p><a href="https://vis.cs.ucdavis.edu/vis2014papers/TVCG/papers/2043_20tvcg12-guo-2346271.pdf#page=3">Guo and Zhu (2014), sections 4.1–4.4</a>
reach the exact location-size threshold by taking a fraction of the boundary location (definition 2).
Their equations 2–3 calibrate Gaussian weights to the weighted location sizes. Equations 4–5 use
the endpoint product in a weighted flow sum for non-overlapping endpoint neighbourhoods.
Section 4.4 applies a separate flow selection for mapping.</p>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>flows</code></td>
<td><code>{kind: 'matrix', matrix}</code> with <code>zoneCount^2</code> rows, or <code>{kind: 'pairs', originZoneIds, destinationZoneIds, weights, status: {count, overflow, pairOverflow}}</code> as written by <code>GPUFlowAggregation</code> (distinct pairs)</td>
</tr>
<tr>
<td><code>locationWeights</code></td>
<td>Weight of each zone in the neighbourhood size</td>
</tr>
<tr>
<td><code>parameters</code></td>
<td>Per-frame, <code>getGPUKernelFlowSmoothingParameterValues</code>: neighbourhood size, bandwidth ratio</td>
</tr>
<tr>
<td><code>output.smoothed</code></td>
<td><code>zoneCount^2</code> rows</td>
</tr>
<tr>
<td><code>output.radii</code></td>
<td>Optional neighbourhood radius of each zone</td>
</tr>
</tbody>
</table>
<p>In-range origin–destination pairs in the live prefix must be distinct. Pair imports with no
producer use <code>{count, completeness: 'known-complete'}</code> only when those rows are known complete.
The standalone <code>count</code> view can contain additional rows, and only its first word is read. Every
named producer status view must contain exactly one uint32 row. Producer status needs final
<code>overflow</code> and available <code>pairOverflow</code>/<code>candidateOverflow</code>. Absent candidate evidence means
unknown completeness unless <code>status.completeness: 'no-candidate-loss'</code> explicitly guarantees it.
When supplied, <code>flows.status.complete</code> must also be nonzero to certify smoothing. Forward the
loss flags from a bounded producer.</p>
<p>With <code>output.status.complete</code>, the contributor publishes the computed smoothed values and reports
zero for incomplete input. Without that port, incomplete input suppresses the smoothed matrix
with NaN. Dense matrix input is assumed complete. <code>output.smoothed</code> is a caller-owned row-major
float32 matrix indexed by <code>origin * zoneCount + destination</code>, in the input flow-weight unit.
<code>output.radii</code> uses the centroid distance unit. <code>locationWeights</code> determines the unit of
<code>neighborhoodSize</code>. <code>bandwidthRatio</code> is a fraction.</p>
<h3 id="tiled-evaluation-and-limits">Tiled evaluation and limits</h3>
<p>The contributor accepts 1–2,048 zones, determined by <code>positions.length</code> at construction. It uses
the original reference kernels through 1,024 zones. From 1,025 through 2,048 zones, it sorts
float32 distance rows in tiles of 64 origins and evaluates both weighted passes in blocks of
256 neighbours. The passes skip flow reads for zero kernel weights. Each block carries ten
integer limbs for the exact sum of rounded finite float32 products, nonfinite term flags, and a
float32 denominator. It normalizes the numerator before division so the undivided sum can exceed
float32 range. Product rounding, denominator rounding and division can still affect the result.</p>
<p>At 2,048 zones each dense float32 matrix occupies 16 MiB. The tiled route keeps a dense kernel
matrix and also materializes a dense flow matrix for compact pairs. Distance sorting, support,
weighted state and intermediate origin means use about 8.65 MiB of reusable scratch at the cap,
plus radii scratch when <code>output.radii</code> is omitted. Each dense matrix must fit its own storage
binding. The tiled route also checks device limits for storage binding counts, buffer size,
workgroup size and storage, and dispatch dimensions when declaring the graph. Both weighted
passes together can evaluate up to 17,179,869,184 neighbour terms at the cap before excluding
zero-weight ranges. The read-only <code>estimatedCommandNodeCount</code> gives a construction-time upper
bound of at most 997 commands, including optional pair processing and completeness.</p>
<p>Use valid planar or longitude/latitude centroids for the chosen <code>spatialContext</code>. Planar
distances use an unscaled float32 squared norm. Keep each planar coordinate magnitude at or
below <code>2^62</code> in the chosen units to avoid overflow. Very small nonzero planar separations can
round to zero in the squared norm. Layouts, lengths, flow kind, spatial context and optional
ports are fixed at construction. The graph reads current positions, location weights, flow
values, evidence and parameters on every submission.</p>
<p>{/* lens:GPUKernelFlowSmoothing */}</p>
<p>{/* parameters: GPUKernelFlowSmoothing generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpukernelflowsmoothing-parameters"><code>GPUKernelFlowSmoothing</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-network</code>: <code>GPUKernelFlowSmoothing</code>.</p>
<ul>
<li>Packer: <code>getGPUKernelFlowSmoothingParameterValues(settings)</code>, writes <code>GPU_KERNEL_FLOW_SMOOTHING_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUKernelFlowSmoothingParameterValues</code>:</p>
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
<td><code>neighborhoodSize</code></td>
<td><code>number</code></td>
<td>Weighted size <code>p</code> of a zone's neighbourhood, in the unit of <code>locationWeights</code>: the nearest zones are taken until a complete shell's weights sum to at least <code>p</code>. A value of 0 or less reproduces the input when no two distinct zones have a computed distance of zero and location weights are finite and nonnegative. Coincident zones receive equal kernel weight.</td>
</tr>
<tr>
<td><code>bandwidthRatio</code> (optional)</td>
<td><code>number</code></td>
<td>Gaussian standard deviation as a fraction of the neighbourhood radius: <code>sigma = ratio * radius</code>. Defaults to 0.5.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>`};export{e as default};