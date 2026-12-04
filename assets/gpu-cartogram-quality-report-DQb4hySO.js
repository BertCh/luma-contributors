var e={slug:`api/gpu-spatial-analysis/gpu-cartogram-quality-report`,title:`GPUCartogramQualityReport`,html:`<h1 id="gpucartogramqualityreport">GPUCartogramQualityReport</h1>
<p>Import <code>GPUCartogramQualityReport</code> and <code>getGPUCartogramQualityReportParameterValues</code> from
<code>@luma-contributors/analysis/gpu-spatial-analysis</code>.</p>
<p>{/* lens:GPUCartogramQualityReport */}</p>
<h2 id="inputs-for-gpucartogramqualityreport">Inputs for <code>GPUCartogramQualityReport</code></h2>
<p>Pass the original and moved polygon hierarchies in <code>before</code> and <code>after</code>, with one feature per row
in the same order. Each side has its own vertex and offset views, so callers can pass densified or
independently produced output polygons. Each polygon starts with a shell followed by holes in
either winding. The rings close implicitly. Both sides share one planar spatial context.
Coordinates must be zero or finite normal float32 values with magnitude at most 1e9. Begin each
offset column at zero and terminate it at the child count. Each feature and polygon needs at least
one child, and each ring needs at least three vertices.</p>
<p>Pass physical output views through <code>output</code> and add the contributor with <code>graph.add(new GPUCartogramQualityReport(props))</code>. Use
<code>getGPUCartogramQualityReportParameterValues(positionScale)</code> to fill a float32
<code>GPUParameterBuffer</code>. Its one word is a positive distance between 2⁻³⁰ and 2e9 in the polygon
coordinate units. A caller can rewrite input contents between submissions. View lengths, grid
sizes, pair capacity and optional-port presence are fixed at construction.</p>
<ul>
<li><strong>Area error</strong> uses the absolute relative difference between moved area and the target. Each
target is the feature's share of positive finite weights in [1e-12, 1e12] multiplied by the
summed original area over eligible features. Eligibility requires an original area of at least
1e-16. The reporter accumulates signed shoelace products from the input float32 coordinates,
subtracts holes before rounding the net area, and uses a filtered determinant with an exact
fallback for centroid moments. The reporter evaluates the relative error from exponent-scaled
cross-products so a tiny target remains measurable. A certified, collapsed moved polygon with
zero algebraic area scores 1. The mean and maximum use finite area errors with equal weight per
region.</li>
<li><strong>Shape error</strong> aligns centroids and scales each footprint to unit area. A per-region
<code>shapeGridSize × shapeGridSize</code> cell-center grid covers both aligned footprints. The score is
symmetric-difference occupancy divided by the sum of both occupancies, in [0, 1]. The default
grid side is 32.</li>
<li><strong>Position error</strong> is centroid displacement divided by <code>positionScale</code>. It expresses movement in
caller-chosen distance units and can exceed one.</li>
<li><strong>Paper statistics</strong> are optional in <code>output.paper</code>. Polygons correspond by ordinal within
each feature. If any feature has unequal polygon counts, both scores are NaN and both counts
are zero. <code>totalShapeError</code> sums one minimum Hamming score per corresponding polygon over
bounded integer cell shifts in both axes. The radius defaults to min(8, grid side −
1). The two sampled footprints keep their full occupancies when shifted. The output approximates
the continuous translation minimum of Table 1 and covers the complete discrete shift range when
the radius is grid side − 1. <code>relativePositionError</code> averages the smallest angular change of
usable unordered polygon-centroid pairs, including pairs within one feature, and divides by π. <code>shapeValidCount</code> and
<code>positionPairCount</code> give the populations. A statistic without any usable samples is NaN. <a href="https://arxiv.org/pdf/1802.07625#page=15">Gastner
et al., SI §4</a></li>
<li><strong>Tissot distortion</strong> accepts optional <code>deformationGradients</code> and requires <code>output.tissot</code> when
supplied. Write Jacobian rows as <code>[dX/dx, dX/dy, dY/dx, dY/dy]</code>. Equal-area samples give the
sample mean and maximum of <code>ln(major/minor)</code> and <code>2 asin((major-minor)/(major+minor))</code>, with the
latter in radians. Scaled determinant products use an exact fallback for cancellation.
<code>validCount</code> counts finite scores, <code>unresolvedCount</code> counts missing or singular samples, and
<code>complete</code> is one when every gradient contributes. The aggregates represent the finite sample
subset when completeness is zero. <a href="https://arxiv.org/pdf/1802.07625#page=15">Gastner et al., SI Eqs.
34–35</a></li>
</ul>
<p>The crossing pass assigns each nonzero edge to a cell in an adaptive uniform midpoint grid using
luma.gl's <code>GPUGridIndex</code>. Cell widths are at least twice the largest edge span. Intersecting edges
are local to the same or adjacent cells. The segment predicate tests proper intersections. At a
vertex contact the incoming edge owns the candidate and the four incident rays must alternate to
certify a transverse crossing. This preserves the count when either edge is subdivided at the
crossing. Tangencies, collinear shared borders, and containment are outside the crossing check.
Crowded cells can approach quadratic work.</p>
<p>Request zero retained rows to count crossings without allocating pair storage. Read only the first
<code>crossings.status.count</code> rows. A truncated list keeps the same lexicographic prefix as a larger
list. IDs refer to the starting vertex row in <code>after.positions</code>. <code>requiredCount</code> counts certified
crossings before truncation. <code>overflow</code> reports list truncation. <code>unresolvedCount</code> adds uncertified
candidate pairs and output regions that the geometry checks skipped. <code>complete</code> certifies the count
and full list when both loss flags are zero.</p>
<p>A metric that cannot be computed is NaN. Position and shape require both areas to be at least
1e-16. A region with a self-crossing, a nonadjacent overlapping edge, or an uncertified same-region
candidate has unavailable area, shape, and position scores. An empty sampled footprint pair has no
shape score. Invalid coordinates, empty parts, short rings, and regions exceeding the vertex cap
invalidate only their own regions when the hierarchy is safe to traverse. A structurally unsafe
hierarchy prevents traversal of that side. <code>validity</code> is one where all three region metrics are
available, <code>invalidCount</code> counts the remaining regions, and <code>approximation</code> is one for grid
sampling. Statuses are rewritten on each submission.</p>
<h2 id="construction-limits">Construction limits</h2>
<table>
<thead>
<tr>
<th>Allocation or work</th>
<th align="right">Maximum</th>
</tr>
</thead>
<tbody>
<tr>
<td>Regions</td>
<td align="right">256</td>
</tr>
<tr>
<td>Vertices in each input geometry</td>
<td align="right">8,192</td>
</tr>
<tr>
<td>Vertices per region</td>
<td align="right">1,024</td>
</tr>
<tr>
<td>Sides of the shape and topology grids</td>
<td align="right">128</td>
</tr>
<tr>
<td>Shape grid cells times the total input vertex count</td>
<td align="right">16,777,216</td>
</tr>
<tr>
<td>Retained crossing pairs</td>
<td align="right">65,536</td>
</tr>
<tr>
<td>Shape-search shift per axis</td>
<td align="right">The lesser of 32 and the shape grid side minus one</td>
</tr>
<tr>
<td>Corresponding polygons times shape grid cells times shift window area</td>
<td align="right">16,777,216</td>
</tr>
<tr>
<td>Deformation gradients</td>
<td align="right">65,536</td>
</tr>
</tbody>
</table>
<h2 id="evidence-for-the-paper-statistics">Evidence for the paper statistics</h2>
<p>The multipart fixture has a feature-level centroid-aligned Hamming score of 1. Its two polygon
translation minima sum to 0, and its single polygon-centroid pair has zero bearing change.
The translation-only test has nonzero displacement and zero bearing change. A second
fixture uses public-domain 2022 Census boundaries and 2016 electoral totals for Colorado, Utah, and
Wyoming. A controlled quarter-turn sets the expected mean relative position error to 0.5. The
complete 2018 benchmark requires the original paired maps and warp samples. This subset fixture
uses a controlled transform. <a href="https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.2022.html">U.S. Census cartographic
boundaries</a>
· <a href="https://www.archives.gov/electoral-college/2016">2016 Electoral College results</a> · <a href="https://arxiv.org/pdf/1802.07625#page=10">Gastner et
al., Table 1</a></p>
<p>{/* parameters: GPUCartogramQualityReport generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h2 id="gpucartogramqualityreport-parameters"><code>GPUCartogramQualityReport</code> parameters</h2>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUCartogramQualityReport</code>.</p>
<ul>
<li>Packer: <code>getGPUCartogramQualityReportParameterValues(positionScale)</code>, writes <code>GPU_CARTOGRAM_QUALITY_PARAMETER_LENGTH</code> (1) <code>float32</code> values.
<ul>
<li><code>positionScale</code> (<code>number</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>`};export{e as default};