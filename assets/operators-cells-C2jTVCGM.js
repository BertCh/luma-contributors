var e={slug:`api/gpu-spatial-analysis/operators-cells`,title:`GPU Spatial Analysis: Cells (DGGS)`,html:`<h1 id="cells-dggs">Cells (DGGS)</h1>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>.</p>
<h2 id="cell-system-support">Cell system support</h2>
<p>S2's measured mismatch fractions against float64 were zero observed through level 10,
<code>1e-4</code> at 11, <code>5e-4</code> at 12, <code>.0026</code> at 15, <code>.066</code> at 20, <code>.26</code> at 22, <code>.78</code> at 24,
and nearly all at levels 26–30. The fixture (<code>gpu-point-to-cell.spec.ts</code>, <code>createPoints(5)</code>)
has 10,176 equal-area random points in a 10,240-row fixture (64 additional special/fill rows),
rounded to “10,000” in earlier descriptions. This sample does
not prove exact classification at boundaries; choose a level for the required boundary tolerance.
Quadbin row mismatches against float64 Mercator were <code>0.019%</code> at zoom 16 and <code>1.3%</code> at 26.
Determinism is distinct from agreement with a continuous float64 formula.</p>
<p>The longitude column below describes <code>longitudePolicy: 'family-default'</code>.</p>
<table>
<thead>
<tr>
<th>Point indexing family</th>
<th>Longitude convention</th>
<th>Precision at the trajectory handoff</th>
</tr>
</thead>
<tbody>
<tr>
<td>H3</td>
<td>Periodic longitude reduction</td>
<td>Extended precision improves key agreement; boundary cases still require a tolerance policy</td>
</tr>
<tr>
<td>S2</td>
<td>Periodic direction on the sphere</td>
<td>Float32 by default, with the sampled mismatch series above. Double-single at levels 26–30 with a boundary guard.</td>
</tr>
<tr>
<td>Quadbin</td>
<td>Clips to ±180°, both endpoints map to column zero</td>
<td>Deterministic integer-defined tiles of float32 positions</td>
</tr>
<tr>
<td>Quadkey</td>
<td>Clips to ±180°, both endpoints map to column zero</td>
<td>Deterministic integer-defined tiles of float32 positions</td>
</tr>
<tr>
<td>Geohash</td>
<td>Clips to ±180°, preserves the endpoint distinction</td>
<td>Bisection of float32 positions</td>
</tr>
</tbody>
</table>
<p>A resampled longitude may be unwrapped beyond ±180°. Choose and apply the intended longitude
branch before indexing: clipping that value is not equivalent to periodic wrapping.
Use <code>longitudePolicy: 'wrap'</code> on <code>GPUPointToCell</code> (and its CPU/operation forms) to bin an
unwrapped trajectory consistently: geohash 190° and −170° at latitude 5° then have the same key.
Use the canonical <code>precision: 'double-single'</code> spelling where supported.</p>
<p>Shared cell operators support S2 topology, compaction, grid paths, center covering, outlines,
aggregation, rollup and pyramids. The separate S2 compatibility API retains its own status words
and unit-sphere units (steradians and radians, little-endian keys only).</p>
<p>Use <code>GPUCellAggregationFamily</code> (<code>'quadbin' | 'h3' | 's2'</code>) for aggregation, rollup and pyramid
inputs, and <code>GPUCellTopologyFamily</code> (<code>'quadbin' | 'h3' | 's2'</code>) for topology, compaction, grid
paths, covering and outlines. Both types are exported from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>.
<code>GPUCellIndexFamily</code> additionally includes <code>'quadkey'</code> and <code>'geohash'</code> for indexing.
These capability types replace the two different types formerly named <code>GPUCellFamily</code>.</p>
<table>
<thead>
<tr>
<th>Family</th>
<th>Indexing / topology resolution</th>
<th><code>GPUCellCover</code> resolution and containment</th>
<th><code>GPUCellCompaction</code> expansion depth</th>
<th><code>GPUCellSetOutline</code> condition</th>
</tr>
</thead>
<tbody>
<tr>
<td>H3</td>
<td>0–15</td>
<td>0–15, center only</td>
<td>At most 11 levels per input cell</td>
<td>Sorted distinct keys</td>
</tr>
<tr>
<td>Quadbin</td>
<td>0–26</td>
<td>0–26, center, full or intersects</td>
<td>At most 15 levels per input cell</td>
<td>Sorted distinct keys</td>
</tr>
<tr>
<td>S2</td>
<td>0–30</td>
<td>0–15, center only</td>
<td>At most 15 levels per input cell</td>
<td>Sorted distinct keys, all at one level</td>
</tr>
<tr>
<td>quadkey / geohash</td>
<td>Indexing only: zoom 1–29 / length 1–12</td>
<td>Unsupported</td>
<td>Unsupported</td>
<td>Unsupported</td>
</tr>
</tbody>
</table>
<p>Topology children are additionally bounded by a 4096-cell output stride; disks and rings accept
a radius at most 8. The expansion depth is <code>target resolution - input cell resolution</code>, bounded
by <code>maximumDepth</code> (default 8) during uncompaction. Shared S2 covering supports center containment
through level 15, and S2 outlines require all input cells at the same level.</p>
<table>
<thead>
<tr>
<th>Operation</th>
<th>H3</th>
<th>Quadbin</th>
<th>S2</th>
<th>quadkey / geohash</th>
<th>A5</th>
</tr>
</thead>
<tbody>
<tr>
<td>Point to cell</td>
<td><code>GPUPointToCell</code>; optional double-single arithmetic</td>
<td><code>GPUPointToCell</code>, also inside <code>GPUCellAggregation</code></td>
<td><code>GPUPointToCell</code>, optional double-single at levels 26–30 with a boundary guard</td>
<td><code>GPUPointToCell</code></td>
<td><a href="/luma-contributors/docs/api/geospatial#gpua5pointtocell"><code>GPUA5PointToCell</code></a></td>
</tr>
<tr>
<td>Cell to center / boundary</td>
<td><code>GPUCellGeometry</code> (6 to 10 vertices)</td>
<td><code>GPUCellGeometry</code></td>
<td><code>GPUCellGeometry</code></td>
<td><code>GPUCellGeometry</code></td>
<td><code>GPUCellGeometry</code></td>
</tr>
<tr>
<td>Parent</td>
<td><code>GPUCellTopology</code></td>
<td><code>GPUCellTopology</code></td>
<td><code>GPUCellTopology</code>; <code>GPUS2CellHierarchy</code> compatibility</td>
<td>none</td>
<td>none</td>
</tr>
<tr>
<td>Children</td>
<td><code>GPUCellTopology</code>, any depth to stride 4096</td>
<td>same</td>
<td><code>GPUCellTopology</code>, any depth to stride 4096; compatibility <code>GPUS2CellHierarchy</code> also provides leaf ranges</td>
<td>none</td>
<td>none</td>
</tr>
<tr>
<td>k-ring / disk</td>
<td><code>GPUCellTopology</code>, k at most 8</td>
<td><code>GPUCellTopology</code>, k at most 8 (Chebyshev)</td>
<td><code>GPUCellTopology</code>, k at most 8 (edge steps)</td>
<td>none</td>
<td>none</td>
</tr>
<tr>
<td>Grid distance / path</td>
<td><code>GPUCellGridPath</code></td>
<td><code>GPUCellGridPath</code></td>
<td><code>GPUCellGridPath</code>, levels 0–30</td>
<td>none</td>
<td>none</td>
</tr>
<tr>
<td>Compact / uncompact</td>
<td><code>GPUCellCompaction</code></td>
<td><code>GPUCellCompaction</code></td>
<td><code>GPUCellCompaction</code>, expansion depth ≤15</td>
<td>none</td>
<td>none</td>
</tr>
<tr>
<td>Polyfill / cover</td>
<td><code>GPUCellCover</code> (scales)</td>
<td><code>GPUCellCover</code> (scales)</td>
<td><code>GPUCellCover</code> (center, level ≤15); <code>GPUS2PolygonCovering</code> (one polygon; <code>refinement: 'level-synchronous'</code> is parallel), <code>GPUS2CapCovering</code> (level at most 8, or 15 with <code>refinement: 'level-synchronous'</code>)</td>
<td>none</td>
<td>none</td>
</tr>
<tr>
<td>Aggregation, rollup, pyramid</td>
<td><code>GPUCellAggregation</code> (pre-keyed only), rollup, pyramid</td>
<td>all, including points</td>
<td><code>GPUCellAggregation</code> (pre-keyed only), rollup, pyramid (levels 0–30)</td>
<td>none</td>
<td>none</td>
</tr>
<tr>
<td>Cell set outline</td>
<td><code>GPUCellSetOutline</code></td>
<td><code>GPUCellSetOutline</code></td>
<td><code>GPUCellSetOutline</code></td>
<td>none</td>
<td>none</td>
</tr>
<tr>
<td>Cell area, perimeter</td>
<td><code>GPUCellMeasures</code>, metres or km</td>
<td><code>GPUCellMeasures</code>, metres or km</td>
<td><code>GPUCellMeasures</code>, metres or km; <code>GPUS2CellMeasures</code> for unit-sphere compatibility</td>
<td>none</td>
<td>none</td>
</tr>
<tr>
<td>Edge / vertex identities</td>
<td><code>GPUH3CellIdentities</code></td>
<td>not applicable</td>
<td>none</td>
<td>not applicable</td>
<td>not applicable</td>
</tr>
</tbody>
</table>
<p>The separate <code>GPUS2PolygonCovering</code> and <code>GPUS2CapCovering</code> take unit xyz vectors and an optional <code>spatialContext</code> (longitude-latitude, great-circle
edges); see <a href="/luma-contributors/docs/api/gpu-spatial-analysis/global-coordinates">Global coordinates</a> for their limits and status words.</p>
<p>For <code>GPUS2PolygonCovering</code>, both GPU refinement routes tile <strong>4096 input edges or edge pairs
per invocation</strong> against four cell corners/edges; this is an input-work tile, not a maximum
polygon size. Larger rings combine integer winding partials. Vertex reductions process one
vertex per invocation per stage; range searches take at most 32 bisections. Independently,
GPU traversal stops at level 15 and at <code>maximumVisitedCells</code> (default 65,536, maximum
1,048,576 visited cells); the level-synchronous budget bounds retained plus pending frontier
cells. DFS exhaustion keeps its ordered emitted prefix; level-synchronous exhaustion clears
the cover. The CPU maximum level is 30 and an omitted CPU visit budget permits complete
traversal. Tree scratch alone costs 40 bytes per budget cell per configured level (about
40 MiB at the default budget and level 15, 640 MiB at the maximum); preparation, winding and
scan scratch are additional. Node and device budgets still apply; the per-invocation work
bound is not a device timing guarantee.</p>
<h3 id="gpucellaggregation-gpucellrollup-gpucellpyramid-and-gpucelllevelselection"><code>GPUCellAggregation</code>, <code>GPUCellRollup</code>, <code>GPUCellPyramid</code>, and <code>GPUCellLevelSelection</code></h3>
<p><code>GPUCellAggregation</code>: Aligned chunked inputs use fixed tile sorting scratch controlled by
scratchTileSize. Aggregate padded tile rows are at most 4,294,967,295; packed global aggregate
outputs remain device-binding bounded.</p>
<p><strong><code>GPUCellAggregation</code></strong> — Counts and sums rows per Quadbin, H3 or S2 cell into a sorted, capacity-bounded cell table.</p>
<p><a href="/luma-contributors/fn/cell-aggregation">View Cell aggregation (result)</a></p>
<p><strong><code>GPUCellRollup</code></strong> — Reduces a cell table to a coarser resolution by summing child counts and sums, without re-reading the rows.</p>
<p><a href="/luma-contributors/fn/cell-rollup">View Cell rollup (result)</a></p>
<p><strong><code>GPUCellPyramid</code></strong> — Aggregates rows once at the finest resolution, then rolls each level into the next coarser table.</p>
<p><a href="/luma-contributors/fn/cell-pyramid">View Cell pyramid (result)</a></p>
<p><strong><code>GPUCellLevelSelection</code></strong> — Publishes the cell count and first row of a pyramid level chosen by one per-frame index.</p>
<p><a href="/luma-contributors/fn/cell-level-selection">View Cell level selection (result)</a></p>
<p>Aggregates rows into Quadbin, H3 or S2 cells and builds a zoom pyramid of cell tables. The tables
store 64-bit keys as two <code>uint32</code> words in little-endian <code>(low, high)</code> order, which is the layout
of Arrow <code>Uint64</code> columns and of <code>GPUH3CellProjection</code> input. An H3 table feeds the projection directly.</p>
<ul>
<li><strong>Inputs.</strong> <code>positions</code> (lng/lat degrees, Quadbin only) are keyed in WGSL. <code>cells</code> takes pre-keyed
Quadbin, H3 or S2 rows as <code>uint32x2</code>. The default word order is little-endian. Use <code>wordOrder: 'high-low'</code> for high-word-first inputs. Rows already at <code>resolution</code> retain their keys and finer
rows contribute to their ancestors. Invalid or coarser keys, rows with a NaN coordinate and rows
with a non-finite value are skipped. H3 validity comes from gpu-dggs <code>dggs_h3_is_valid_cell_id</code>.
Optional <code>values</code> and <code>mask</code> can change each frame.</li>
<li><strong>Coordinate space.</strong> <code>spatialContext</code> is checked at construction and exposed as a resolved
field. <code>positions</code> are longitude/latitude degrees (default <code>{coordinateSpace: 'longitude-latitude', metric: 'none'}</code>); a planar context throws, because Quadbin keying is
defined on degrees. Pre-keyed <code>cells</code>, <code>GPUCellRollup</code> and <code>GPUCellPyramid</code> use a <code>discrete-grid</code>
context (default <code>gridFamily</code> is <code>family</code>): a given <code>gridFamily</code> must equal <code>family</code>, and a given
<code>gridResolution</code> (the finest resolution of the input keys) must be at least <code>resolution</code>. Nothing
is measured, so only metric <code>'none'</code> is accepted.</li>
<li><strong>Cell table</strong> (<code>GPUCellTable</code>). Capacity is <code>cells.length</code>. Rows <code>[0, status.count)</code> hold occupied
cells in ascending key order. Later rows hold the empty key <code>0xffffffff</code> in both words, count 0
and NaN extremes. Columns: <code>rowCount</code>, <code>fixedPointSum</code> (signed 64-bit words of
<code>roundHalfEven(fround(value * sumScale))</code>, default scale 65536), <code>sum</code> (f32
<code>fixedPointSum / sumScale</code>), <code>minimum</code> and <code>maximum</code>. On overflow the table keeps the smallest keys
and sets <code>status.overflow</code>. That flag describes only this destination. Supply
<code>status.count</code> and <code>status.overflow</code> on every table. Each supplied status view
must hold exactly one packed <code>uint32</code> row. Optional
<code>status.candidateOverflow</code> reports source-table loss and is cleared to zero by raw aggregation.
Rollup destinations and every coarser pyramid level must provide that scalar; a missing scalar
is rejected at construction. Forward the whole status when reusing a table as input.
Final <code>overflow</code> and <code>candidateOverflow</code> publish in separate dispatches, so their one-word
views may occupy adjacent words (for example byte offsets 0 and 4) in one buffer. All output
logical byte ranges must remain disjoint. Fields bound together, such as <code>count</code>, <code>overflow</code>
and <code>requiredCount</code>, also need disjoint storage binding ranges after device-offset alignment.
Rollup accumulation also binds <code>rowCount</code> and <code>fixedPointSum</code> writable together: their aligned ranges
must be disjoint, including at every coarser pyramid level. For one count at byte 0 and one
sum at byte 8, the logical ranges are disjoint but a 256-byte device alignment makes the
sum binding start at 0, overlapping the count binding; construction rejects that layout.
Raw aggregation writes these columns in separate dispatches and accepts that layout.
Aggregation, rollup, pyramid and comparison constructors capture declared props, table ports
and status ports once, including inherited or getter-backed fields; unrelated metadata is
ignored. Replacing caller fields afterwards
does not change the declared graph. Buffer contents remain per-frame inputs.</li>
<li><strong>Accuracy of sums.</strong> The integer sum is exact and order independent only when each scaled row stays within its row clamp,
the final signed 64-bit total fits, and no source keys or contributions have been lost; the
values are not: each row is rounded to the nearest multiple of <code>1 / sumScale</code> before it is added.
With the default 65536 that is an absolute error of up to <code>2^-17</code> (7.6e-6) per row, a value
below it adds 0, and a column of constant <code>1e-4</code> sums 6.8% high (<code>7 / 65536</code> per row). The
default suits values of about 0.01 and above. For small or very large values pass
<code>sumScale: getGPUCellSumScale(maximumMagnitude, maximumRowCount)</code> (exported beside
<code>GPU_CELL_DEFAULT_SUM_SCALE</code>): the largest normal float32 power of two, clamped to
<code>[2^-126, 2^127]</code>, that keeps <code>maximumRowCount</code> rows of that magnitude at most <code>2^61</code> when
that bound is representable. Positive finite magnitudes, including <code>Number.MIN_VALUE</code>, are
accepted; tiny magnitudes select <code>2^127</code>. When that upper cap does not constrain the scale,
float32 rows within a factor of 32 of the maximum are added without rounding at the default
row count of <code>2^31</code>. When it does, even the maximum can be quantized: the normal float32 value
<code>1.25 * 2^-126</code> scales to 2.5, rounds to even at 2, and decodes as <code>2^-126</code> (20% low).
Use one <code>sumScale</code> for every table that is rolled
up or compared together (<code>GPUCellAggregation</code>, <code>GPUCellRollup</code>, <code>GPUCellPyramid</code>,
<code>GPUCellTableCompare</code>).</li>
<li><strong>Roll-up.</strong> <code>GPUCellRollup</code> reduces a table to a coarser resolution without re-reading rows
or sorting. Parent keys truncate the cell path (<code>cellToParent</code>), which preserves key order.
Counts and sums agree with direct aggregation when all contributions are retained and no
intermediate published signed sum saturates. The
source table's <code>overflow</code> and inherited <code>candidateOverflow</code> are combined into the parent's
<code>candidateOverflow</code>; its own <code>overflow</code> is set only when parent rows exceed its capacity.
<code>requiredCount</code> counts parents formed from retained source cells, so it is a lower bound on
the full parent requirement after source loss. Growing only the parent destination cannot
recover cells already dropped by a finer stage.</li>
<li><strong>Pyramid.</strong> <code>GPUCellPyramid</code> aggregates once at the finest of <code>resolutions</code> (listed finest first),
rolls each level into the next, writes one table per level to <code>output.levels</code> and can write
per-level counts to <code>output.levelCounts</code>. Intermediate
sums and extremes that a coarser level needs become transients. Each level keeps final and
inherited loss separate, and inherited loss propagates through all remaining coarser levels.
Read both loss flags for every displayed level. Either flag means that level is incomplete;
its <code>levelCounts</code> entry still reports the number of retained rows.</li>
<li><strong>Level selection.</strong> <code>GPUCellLevelSelection</code> reads a per-frame <code>activeLevel</code> (one <code>uint32</code>) and
writes that level's <code>status.count</code>, first row, and the <code>instanceCount</code>/<code>firstInstance</code> words of indirect
draw arguments. Optional <code>status.requiredCount</code> receives the same selected count; selection
performs no further capacity clamp, and the supplied level counts may already be clamped.
Keep it in a small per-frame graph: switching levels rewrites one word and never
re-runs the pyramid.
<code>pyramid.levelFirstRows</code> and <code>getCellTableFirstRow</code> compute first instances relative to the
buffer origin and require <code>cells.byteOffset</code> to be a multiple of the eight-byte cell row.
A word-aligned view at byte offset 4 is valid for compute. To draw it, bind the vertex buffer
at <code>cells.byteOffset</code> and use first instance zero.</li>
</ul>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Buffer, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, createTransientView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCellPyramid, GPUCellLevelSelection, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellTable} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> declareCellPyramid</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> selectionGraph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> positionsBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> device.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({data: Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    usage: Buffer.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">STORAGE</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Buffer.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">COPY_DST</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Buffer.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">COPY_SRC</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> positions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'positions'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, byteLength: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">24</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, usage: Buffer.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">STORAGE</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Buffer.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">COPY_DST</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Buffer.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">COPY_SRC</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, positionsBuffer</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  ), {format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> resolutions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">18</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">14</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">6</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> tables</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCellTable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> resolutions.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">map</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">((</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">resolution</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> ({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    cells: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createTransientView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`cells-\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">resolution</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    rowCount: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createTransientView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`counts-\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">resolution</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    status: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      count: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createTransientView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`count-\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">resolution</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      overflow: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createTransientView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`overflow-\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">resolution</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      candidateOverflow: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createTransientView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`candidate-\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">resolution</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // One caller-owned buffer, imported separately into each graph.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> countsBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> device.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({byteLength: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">20</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, usage: Buffer.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">STORAGE</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Buffer.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">COPY_SRC</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> importCounts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">target</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> target.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    target.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'level-counts'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, byteLength: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">20</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, usage: Buffer.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">STORAGE</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Buffer.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">COPY_SRC</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, countsBuffer),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    {format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  );</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCellPyramid</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({family: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'quadbin'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, positions, resolutions,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {levels: tables, levelCounts: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importCounts</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph)}}));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> activeLevelBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> device.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({data: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), usage: Buffer.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">STORAGE</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Buffer.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">COPY_DST</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> activeLevel</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> selectionGraph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(selectionGraph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'active-level'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, byteLength: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, usage: Buffer.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">STORAGE</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Buffer.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">COPY_DST</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, activeLevelBuffer</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  ), {format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> count</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> createTransientView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(selectionGraph, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'selected-count'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> drawArguments</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> createTransientView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(selectionGraph, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'draw'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  selectionGraph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCellLevelSelection</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({levelCounts: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importCounts</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(selectionGraph), activeLevel,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {status: {count}, drawArguments}}));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // After executing the producer graph, execute the selection graph for each chosen level index.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  activeLevelBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// index 1 selects resolution 14; no recompile</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {graph, selectionGraph, tables, countsBuffer, activeLevelBuffer, positionsBuffer};</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<ul>
<li><strong>Determinism.</strong> Point keys use only integer arithmetic. The longitude column is exact. The
latitude row is a fixed-point Mercator (<code>ln(cos t) - ln(sin t)</code>, Q0.32 polynomials, exact long
division), so every adapter and the CPU reference agree bit for bit. f32 polynomials would not
agree, because WebGPU compilers may fuse <code>a * b + c</code> (Metal does). Sorting uses one stable
<code>GPUSort</code> when the key path fits 31 bits (Quadbin ≤ 15, H3 ≤ 8, S2 ≤ 14) and two otherwise. Rows
accumulate with u32 atomics only: counts, 64-bit sums as two words with a carry, and extremes
as order-preserving keys.</li>
<li><strong>Accuracy.</strong> Compared with the f64 quadbin-py formula, the fixed-point row differs for 0% of
random points up to resolution 8, 0.01% at 12, 0.1% at 16, 1.1% at 20, 17% at 24 and 55% at
26. It is never off by more than 1 row up to resolution 22, 2 rows at 24 and 5 rows at 26
(f32 latitudes are not that precise). The column always matches.</li>
<li>Aligned chunked inputs use fixed tile scratch; packed aggregate outputs remain device-bound. Forward keying of points is Quadbin only.</li>
</ul>
<h4 id="s2-aggregation-and-rollup">S2 aggregation and rollup</h4>
<p>Set <code>family: 's2'</code> and pass packed or chunked S2 CellIds at levels 0–30. Chunk boundaries in
<code>values</code> and <code>mask</code> must match <code>cells</code>. S2 keys default to <code>{coordinateSpace: 'discrete-grid', gridFamily: 's2', metric: 'none'}</code>. For longitude/latitude rows, pass <code>GPUPointToCell</code>'s S2
output as <code>cells</code>. The <a href="https://s2geometry.io/devguide/s2cell_hierarchy">S2 hierarchy</a> defines
the face and Hilbert prefix used to form each exact parent ID.</p>
<p>Rollup reads the <code>source.status.count</code> live rows. Supply canonical little-endian keys at
<code>sourceResolution</code> in ascending unsigned order and choose <code>0 ≤ resolution ≤ sourceResolution ≤ 30</code>.
Every output table uses that same word order and unsigned ordering. Table status views hold one
packed <code>uint32</code> each. Supply <code>count</code> and <code>overflow</code> for every table and <code>candidateOverflow</code> for
rollup destinations. Rollup rejects <code>source.status.complete</code> at construction. Use <code>overflow</code> and
<code>candidateOverflow</code> to carry source loss. After source loss, <code>requiredCount</code> is a lower bound.</p>
<p>Pass a strictly decreasing list such as <code>resolutions: [30, 15, 0]</code> to <code>GPUCellPyramid</code> and
supply one output table per level. A row coarser than the finest requested level is skipped at
the first stage and never contributes to later levels. The S2 level range admits at most 31
tables, subject to the device's binding limits and the 32,768-command whole-pyramid estimate.
Rollup counts and fixed-point sums match direct aggregation when all contributions are retained
and no intermediate published sum saturates. Request <code>sumOverflow</code> on a level to receive its
saturation flag, including saturation inherited from finer levels.</p>
<h4 id="how-it-computes">How it computes</h4>
<p>{/* lens:GPUCellAggregation */}</p>
<p><a href="/luma-contributors/fn/cell-aggregation">View Cell aggregation (datum)</a></p>
<p><a href="/luma-contributors/fn/cell-aggregation">View Cell aggregation (formula)</a></p>
<p><a href="/luma-contributors/fn/cell-aggregation">View Cell aggregation (kernel)</a></p>
<p><a href="/luma-contributors/fn/cell-aggregation">View Cell aggregation (graph)</a></p>
<p>{/* lens:GPUCellRollup */}</p>
<p><a href="/luma-contributors/fn/cell-rollup">View Cell rollup (datum)</a></p>
<p><a href="/luma-contributors/fn/cell-rollup">View Cell rollup (formula)</a></p>
<p><a href="/luma-contributors/fn/cell-rollup">View Cell rollup (kernel)</a></p>
<p><a href="/luma-contributors/fn/cell-rollup">View Cell rollup (graph)</a></p>
<p>{/* lens:GPUCellPyramid */}</p>
<p><a href="/luma-contributors/fn/cell-pyramid">View Cell pyramid (datum)</a></p>
<p><a href="/luma-contributors/fn/cell-pyramid">View Cell pyramid (formula)</a></p>
<p><a href="/luma-contributors/fn/cell-pyramid">View Cell pyramid (kernel)</a></p>
<p><a href="/luma-contributors/fn/cell-pyramid">View Cell pyramid (graph)</a></p>
<p>{/* lens:GPUCellLevelSelection */}</p>
<p><a href="/luma-contributors/fn/cell-level-selection">View Cell level selection (datum)</a></p>
<p><a href="/luma-contributors/fn/cell-level-selection">View Cell level selection (formula)</a></p>
<p><a href="/luma-contributors/fn/cell-level-selection">View Cell level selection (kernel)</a></p>
<p><a href="/luma-contributors/fn/cell-level-selection">View Cell level selection (graph)</a></p>
<h3 id="gpupointtocell-and-gpucellgeometry"><code>GPUPointToCell</code> and <code>GPUCellGeometry</code></h3>
<p><strong><code>GPUPointToCell</code></strong> — Keys longitude/latitude points to 64-bit cell keys of a discrete global grid family at one resolution.</p>
<p><a href="/luma-contributors/fn/point-to-cell">View Point to cell (result)</a></p>
<p><strong><code>GPUCellGeometry</code></strong> — Decodes cell keys to centres and boundary polygons in longitude/latitude degrees.</p>
<p><a href="/luma-contributors/fn/cell-geometry">View Cell geometry (result)</a></p>
<p>Keys points to discrete global grid cells and turns cells back into centres and boundary
polygons. This covers the most common Studio/CARTO preprocessing step ("lng/lat column to H3")
and the geometry needed to draw any DGGS cell column. Keys are 64-bit <code>uint32x2</code> little-endian
<code>(low, high)</code> words, which is the Arrow <code>Uint64</code> layout that <code>GPUCellAggregation</code> pre-keyed rows
and <code>GPUH3CellProjection</code> read. The zero key means "no cell".</p>
<ul>
<li>
<p><strong>Families</strong> (<code>GPUCellIndexFamily</code>) and their resolutions:</p>
<table>
<thead>
<tr>
<th>Family</th>
<th>Resolutions</th>
<th>Notes</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>'quadbin'</code></td>
<td>0-26</td>
<td>integer keys, exact</td>
</tr>
<tr>
<td><code>'h3'</code></td>
<td>0-15</td>
<td>float32 input: zero mismatches observed through res 4</td>
</tr>
<tr>
<td><code>'quadkey'</code></td>
<td>1-29</td>
<td>packed: length in bits 58-63, base-4 digits</td>
</tr>
<tr>
<td><code>'geohash'</code></td>
<td>1-12</td>
<td>packed: length in bits 60-63, base-32 characters, i.e. the lng/lat bit interleave</td>
</tr>
<tr>
<td><code>'s2'</code></td>
<td>levels 0-30</td>
<td>standard S2CellId</td>
</tr>
</tbody>
</table>
<p>The quadkey and geohash packings are the layouts the shadertools <code>dggs</code> decoders read.</p>
</li>
<li>
<p><strong><code>GPUPointToCell</code>.</strong></p>
<ul>
<li>Input is <code>positions</code> (lng/lat <code>float32x2</code>) and an optional <code>mask</code>. Output is <code>cells</code> and an
optional <code>validity</code>, one row per input row.</li>
<li>Masked and non-finite rows get the zero key. The resolution is compile-time.</li>
<li>Rewriting positions or the mask re-encodes without recompiling.</li>
<li><code>spatialContext</code> (optional) must be longitude/latitude without a metric, which is also the
default; planar contexts throw. <code>GPUCellGeometry</code> takes cell ids, so it has no <code>spatialContext</code>
prop; its decoded <code>centers</code> and <code>boundaries</code> are described by <code>outputSpatialContext</code>.</li>
</ul>
</li>
<li>
<p><strong><code>GPUCellGeometry</code>.</strong></p>
<ul>
<li>Input is <code>cells</code> (<code>wordOrder</code> option).</li>
<li>Outputs are <code>centers</code> (lng/lat) and optional <code>boundaries</code> with a fixed <code>maximumVertexCount</code>
stride and <code>vertexCounts</code>. Families are the five above plus <code>'a5'</code>.</li>
<li>An invalid key (the zero key included) gets a <code>NaN</code> centre, vertex count 0 and zero boundary
rows. The optional <code>validity</code> output (<code>uint32</code>, 1 for a valid cell, 0 otherwise) follows luma.gl
<code>GPUDGGSCellProjection</code>, which decodes H3 and A5 centres with the same shader functions but
writes a zero centre for an invalid cell.</li>
<li>The default H3 stride is 10, which stores every vertex in h3-js <code>cellToBoundary</code> order,
including distortion vertices and pentagons. Allocate ten longitude/latitude pairs per cell.
With an explicit H3 stride of 6 through 9, <code>vertexCounts</code> reports the number of stored
vertices, clipped to the stride.</li>
<li>Quadbin, quadkey, geohash and S2 have 4 vertices; A5 has 5.</li>
<li><code>edgeModel</code> and <code>outputSpatialContext.edgeModel</code> are <code>'great-circle'</code> for H3, S2 and A5,
and <code>'linear'</code> for quadbin, quadkey and geohash. Before linear polygon consumers, prepare
great-circle boundaries with <code>GPULonLatPolygonPreparation</code>; see the
<a href="#gpucellsetoutline">H3 edge-deviation table</a> below.</li>
</ul>
</li>
</ul>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUPointToCell, GPUCellGeometry} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addOperatorsCellsExample2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  positions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUPointToCell>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'positions'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  cells</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUPointToCell>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'cells'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  centers</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellGeometry>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'centers'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // Allocate cells.length * 10 float32x2 pairs for the default H3 stride.</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  boundaries</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellGeometry>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'boundaries'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  vertexCounts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellGeometry>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'vertexCounts'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">positions</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">cells</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">centers</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">boundaries</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">vertexCounts</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPointToCell</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({family: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'h3'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, resolution: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, longitudePolicy: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'wrap'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, precision: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'double-single'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, positions, output: {cells}}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCellGeometry</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    family: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'h3'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, cells,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {centers, boundaries, vertexCounts}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<ul>
<li><strong>Exactness and accuracy.</strong>
<ul>
<li>
<p>Quadbin, quadkey and geohash keying is integer-only and equals the BigInt oracles bit for bit
on every device.</p>
</li>
<li>
<p>The default float32 indexing routes for S2 and H3 use float32 sphere math. Zero mismatches in the coarse-resolution samples are
observations, not guarantees at arbitrary boundaries. The fixture's edge-neighbour observation
for S2 holds only through level 22; at finer levels a float32 face coordinate can skip many cells.
At <code>(7°, 0°)</code>, level 30, the float64 face-I coordinate is 628013611, while float32 <code>st * 2^30</code>
in that face region has a spacing of 64: even the nearest grid coordinate differs by 21 columns.
Use the sampled series above and the application's boundary-error tolerance, rather than a
universal usable-level recommendation.</p>
<table>
<thead>
<tr>
<th>Family</th>
<th>Observed uniform-point mismatch rate vs float64 (float32 inputs)</th>
</tr>
</thead>
<tbody>
<tr>
<td>H3 vs h3-js</td>
<td>0 at res 0–4, 1e-4–4e-4 at 5–8, 1e-3 at 9, 2e-3 at 10, 1.8% at 12, 28% at 15</td>
</tr>
<tr>
<td>S2</td>
<td>0 observed through 10, 1e-4 at 11, 5e-4 at 12, .0026 at 15, .066 at 20, .26 at 22, .78 at 24; nearly all at 26–30</td>
</tr>
</tbody>
</table>
</li>
<li>
<p>Geometry matches h3-js / oracles within about 3e-5 degrees.</p>
</li>
</ul>
</li>
</ul>
<h4 id="fine-resolution-s2-point-indexing">Fine-resolution S2 point indexing</h4>
<p>Use <code>family: 's2'</code>, <code>precision: 'double-single'</code> and a <code>resolution</code> from 26 through 30 to select
the S2 face and cell with double-single intermediates. Float32 remains the default for levels
0–30. Positions are still <code>float32x2</code> longitude/latitude pairs in degrees, so input packing
sets a limit on coordinate precision. For chunked input, align the mask, cells and optional
validity with the position chunks.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUPointToCell} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addFineS2PointIndex</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  positions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  cells</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  validity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  unresolvedCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">></span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPointToCell</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    family: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'s2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    resolution: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">30</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    precision: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'double-single'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    positions,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {cells, validity, status: {unresolvedCount}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>The route writes little-endian <code>uint32x2</code> S2CellIds. It withholds a key when the gap between the
two largest absolute unit-vector components, or the distance from either normalized <code>st</code>
coordinate to the nearest cell edge, rounds to a float32 value at most <code>2^-38</code>. Both forms
compute the edge distance relative to <code>1/2</code> to retain small offsets. The guard covers exact face
seams, projected grid lines and clamped poles. Withheld rows get the zero key and zero validity.</p>
<p>The optional <code>output.status.unresolvedCount</code> is a single packed caller-owned <code>uint32</code> row. Each
submission overwrites it with the number of finite, unmasked rows withheld across all chunks.
Requesting the count uses one graph-owned flag word per position and a sum reduction. Its command
estimate uses the reduction depth of each nonempty chunk and the depth of the partial-count merge.
The count may occupy a disjoint range of the key buffer because the writes use separate dispatches.</p>
<p>The CPU twin computes the boundary distances in binary64. The GPU uses double-single
intermediates. Both compare float32-rounded distances, and their intermediate values can differ
close to a rounding cutoff.</p>
<h4 id="how-it-computes-1">How it computes</h4>
<p>{/* lens:GPUPointToCell */}</p>
<p><a href="/luma-contributors/fn/point-to-cell">View Point to cell (datum)</a></p>
<p><a href="/luma-contributors/fn/point-to-cell">View Point to cell (kernel)</a></p>
<p><a href="/luma-contributors/fn/point-to-cell">View Point to cell (graph)</a></p>
<p>{/* lens:GPUCellGeometry */}</p>
<p><a href="/luma-contributors/fn/cell-geometry">View Cell geometry (datum)</a></p>
<p><a href="/luma-contributors/fn/cell-geometry">View Cell geometry (kernel)</a></p>
<p><a href="/luma-contributors/fn/cell-geometry">View Cell geometry (graph)</a></p>
<h3 id="gpucelltopology-and-gpucellcompaction"><code>GPUCellTopology</code> and <code>GPUCellCompaction</code></h3>
<p><code>GPUCellCompaction</code>: Supports H3, Quadbin and S2. S2 levels are 0–30; compaction expansion depth is
at most 15. S2 covering uses level-15 center containment, rather than exact polygon intersection.</p>
<p><strong><code>GPUCellTopology</code></strong> — Expands each cell key to its grid disk, ring, parent or children as a fixed-stride row.</p>
<p><a href="/luma-contributors/fn/cell-topology">View Cell topology (result)</a></p>
<p><strong><code>GPUCellCompaction</code></strong> — Merges complete sibling sets of cells into parents (compact) or expands cells to descendants (uncompact).</p>
<p><a href="/luma-contributors/fn/cell-compaction">View Cell compaction (result)</a></p>
<p>Cell topology for Quadbin, H3 and S2 keys stored as <code>uint32x2</code> little-endian <code>(low, high)</code> words.
<code>GPUCellCompaction</code> supports Quadbin, H3 and S2 (levels 0–30; expansion depth at most 15).
This is the Arrow <code>Uint64</code> layout used by <code>GPUCellAggregation</code>. Inputs also accept
<code>wordOrder: 'high-low'</code>. A zero key means "no cell" in every output.</p>
<p>Both consume cell keys, not positions, so neither takes a <code>spatialContext</code>.</p>
<ul>
<li><strong><code>GPUCellTopology</code></strong> writes a fixed fan-out row per input cell, with stride from
<code>getCellTopologyStride(family, operation)</code>:
<ul>
<li><code>{type: 'disk', k}</code>: <code>gridDisk</code> / <code>gridDiskDistances</code>, sorted by (distance, key). Optional
<code>distances</code> column.</li>
<li><code>{type: 'ring', k}</code>: <code>gridRing</code>, sorted by key.</li>
<li><code>{type: 'parent', resolution}</code>: <code>cellToParent</code>.</li>
<li><code>{type: 'children', resolution, inputResolution}</code>: <code>cellToChildren</code>, in ascending key order.</li>
<li>Rows are zero padded and an optional <code>counts</code> column gives the valid entries per row. <code>k</code> is at
most 8 and the children stride at most 4096 (H3 depth 4, Quadbin/S2 depth 6). Invalid, masked
or wrong-resolution rows give zero rows.</li>
</ul>
</li>
<li><strong>H3 neighbors are exact.</strong> <code>H3_NEIGHBOR_WGSL</code> ports H3's <code>h3NeighborRotations</code>: base-cell
neighbor and rotation tables, class II/III digit carry tables and pentagon clockwise-offset
faces. Disks and rings are a bounded breadth-first search per thread over the six neighbor
steps. The search is integer-only and exact across icosahedron faces and pentagons. A pentagon's
disk has fewer cells, and the rest of the row is zero padded.</li>
<li><strong>Quadbin neighborhoods</strong> use Chebyshev distance on tile column and row (<code>QUADBIN_KRING</code>
style). Columns wrap across the antimeridian. Rows are clipped at the poles. A tile that the wrap
reaches twice at small zoom levels appears once.</li>
<li><strong>S2 neighborhoods</strong> count steps across the four edge neighbors, including exact integer
cube-face transitions through level 30. A diagonal contact is not a step. Disks have stride
<code>2k(k+1)+1</code>, rings <code>4k</code> (both 1 at <code>k = 0</code>); these are flat square-grid upper bounds, so
cube corners and small levels leave zero padding. Output order is (distance, key) for disks
and key for rings. Parents accept mixed levels; children require the declared <code>inputResolution</code>
and enumerate every descendant in ascending Hilbert-key order. <code>GPUS2CellHierarchy</code> remains
available for its compatibility statuses, immediate children, edge-neighbor slots and leaf ranges.</li>
<li><strong><code>GPUCellCompaction</code></strong> handles sets of cells:
<ul>
<li><code>{type: 'compact', minimumResolution?}</code> (<code>compactCells</code>): input is cells at one resolution,
which are sorted unless <code>sorted: true</code> and then deduplicated. It replaces every complete
sibling set by its parent, recursively: 4 children for Quadbin, 7 for an H3 hexagon, and for an
H3 pentagon 6 at depth 1, <code>(5 * 7^d + 1) / 6</code> in general.</li>
<li><code>{type: 'uncompact', resolution, maximumDepth?}</code> (<code>uncompactCells</code>): count, scan, then emit
the descendants at <code>resolution</code>.</li>
<li>Both write a capacity-bounded <code>{cells, status: {count, requiredCount?, overflow, droppedCount?}}</code>.
Compact output is in ascending canonical key order. Uncompact output is ascending when the
input is in path order.</li>
</ul>
</li>
</ul>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCellTopology, GPUCellCompaction} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addOperatorsCellsExample4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  cells</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellTopology>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'cells'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  diskCells</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellTopology>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'cells'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  distances</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellTopology>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'distances'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  counts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellTopology>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'counts'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  source</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellCompaction>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'source'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  candidateOverflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  compacted</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellCompaction>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'cells'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  count</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellCompaction>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'count'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  overflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellCompaction>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'overflow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">cells</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">diskCells</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">distances</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">counts</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">source</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">candidateOverflow</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">compacted</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">count</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">overflow</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCellTopology</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    family: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'h3'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, operation: {type: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'disk'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, k: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    cells, output: {cells: diskCells, distances, counts}   </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// diskCells.length = rows * 19</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCellCompaction</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    family: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'h3'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, operation: {type: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'compact'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, resolution: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">9</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    source, output: {cells: compacted, status: {count, overflow, candidateOverflow}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<ul>
<li><strong>Determinism.</strong> All operations are integer-only, with fixed sort orders. GPU results equal the
CPU oracles (h3-js and BigInt Quadbin) bit for bit, including padding.</li>
</ul>
<h4 id="how-it-computes-2">How it computes</h4>
<p>{/* lens:GPUCellTopology */}</p>
<p><a href="/luma-contributors/fn/cell-topology">View Cell topology (datum)</a></p>
<p><a href="/luma-contributors/fn/cell-topology">View Cell topology (kernel)</a></p>
<p><a href="/luma-contributors/fn/cell-topology">View Cell topology (graph)</a></p>
<p>{/* lens:GPUCellCompaction */}</p>
<p><a href="/luma-contributors/fn/cell-compaction">View Cell compaction (datum)</a></p>
<p><a href="/luma-contributors/fn/cell-compaction">View Cell compaction (kernel)</a></p>
<p><a href="/luma-contributors/fn/cell-compaction">View Cell compaction (graph)</a></p>
<h3 id="gpucellgridpath-and-gpucellmeasures"><code>GPUCellGridPath</code> and <code>GPUCellMeasures</code></h3>
<p><code>GPUCellGridPath</code>: Supports H3, Quadbin and S2 paths. Aligned GraphVectorView cell-pair and mask
rows support chunked input; complete fixed-stride paths stay within one output chunk.</p>
<p><strong><code>GPUCellGridPath</code></strong> — Computes H3, Quadbin or S2 grid distance and the cells of the grid path between origin and destination cells.</p>
<p><a href="/luma-contributors/fn/cell-grid-path">View Cell grid path (result)</a></p>
<p><strong><code>GPUCellMeasures</code></strong> — Computes the spherical area, perimeter, ordered edge lengths and pentagon flag of H3, S2 and Quadbin cells.</p>
<p><a href="/luma-contributors/fn/cell-measures">View H3 cell measures (result)</a></p>
<p>H3/S2/Quadbin grid paths and cell measures, integer-exact where possible.</p>
<p><code>GPUCellGridPath</code> consumes cell keys, so it takes no <code>spatialContext</code>.</p>
<ul>
<li><strong><code>GPUCellGridPath</code></strong> (h3 <code>grid_distance</code>, <code>grid_path_cells</code>, <code>are_neighbor_cells</code>): per pair,
<code>origins</code> and <code>destinations</code> (<code>uint32x2</code>) give <code>output.distances</code> (the H3 <code>gridDistance</code>, or
<code>GPU_CELL_GRID_DISTANCE_UNDEFINED</code> = <code>0xffffffff</code> where H3 fails: invalid input, resolution mismatch,
non-adjacent base cells, behind a pentagon's deleted sector, masked), <code>output.cells</code> (<code>gridPathCells</code>,
stride <code>maximumPathLength</code> up to 256, zero padded) and <code>output.counts</code> (the true length <code>distance + 1</code>;
above <code>maximumPathLength</code> means overflow, 0 means no path). Omit <code>cells</code> for distance only;
<code>are_neighbor_cells</code> is <code>distance == 1</code>. It is <code>cellToLocalIjk</code> with pentagon rotations and an
integer cube-round. Known deviations: about 0.2% of random pairs differ from H3 by one adjacent cell at
exact rounding ties (H3 rounds with double noise), and paths crossing pentagon base cells fail
(<code>counts = 0</code>) in about 6% of those cases. Distances matched h3 4.5.0 on 355 of 355 pairs, failures
included.</li>
<li><strong><code>GPUCellMeasures</code></strong> (h3 <code>cell_area</code>, <code>edge_length</code>, <code>is_pentagon</code>): <code>areas</code> (square meters),
<code>perimeters</code>, <code>edgeLengths</code> (stride <code>maximumEdgeCount</code> 6 to 10 for H3, 4 to 10 for S2/Quadbin;
defaults to 6 for H3 and 4 otherwise), <code>edgeCounts</code> and <code>pentagons</code>. H3 edges follow
<code>cellToBoundary</code>; S2 follows geometry face-UV order <code>(00, 01, 11, 10)</code>. Quadbin follows north, east, south,
west: north/south run along parallels and east/west along meridians. Invalid keys give all-zero
rows, valid S2/Quadbin cells have four edges and a zero pentagon flag, and edges beyond the
cell count are zero. <code>maximumEdgeCount</code> never truncates <code>edgeCounts</code>, areas or perimeters. <strong>Breaking:</strong> outputs used to
be kilometers; meters are now the default and kilometers need an explicit <code>units: 'kilometers'</code>
(then areas are square kilometers). The sphere is the WGS84 authalic sphere
(<code>GPU_EARTH_AUTHALIC_RADIUS_METERS</code>, replacing the removed <code>GPU_CELL_MEASURES_EARTH_RADIUS_KM</code>), and
the instance's <code>measures</code> field is the machine-readable description (<code>lengthModel: 'great-circle'</code>,
<code>areaModel: 'sphere-polygon'</code>, units, for H3/S2; <code>lengthModel: 'sphere-parallel-meridian'</code> and
<code>areaModel: 'sphere-rectangle'</code> for Quadbin). Cell identifiers carry no coordinates, so the class has no
<code>spatialContext</code>. Single-face hexagons are exact from lattice
offsets, within 1e-6 relative at resolutions 0 to 15. Pentagons and cells straddling a face edge use f32
boundary vectors, which resolve about 0.4 m on the ground: measured relative error 6e-7 at resolution 0,
5e-5 at 3 and 4, at most 5e-4 up to resolution 8 and 2e-2 at 9 and 10 (areas alone: 2e-5 at 4, 1.5e-4 at 8,
5e-3 at 9 and 10), so treat them as unreliable beyond resolution 10. S2 uses stable local quadratic
increments through level 30. Quadbin uses hyperbolic difference identities through zoom 26;
its root cell covers the full Mercator band and excludes the polar caps. Use a relative tolerance
of 3e-6 for S2/Quadbin GPU measures. The CPU twin <code>computeCellMeasuresOnCPU</code> and
<code>CPUCellMeasuresOperation</code> support the same families, units, word orders and output layouts;
binary64 vector differences serve as an independent S2 evaluation.
Set <code>precision: 'double-single'</code> to use the published luma.gl double-single shader module for H3
boundary projection, face-edge intersections and spherical-vector differences, including
pentagons and face-crossing cells above resolution 10. S2 uses double-single quadratic-map
coordinates and local increments, and Quadbin uses double-single Mercator coordinates and
hyperbolic functions. The option is compile-time; it changes neither ports nor float32 output
formats. It defaults to <code>'float32'</code>, preserving the existing evaluation. GPU/CPU parity specs
require relative tolerances of 2e-5 for H3 and 3e-6 for S2/Quadbin. The CPU twin accepts either option and computes
in binary64 for both. The double-single path costs more arithmetic per row and should be selected when
the precision is needed. Both graph operation forms
infer the same default edge stride from <code>family</code>. Open: directed edges and vertexes.</li>
</ul>
<h4 id="how-it-computes-3">How it computes</h4>
<p>{/* lens:GPUCellGridPath */}</p>
<p><a href="/luma-contributors/fn/cell-grid-path">View Cell grid path (datum)</a></p>
<p><a href="/luma-contributors/fn/cell-grid-path">View Cell grid path (formula)</a></p>
<p><a href="/luma-contributors/fn/cell-grid-path">View Cell grid path (kernel)</a></p>
<p><a href="/luma-contributors/fn/cell-grid-path">View Cell grid path (graph)</a></p>
<p>{/* lens:GPUCellMeasures */}</p>
<p><a href="/luma-contributors/fn/cell-measures">View H3 cell measures (datum)</a></p>
<p><a href="/luma-contributors/fn/cell-measures">View H3 cell measures (formula)</a></p>
<p><a href="/luma-contributors/fn/cell-measures">View H3 cell measures (kernel)</a></p>
<p><a href="/luma-contributors/fn/cell-measures">View H3 cell measures (graph)</a></p>
<h3 id="gpucellcover"><code>GPUCellCover</code></h3>
<p>Supports H3, Quadbin and S2. S2 compaction/outline levels are 0–30 and compaction expansion
depth is at most 15. S2 covering is limited to level-15 center containment, rather than exact
polygon intersection.</p>
<p>Polyfills polygons into H3, Quadbin or S2 cells, emitting (feature id, cell) pairs.</p>
<p><a href="/luma-contributors/fn/cell-cover">View Cell cover (result)</a></p>
<p>Polyfills polygons (with holes) into Quadbin, H3 or S2 cells, like CARTO <code>QUADBIN_POLYFILL</code> /
<code>H3_POLYFILL</code> and h3-js <code>polygonToCells</code>. The result is <code>(feature id, cell)</code> pairs that feed
<code>GPUCellAggregation</code> pre-keyed rows, <code>GPUKeyLookup</code> and <code>GPUCellCompaction</code>.</p>
<p>Maximum: <code>candidateCapacity</code> is at most <code>getGPUCellCoverMaximumCandidateCapacity(device)</code> (2^24 on a default device), and with the edge-slab index <code>positions.length + edgeSlabEntryCapacity</code> is at most <code>getGPUCellCoverMaximumEdgeSlabEntryCount(device)</code> (2^24).</p>
<ul>
<li><strong>Inputs.</strong> Polygon features use the four-level layout: <code>positions</code>
(lng/lat <code>float32x2</code>), <code>featureOffsets</code>, <code>polygonOffsets</code>, <code>ringOffsets</code>, and optional
<code>featureIds</code>. Geometry is planar in lng/lat degrees, as in h3-js and turf. Containment is
even-odd over all rings, decided exactly (exact orientation signs, a cell centre exactly on an edge
resolved by the shared Simulation-of-Simplicity tie rule of <code>utils/exact-geometry-wgsl.ts</code>).
<code>spatialContext</code> defaults to, and must be, longitude/latitude without a
metric and with linear edges (planar contexts and great-circle edges throw).</li>
<li><strong>Antimeridian and poles.</strong> A feature with a non-pole edge whose raw longitude difference exceeds
180 degrees gets no cells and increments <code>output.status.invalidCount</code>; prepare it with
<code>GPULonLatPolygonPreparation</code> first. Pre-split multipolygons and same-pole edges are accepted,
including split Fiji and Natural-Earth Antarctica. Empty rings contribute no bounds.
Full-width features enumerate full-width lattices; with <code>candidateEnumeration: 'bounds'</code>,
provision <code>candidateCapacity</code> accordingly and inspect <code>candidateCount</code> and <code>candidateOverflow</code>.
A feature reaching past the cover's latitude limit
(89 degrees for H3, 85.051129 for Quadbin) loses its polar cells and is counted in the optional
legacy <code>output.status.uncertainCount</code>. This is missing coverage, not resolved fallback.
Optional <code>status.complete</code> is zero for clipping or rejected features, independently of the
capacity flags. Without a <code>complete</code> destination, those conditions suppress <code>status.count</code>
to zero. Diagnostic selection never controls this behavior. Status is rewritten on every
encoding, so a clean replay restores completeness and readable output.</li>
<li><strong>Containment.</strong>
<ul>
<li><code>'center'</code>: the cell centre is inside the polygon.</li>
<li><code>'full'</code>: the cell lies inside the polygon.</li>
<li><code>'intersects'</code>: the cell interior meets the polygon.</li>
<li>Quadbin supports all three modes. A Quadbin tile is an axis-aligned lng/lat rectangle, so
<code>full</code> and <code>intersects</code> are exact edge-versus-open-rectangle tests. H3 supports <code>'center'</code>
only.</li>
</ul>
</li>
<li><strong>Candidates.</strong> Quadbin tests the integer-exact tile range of each feature's bounding box. H3
lays a lng/lat lattice over the bounding box, with spacing below half the minimum H3 inradius at
that resolution (measured from h3-js; the minimum sits next to a pentagon). The longitude spacing
is taken at the feature's most equatorward latitude (0 when it spans the equator), so tall
features are oversampled toward the pole rather than missing cells nearer the equator. Each lattice point
indexes its cell with <code>cellIndexH3FromLngLat</code>. The cell is emitted only from the lattice point
nearest its centre, so every cell whose centre lies in the polygon is emitted exactly once with
no sort.</li>
<li><strong>Sparse polygons (<code>candidateEnumeration</code>).</strong> A thin diagonal polygon (a river, a road buffer, a
coastline strip) or a sparse multipolygon has a bounding box that is mostly empty, so testing every
box cell is wasteful and can overflow <code>candidateCapacity</code>. Both lattices are axis aligned in
degree space (Quadbin tile rows are latitude bands, H3 sample rows are constant-latitude lines),
so per lattice row the cells that can be accepted lie in x intervals that are found by a boundary
trace plus a scanline fill, and only cells in those intervals are candidates:
<ul>
<li>The boundary trace emits, for every edge and every row its y range touches, the x span of the
edge part inside the row band. The scanline fill takes the crossings of every edge with the
row's test line (half-open in y, so a vertex on the line counts once), sorts them by row and x
(stable radix sorts) and pairs them even-odd over all rings, which gives the interior intervals.</li>
<li>Spans and interior intervals are swept per row, grown by a proven f32 slack (a few ulps of
the crossing, plus half a column for H3, whose accepted centre rounds to the lattice point) and
converted to disjoint column runs. The exact test, the cell order and the output are unchanged,
bit for bit, because the intervals contain every cell the test can accept.</li>
<li><code>candidateEnumeration: 'bounds' | 'scanline' | 'auto'</code> (compile-time, default <code>'auto'</code>). With
<code>'auto'</code> the stage is built when <code>candidateCapacity</code> is at least 65536, and each feature picks
the scanline runs on the GPU when its box has more than four times as many cells as the
scanline work (twice the rows plus the edge-row slots). A feature that does not fit
<code>scanlineSlotCapacity</code> (default <code>min(candidateCapacity, 2^20, max(16 * vertices, 16384))</code>),
has a non-finite vertex or would enumerate 2^32 candidates keeps its bounding box. The built
stage runs a fixed set of passes (two sorts and several scans over three events per slot)
whether or not a feature uses it, so size <code>scanlineSlotCapacity</code> to the polygons at hand or use
<code>'bounds'</code> for compact polygons only.</li>
<li><code>candidateCapacity</code> counts enumerated candidates, so with the stage it covers far larger
bounding boxes of thin or sparse polygons. <code>output.status.candidateCount</code> (optional) reports the
unclamped enumerated total.</li>
</ul>
</li>
<li><strong>Output.</strong> <code>{featureIds, cells (uint32x2 little-endian), status: {count, requiredCount?, overflow, candidateOverflow, complete?, candidateCount?, invalidCount?, uncertainCount?}}</code>. <code>status.overflow</code> means only that accepted cells exceeded the final
cell capacity; <code>status.candidateOverflow</code> means only candidate-capacity truncation.
For H3/Quadbin, optional <code>complete</code> is 1 only without either capacity loss, latitude clipping
or rejected antimeridian features. Without that destination, clipping/rejection suppresses
count to zero. <code>requiredCount</code> still sizes accepted retained candidates, not the whole cover
after any loss. The S2 route rejects <code>complete</code>; use its capacity flags and diagnostics.
Order is by feature, then candidate order; keys may repeat across features.
Direct counted compaction accepts this order: pass <code>{cells, status}</code> as its <code>source</code>, including
<code>complete</code> when selected. Its shared loss reader recognizes zero completeness as inherited loss.
It publishes that loss through its optional <code>candidateOverflow</code>, or suppresses count when that
destination is absent. Its final capacity <code>overflow</code> stays separate.
An outline requires ascending, distinct keys. Prepare the live prefix with counted compaction
using <code>minimumResolution: resolution</code> to sort and deduplicate without merging to coarser cells,
then pass that counted output to the outline. <code>GPUCellCompactionInput</code> and
<code>GPUCellSetOutlineInput</code> name these two public constructor declarations, as illustrated below.
The pipeline is count, scan, test, scan, write, with no atomic append, so it is deterministic.</li>
</ul>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUCellCover, GPUCellCompaction, GPUCellSetOutline,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCountedCellSource, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellCompactionInput, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellSetOutlineInput</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addOperatorsCellsExample6</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  positions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellCover>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'positions'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  featureOffsets</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellCover>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'featureOffsets'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  polygonOffsets</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellCover>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'polygonOffsets'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  ringOffsets</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellCover>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'ringOffsets'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  featureIds</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellCover>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'featureIds'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  cells</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellCover>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'cells'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  count</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellCover>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'count'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  overflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellCover>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'overflow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  candidateOverflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellCover>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'candidateOverflow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">positions</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">featureOffsets</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">polygonOffsets</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">ringOffsets</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">featureIds</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">cells</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">count</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">overflow</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">candidateOverflow</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCellCover</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    family: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'h3'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, resolution: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, containment: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'center'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    positions, featureOffsets, polygonOffsets, ringOffsets,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    candidateCapacity: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> &#x3C;&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 22</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {featureIds, cells, status: {count, overflow, candidateOverflow}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addCountedCoverOutline</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  family</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCellCompactionInput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'family'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  resolution</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  cover</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCountedCellSource</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  sorted</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCellCompactionInput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  outline</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCellSetOutlineInput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">family</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">resolution</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">cover</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">sorted</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">outline</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> compaction</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCellCompaction</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({family, source: cover,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    operation: {type: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'compact'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, resolution, minimumResolution: resolution}, output: sorted});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(compaction);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> boundary</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCellSetOutline</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({family, source: sorted, output: outline});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(boundary);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {compaction, boundary};</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<ul>
<li><strong>Accuracy.</strong>
<ul>
<li>Quadbin results equal an f32-faithful CPU oracle at resolutions 3-10 in all modes. Compared
with an independent f64 centre test there were 0 disagreements.</li>
<li>H3 <code>center</code> matches h3-js <code>polygonToCells</code> exactly at resolutions 3-7. At 8-10 it differs on
12 of about 75,000 cells. Each of those cells has its centre within 5e-5 degrees of a polygon
edge, where the f32 centre differs from the f64 one.</li>
<li>An f64 simulation of the lattice rule matches h3-js exactly, so the spacing never misses a
cell.</li>
</ul>
</li>
</ul>
<p><code>output.core</code> is an optional <code>uint32</code> column parallel to <code>output.featureIds</code> (the same length): 1 for a core
cell (a Mosaic chip, provably inside the feature) and 0 for a border cell. It works for every containment
and both families. It is conservative: a cell is core only when its center is inside and no polygon edge
enters the cell (for H3, its boundary bounding box) grown by 2e-4 degrees plus 0.1% of the cell size.
Border cells can still lie entirely inside. A join can skip the exact point-in-polygon test for points whose
cell is core.</p>
<h4 id="how-it-computes-4">How it computes</h4>
<p>{/* lens:GPUCellCover */}</p>
<p><a href="/luma-contributors/fn/cell-cover">View Cell cover (datum)</a></p>
<p><a href="/luma-contributors/fn/cell-cover">View Cell cover (kernel)</a></p>
<p><a href="/luma-contributors/fn/cell-cover">View Cell cover (graph)</a></p>
<h3 id="gpucellsetoutline"><code>GPUCellSetOutline</code></h3>
<p>Supports H3, Quadbin and S2. S2 compaction/outline levels are 0–30 and compaction expansion
depth is at most 15. S2 covering is limited to level-15 center containment, rather than exact
polygon intersection.</p>
<p>Finds the boundary edges of a sorted H3, Quadbin or S2 cell set and chains them into closed rings.</p>
<p><a href="/luma-contributors/fn/cell-set-outline">View Cell set outline (result)</a></p>
<p>The boundary edges of a set of H3, Quadbin or S2 cells, the <code>cellsToMultiPolygon</code> outline. Set <code>rings</code> to chain
the edges into closed rings with shells and holes on the GPU (<a href="#gpusegmentringassembly"><code>GPUSegmentRingAssembly</code></a>).</p>
<p>It consumes cell keys, so it takes no <code>spatialContext</code>; the segments and rings it produces are
longitude/latitude degrees. <code>edgeModel</code> and <code>outputSpatialContext.edgeModel</code> are <code>'great-circle'</code>
for H3 and <code>'linear'</code> for Quadbin; <code>outputSpatialContext.metric</code> is <code>'none'</code>.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCellSetOutline} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addOperatorsCellsExample8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  source</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellSetOutline>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'source'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  groups</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellSetOutline>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'groups'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  rows</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellSetOutline>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'rows'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  segmentCells</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellSetOutline>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'cells'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  edgeIndices</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellSetOutline>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'edgeIndices'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  endpoints</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellSetOutline>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'endpoints'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  segmentGroups</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellSetOutline>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'groups'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  count</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellSetOutline>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'count'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  candidateOverflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  overflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellSetOutline>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'overflow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  requiredCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellSetOutline>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'requiredCount'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  ringOutput</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellSetOutline>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'rings'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">source</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">groups</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">rows</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">segmentCells</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">edgeIndices</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">endpoints</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">segmentGroups</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">count</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">overflow</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">candidateOverflow</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">requiredCount</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">ringOutput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCellSetOutline</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    family: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'h3'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, source, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// source.status carries count, overflow and candidateOverflow</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    groups, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional uint32 label per row: also emit edges between different groups</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {rows, cells: segmentCells, edgeIndices, endpoints, groups: segmentGroups, status: {count, overflow, candidateOverflow, requiredCount}},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    rings: {normalizeWinding: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, output: ringOutput} </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional, see below</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<ul>
<li>The output columns share one capacity: <code>rows</code> (the input row, also the compact ID column), <code>cells</code>,
<code>edgeIndices</code>, <code>endpoints</code> (<code>float32x4</code>: lng0, lat0, lng1, lat1), optional <code>groups</code> and <code>status</code> with <code>count</code> (clamped),
<code>overflow</code> and optional <code>requiredCount</code>.</li>
<li>An edge is emitted when the neighbor across it is absent, or has a different group label. With <code>groups</code>,
a border between two groups is emitted from both sides, tagged with each side's group.</li>
<li>Order is by <code>(input row, edge index)</code>: classify, inclusive scan, write, with no atomics, so it is
deterministic.</li>
<li>H3: edge <code>e</code> is the <code>e</code>-th edge of <code>cellToBoundary</code> (up to 10 slots with distortion vertices, so such an
edge appears as two segments). The neighbor across it is the H3 neighbor whose center is nearest the
edge midpoint, a geometric rule validated against h3-js on hexagons, a pentagon disk and distortion
cells. Quadbin: 0 north, 1 east, 2 south, 3 west; columns wrap, and rows beyond the poles are absent, so
the map edge is an outline edge.</li>
<li>Membership is a binary search, so the input must be sorted and distinct. Invalid keys never emit.</li>
<li>Endpoints are f32 longitude/latitude degrees. H3 cells that straddle the antimeridian keep their
<code>cellToBoundary</code> longitudes, so a segment can span more than 180 degrees. S2 is supported for
same-level rows at levels 0–30, with exact integer face-transition neighbors; its output edges
are great-circle arcs. Other families (quadkey, geohash, A5) are not supported. Pass
<code>outline.outputSpatialContext</code> to downstream geometry consumers.</li>
<li>Segments are directed with the cell interior on a fixed side: <code>outline.interiorSide</code> is <code>'left'</code> for H3
(counter-clockwise shells) and <code>'right'</code> for Quadbin (clockwise shells).</li>
<li><code>rings: {vertexTolerance?, normalizeWinding?, output: GPUSegmentRingAssemblyOutput}</code> composes
<code>GPUSegmentRingAssembly</code> after the outline, with <code>output.endpoints</code>, <code>output.status.count</code> and <code>output.groups</code>
as its inputs, <code>outputSpatialContext</code> as its context and <code>interiorSide</code> taken from the family. Use <code>normalizeWinding: true</code> for
counter-clockwise shells and clockwise holes in both families. Without <code>rings</code>, hole detection and ring
orientation are left to the caller.
When local <code>output.status.overflow</code> or either <code>source.status.overflow</code>/<code>candidateOverflow</code>
is nonzero, nested assembly receives zero segments:
ring counts and offsets are cleared, and optional polygon assembly is empty. This suppresses a
closed retained prefix that could silently omit other components. Nested overflow describes
assembly's own capacity; inspect both outline <code>overflow</code> and <code>candidateOverflow</code> and the
producer's loss evidence to distinguish suppression from an empty cell set. Complete frames resume assembly automatically without recompiling.
Output maps and nested status views are captured at construction. Replacing or mutating the
caller's maps afterward cannot reconnect the writer, publisher, overflow gate or assembler;
update per-frame buffer contents through the original views instead.</li>
</ul>
<p>For an east-west edge of ground length <code>L</code> at latitude <code>phi</code>, the great-circle arc deviates from
the degree-straight edge by approximately <code>tan(phi) * L² / (8R)</code>. For average H3 edge lengths at 45°N:</p>
<table>
<thead>
<tr>
<th>H3 resolution</th>
<th>Average edge length</th>
<th>Approximate deviation</th>
</tr>
</thead>
<tbody>
<tr>
<td>0</td>
<td>1281 km</td>
<td>32 km</td>
</tr>
<tr>
<td>1</td>
<td>483 km</td>
<td>4.6 km</td>
</tr>
<tr>
<td>2</td>
<td>183 km</td>
<td>660 m</td>
</tr>
<tr>
<td>3</td>
<td>69 km</td>
<td>93 m</td>
</tr>
<tr>
<td>4</td>
<td>26 km</td>
<td>13 m</td>
</tr>
<tr>
<td>5</td>
<td>9.9 km</td>
<td>1.9 m</td>
</tr>
</tbody>
</table>
<p>Run outlines of H3 resolution &#x3C;= 4 through <code>GPULonLatPolygonPreparation</code> with
<code>spatialContext.edgeModel: 'great-circle'</code> before linear consumers. At resolution >= 5, the
average-edge approximation at 45°N is within 2 m; this is not a global bound (multiply the table's
deviations by about 1.7 at 60°). Preparing preserves the declared great-circle meaning while
producing a linear output context. Global or antimeridian-crossing rings also need preparation.</p>
<h4 id="how-it-computes-5">How it computes</h4>
<p>{/* lens:GPUCellSetOutline */}</p>
<p><a href="/luma-contributors/fn/cell-set-outline">View Cell set outline (datum)</a></p>
<p><a href="/luma-contributors/fn/cell-set-outline">View Cell set outline (kernel)</a></p>
<p><a href="/luma-contributors/fn/cell-set-outline">View Cell set outline (graph)</a></p>
<h3 id="gpusegmentringassembly"><code>GPUSegmentRingAssembly</code></h3>
<p>vertexTolerance must round to positive finite float32 (at least 2^-149); caller and scratch bindings
are checked before graph declarations.</p>
<p>Chains directed boundary segments into closed rings with shell and hole classification.</p>
<p><a href="/luma-contributors/fn/segment-ring-assembly">View Segment ring assembly (result)</a></p>
<p>Chains directed boundary segments into closed rings on the GPU, the ring-assembly step of
<code>cellsToMultiPolygon</code>. It consumes <code>GPUCellSetOutline</code> output, or any <code>float32x4</code> segment list whose
vertices meet within a tolerance.</p>
<p><code>spatialContext</code> replaces the former <code>geographic</code> flag. It defaults to native planar coordinates (<strong>behavior change:</strong> <code>geographic</code> defaulted to true). A <code>longitude-latitude</code> context with metric <code>'none'</code> scales x differences by <code>cos(latitude)</code> (clamped at 0.01) when comparing turns at shared vertices; great-circle and other metrics are rejected because ring assembly measures nothing, and <code>vertexTolerance</code> stays in position units. For ordinary rings, hole detection uses the exact orientation of the turn at the lowest
vertex (smallest y, then x), falling back to the float32 area sign when that turn is zero. This
keeps the orientation of a sliver ring whose float32 shoelace sum cancels.</p>
<p>The resolved <code>spatialContext</code> describes both input and output. For longitude/latitude it preserves
the input <code>edgeModel</code>, including omission; both <code>'linear'</code> and <code>'great-circle'</code> edges are accepted
with metric <code>'none'</code>. Pass <code>outline.outputSpatialContext</code> when assembling cell outline segments.
Prepare global or antimeridian-crossing rings with <code>GPULonLatPolygonPreparation</code> before polygon
consumers, and prepare great-circle rings before consumers that require linear edges.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUSegmentRingAssembly} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addOperatorsCellsExample10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  endpoints</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSegmentRingAssembly>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'endpoints'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  segmentStatus</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSegmentRingAssembly>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'segmentStatus'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  ringCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  groups</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSegmentRingAssembly>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'groups'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  ringOffsets</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSegmentRingAssembly>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'ringOffsets'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  positions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSegmentRingAssembly>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'positions'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  ringAreas</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSegmentRingAssembly>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'ringAreas'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  ringIsHole</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSegmentRingAssembly>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'ringIsHole'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  ringShells</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSegmentRingAssembly>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'ringShells'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  ringGroups</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSegmentRingAssembly>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'ringGroups'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  segmentRings</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSegmentRingAssembly>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'segmentRings'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  segmentVertices</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSegmentRingAssembly>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'segmentVertices'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  segmentFlags</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSegmentRingAssembly>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'segmentFlags'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  polygonPositions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSegmentRingAssembly>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'polygons'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'positions'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  polygonRingOffsets</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSegmentRingAssembly>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'polygons'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'ringOffsets'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  polygonOffsets</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSegmentRingAssembly>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'polygons'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'polygonOffsets'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  featureOffsets</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSegmentRingAssembly>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'polygons'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'featureOffsets'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  overflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSegmentRingAssembly>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'overflow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  requiredCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSegmentRingAssembly>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'requiredCount'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  openSegmentCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSegmentRingAssembly>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'openSegmentCount'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  touchingSegmentCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSegmentRingAssembly>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'touchingSegmentCount'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">endpoints</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">segmentStatus</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">ringCount</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">groups</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">ringOffsets</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">positions</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">ringAreas</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">ringIsHole</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">ringShells</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">ringGroups</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">segmentRings</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">segmentVertices</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">segmentFlags</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">polygonPositions</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">polygonRingOffsets</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">polygonOffsets</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">featureOffsets</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">overflow</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">requiredCount</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">openSegmentCount</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">touchingSegmentCount</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSegmentRingAssembly</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    endpoints, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// float32x4 (x0, y0, x1, y1), e.g. GPUCellSetOutline output.endpoints</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    segmentStatus, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// producer count, overflow and candidateOverflow, separate from ring status</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    groups, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional uint32 per segment: rings never mix groups</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    vertexTolerance: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">5e-5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// compile-time Chebyshev matching distance, input units</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    interiorSide: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'left'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// side of each segment that is filled ('left': counter-clockwise shells)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    normalizeWinding: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// shells counter-clockwise, holes clockwise (RFC 7946)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    splitTouchingRings: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// default</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    spatialContext: {coordinateSpace: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'longitude-latitude'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, metric: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'none'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// cos(lat) in turn comparisons; omit for planar</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      ringOffsets, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// uint32, ringCapacity + 1</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      positions, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// float32x2, vertex capacity</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      ringAreas, ringIsHole, ringShells, ringGroups, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional, ringCapacity rows</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      segmentRings, segmentVertices, segmentFlags, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional, one row per input segment</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      polygons: {kind: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'polygons'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, positions: polygonPositions, ringOffsets: polygonRingOffsets,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">        polygonOffsets, featureOffsets}, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// optional four-level polygon port</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      status: {count: ringCount, overflow, requiredCount, openSegmentCount, touchingSegmentCount}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<ul>
<li><strong>Layout.</strong> GeoArrow style: ring <code>r</code> is <code>positions[ringOffsets[r] .. ringOffsets[r + 1])</code>, closed (the last
vertex repeats the first). Rings are ordered by their lowest input segment index; a ring starts at that
segment and follows its direction (or is reversed by <code>normalizeWinding</code>). Offsets past <code>status.count</code> repeat the
final offset.</li>
<li><strong>Matching.</strong> Each segment end is matched to segments that start within <code>vertexTolerance</code> in the same
group. Quadbin vertices are bit-exact. H3 vertices of neighboring cells agree within float32 round-off
(below 5e-5 degrees). Pick a tolerance of at least four times the float32 spacing of the coordinates
and well below the shortest segment. <code>GPUCellSetOutline</code> keeps 5e-5 degrees as its own preset
(<code>GPU_CELL_SET_OUTLINE_VERTEX_TOLERANCE</code>), valid up to H3 resolution 12 and Quadbin zoom 22. Pass about
a quarter of the shortest edge for finer cells.</li>
<li><strong>Shells and holes.</strong> The signed area (shoelace, relative to the first vertex) is compared with
<code>interiorSide</code>. With <code>'left'</code>, shells are counter-clockwise. <code>ringIsHole</code> flags holes. <code>ringShells</code>
assigns holes to enclosing shells in the same group and shells to themselves. A hole without a
shell receives <code>GPU_SEGMENT_RING_ASSEMBLY_NONE</code>. When both shells contain the hole and one
bounding box is a proper subset of the other, the shell with the smaller box takes precedence.
For equal or non-nested boxes, the smaller published absolute area wins. If the published
magnitudes are equal and nonzero and both shells used the wide shoelace calculation, the smaller
exact unsigned shoelace magnitude wins. The lowest ring index breaks a remaining tie,
independently of BVH order. For a tied ordinary shell and wide shell, the ring-index rule can
choose the larger exact area.
Until 2026-11-11 the choice was the smallest float32 area among shells larger than the hole,
which left a hole unowned or gave it to an outer shell when a thin shell and its hole had areas
that rounded to the wrong order. A BVH over shell boxes rejects whole subtrees whose bounds
cannot contain the hole box. Its two-word Morton key interleaves every bit of the ordered
float32 centers, avoiding global-extent quantization so distant shells cannot collapse nearby
shells into an unresolved key tie. Only candidate shells receive a vertex walk. Containment
uses a symbolic probe infinitesimally beside the midpoint of the hole's first edge, on the side
away from the hole, so a hole whose edge runs along another ring can still be assigned.
A ring of area 0 is an empty walk and is left out of <code>polygons</code>. A face thinner than one
float32 step whose float32 area sums to exactly 0, but which has an exact nonzero turn at a
lowest vertex it passes once, reports <code>1.17549435e-38</code> with the sign of that turn in <code>ringAreas</code>
and is kept.</li>
<li><strong>Touching vertices.</strong> When more than one segment starts at a segment's end vertex (Quadbin cells that
meet at a corner; H3 hexagons never do), the continuation is the outgoing segment that turns tightest
toward the interior, so regions that touch at a point stay separate rings. The turns
are ordered exactly: at the shared vertex when every candidate starts on it, and otherwise (a candidate
matched within <code>vertexTolerance</code> but not equal) by the exact signs of the cross products of the segment
directions <code>end - start</code>, computed from the four endpoints. Until 2026-11-11 those signs were taken
from the float32 differences, which round when the two ends of a segment differ in magnitude; with
edges about 1e-7 radians apart at a matched vertex that lost rings. Longitude/latitude input is ordered
by the same exact tests: its turns are measured with longitude differences scaled by the cosine of the
latitude, a positive scale of one axis, which changes no orientation sign and so no order. An ordinary
finite comparison uses the float32 pseudo-angle key when the exact predicate cannot certify a sign. A candidate that exactly reverses the incoming segment (and is
not removed as its paired or cancelled twin) is the tightest turn for either <code>interiorSide</code>, so a scene
and its mirror image with the interior on the other side give the same rings; until 2026-11-11 it was
the first choice for <code>'left'</code> and the last for <code>'right'</code>, and a square with a zero-width spike came back
as two rings with the interior on the left and as one ring with two open segments when mirrored. With <code>splitTouchingRings</code> a
second tracing pass swaps the continuations of segment pairs that end at one vertex and lie on one ring,
so two holes meeting at a corner, or a hole pinched to its shell, become simple rings. Choices taken
twice resolve to the lowest segment index. <code>status.touchingSegmentCount</code> and <code>segmentFlags</code>
(<code>GPU_SEGMENT_RING_ASSEMBLY_FLAG_TOUCHING</code> 1, <code>_DANGLING</code> 2, <code>_CONFLICT</code> 4) expose the ambiguity.</li>
<li><strong>Open chains</strong> (dangling ends, tolerance misses, truncated input) emit no ring and are counted in
<code>status.openSegmentCount</code>.</li>
<li><strong>Cancelling pairs.</strong> <code>cancelOpposingSegments</code> removes exact <code>a -> b</code> and <code>b -> a</code> pairs within a group
before tracing (they are flagged <code>GPU_SEGMENT_RING_ASSEMBLY_FLAG_CANCELLED</code>, 8, and not counted as open).
<code>GPUIsobandRings</code> uses it for the edges shared by two cells. <code>output.polygons.shellGroups</code> gives the
group of each polygon's shell. Unused rows hold <code>0xffffffff</code>.</li>
<li><strong>H3 pentagons.</strong> Rings of three mid-latitude pentagons (resolutions 2, 3 and 5, alone, in disks, as holes
and open rings) equal h3-js <code>cellsToMultiPolygon</code>. The two polar pentagons enclose a pole, so their rings
have no planar lng/lat orientation.</li>
<li><strong>Bounded output.</strong> Rings are written whole, as a prefix: <code>status.count</code> is the number written, <code>status.overflow</code> is 1
when ring or vertex capacity dropped rings, and <code>status.requiredCount</code> is the full ring count.</li>
<li><strong>Polygon layout.</strong> <code>output.polygons</code> regroups the rings as GeoArrow polygons (a shell, then its holes;
the closing vertex dropped; holes without a shell dropped) with GPU-written, flat-padded offsets over
fixed-length views. Every polygon is one feature, <code>featureOffsets</code> is an identity prefix padded with
<code>polygonCount</code>, and optional <code>shellGroups</code> carries the shell’s input group. It plugs into
the <code>polygons</code> port of <code>GPUPointInPolygonJoin</code> (<code>positions</code>, <code>featureOffsets</code>, <code>polygonOffsets</code>, <code>ringOffsets</code>): the join's
compile-time topology is the ring capacity and unused polygons and rings are empty.</li>
<li>Deterministic (integer atomics only). The cost is two pointer-jumping phases of <code>ceil(log2(rows))</code>
dispatches each (plus the second tracing pass), a sort and scans. Rings that cross the antimeridian keep
the input longitudes; use <code>GPULonLatPolygonPreparation</code> for global or antimeridian-crossing rings.</li>
</ul>
<h4 id="extreme-finite-coordinates">Extreme finite coordinates</h4>
<p>The default <code>vertexTolerance</code> is <code>extent * 2^-21</code>, where <code>extent</code> is the largest
axis difference from the start of the first live segment with two finite
endpoints to any endpoint of a finite live segment. When subtraction could
overflow float32, assembly measures the difference in quarter units and restores
the scale when deriving the tolerance. An explicit tolerance keeps matching in
ordinary groups independent of distant groups. Matching and turn comparisons
use exact significands for extreme and subnormal coordinates. Segments with a
non-finite endpoint are excluded from successor matching and reverse
cancellation and set <code>status.overflow</code>.</p>
<p>A ring with any coordinate of magnitude at least <code>2^46</code> or with a subnormal
coordinate uses an exact shoelace sum for orientation and area. Written vertices
retain their input float32 bits. The area is rounded to float32, with a signed
minimum normal value for nonzero magnitudes below the normal range. An area
outside the finite float32 range is clamped to the signed largest finite value
and sets <code>status.overflow = 1</code>, even when <code>ringAreas</code> is omitted. The closed ring
and its offsets remain available within the output capacities.</p>
<p>Wide shell containment uses the symbolic side of the midpoint of the hole's
first edge, including when a subnormal vertex lies away from the ring's bounds.
The signed float32 areas are published in ring order, and <code>output.polygons</code> groups
holes with their selected shells.</p>
<p>The shell index stores four float32 bounds and three metadata words per reserved
ring. For shell ownership, the planner can reserve 19 uint32 words per exact area
key slot. The slot count is capped at the smallest of the ring capacity,
<code>floor(endpoint row count / 3)</code>, and <code>floor((position capacity - 1) / 3)</code>.
The position bound leaves room for a closing vertex. The planner distributes
the key words across the shell record, ring offset and BVH leaf ID bindings
within the device's storage binding and buffer limits. This adds scratch storage
while keeping shell traversal at eight storage bindings. Isoband rings, cell-set
outline, coverage dissolve, polygon overlay and polygonize check the same shell
layout before declaring graph resources when they request shell ownership.</p>
<h4 id="how-it-computes-6">How it computes</h4>
<p>{/* lens:GPUSegmentRingAssembly */}</p>
<p><a href="/luma-contributors/fn/segment-ring-assembly">View Segment ring assembly (datum)</a></p>
<p><a href="/luma-contributors/fn/segment-ring-assembly">View Segment ring assembly (kernel)</a></p>
<p><a href="/luma-contributors/fn/segment-ring-assembly">View Segment ring assembly (graph)</a></p>
<h3 id="gpulinenoding-gpupolygonize-and-gpumakevalid"><code>GPULineNoding</code>, <code>GPUPolygonize</code> and <code>GPUMakeValid</code></h3>
<p><strong><code>GPULineNoding</code></strong> — Splits planar linework at crossings, touches and overlaps into atomic segments with source provenance.</p>
<p><a href="/luma-contributors/fn/line-noding">View Line noding (result)</a></p>
<p><strong><code>GPUPolygonize</code></strong> — Builds every bounded polygon face from planar linework, as shapely <code>polygonize</code> does.</p>
<p><a href="/luma-contributors/fn/polygonize">View Polygonize (result)</a></p>
<p><strong><code>GPUMakeValid</code></strong> — Repairs each polygon feature into valid faces, keeping those covered by an odd number of source rings.</p>
<p><a href="/luma-contributors/fn/make-valid">View Make valid (result)</a></p>
<p>These contributors form the bounded planar geometry-topology substrate:</p>
<ul>
<li><code>GPULineNoding</code> splits arbitrary finite linework at crossings, touches, both ends of collinear
overlaps, and repeated vertices. Each atomic <code>GPUNodedSegmentPort</code> row carries source feature,
line/ring, original edge, and normalized start/end parameter provenance. Segment pairs the exact
predicates cannot certify (no split is made for them) and non-finite input vertices set <code>candidateOverflow</code>
whether or not <code>output.status.uncertainCount</code> is wired. Such input sets <code>candidateOverflow</code>;
increasing final segment capacity cannot repair it. <code>GPULineSplit</code> reports the same incomplete
split input in <code>pieces.status.overflow</code>.
Optional <code>lines.featureOffsets</code> groups line parts into logical features; empty features retain
their row. <code>sourceFeatureIds</code> uses the feature's optional <code>sourceIds</code> value, or its feature row.
<code>sourceRingIds</code> remains the input line-part row and <code>sourceEdgeIds</code> the global start-vertex row.
Each atomic segment retains the splitter's recorded source edge, including overlapping and
retraced traversals; provenance is not reassigned by geometric proximity. A retraced closing
edge retains the last ring vertex's row and its own forward parameter interval. Ordinary
projections retain their original dot-product arithmetic. When the operand exponents indicate
a risk of overflow or underflow, the projection scales the differences by a common power of two
and uses a coordinate ratio for an axis-aligned edge. For a horizontal edge from zero to <code>2^-63</code>,
a split at <code>2^-88</code> gives the exact parameter <code>2^-25</code>.
Noding inserts intersections across parts without adding a connecting edge between them.
Snap-rounded noding preserves this same feature/part provenance after routing segments
through the reported lattice; the feature level changes ownership, not the snap grid.</li>
<li><code>GPUPolygonize</code> expands each noded segment into two directed edges, assigns deterministic left-face
ownership, omits the unbounded and zero-area faces, and emits canonical polygon features. It
emits every bounded face (shapely <code>polygonize</code> semantics): the hole of a holed ring comes back as
its own polygon. Its diagnostics classify source edges as closed-ring, open-chain, cut, dangle,
and unused.
Before face traversal, polygonize recursively removes degree-one edges within each group.
Edges whose endpoints collapse within the vertex tolerance contribute no degree but retain
their diagnostic rows. With a positive tolerance, pruning treats endpoint contacts as direct incidences: each endpoint
counts the live endpoints of other edges within the tolerance, never through an intermediate
endpoint, and an edge is peeled when one endpoint has no remaining contact. Two corners farther
apart than the tolerance are never identified, so at tolerance 1/8 the triangle
<code>(0,0),(3/16,0),(2,4)</code> keeps its area-3/8 face beside the exterior dangle
<code>(3/32,-1/16)->(3/32,-2)</code> in either source order. Overlapping tolerance neighborhoods preserve
valid continuations regardless of input order. Its lookup sorts by group and both spatial cell
coordinates, checking only nine neighboring cells with the true Chebyshev tolerance. Cell keys
depend on the declared <code>vertexTolerance</code> and endpoint coordinates, so adding a distant group
leaves a group's cell sizes unchanged. The lookup skips distant rows in the same coordinate column.
Removed edges remain in the noded and directed output rows and receive open-chain, dangle and
unused bits (<code>26</code>), rather than cut bits. Thus an inward spur cannot destroy its square's face,
and every edge of a three-edge open chain is a dangle, including its middle edge. Duplicate
geometric edges share a peeling decision and do not artificially increase vertex degree.
Retraced source edges keep separate diagnostic rows and inherit their traversal owner's flags;
caller buffer contents are replaced on every submission, including duplicate directed edges.
Multipart <code>lines.featureOffsets</code> makes each logical feature its own polygonization group by
default. Optional <code>groupIds</code> then has one row per logical feature and can combine features
deliberately. Polygon <code>sourceIds</code> carries the group value; noded/directed provenance separately
carries the input feature's caller ID. Without feature offsets, the existing shared default
group and per-line <code>groupIds</code> contract is unchanged. Both exact and snap-rounded noding routes
preserve feature grouping and part rows.</li>
<li><code>GPUMakeValid</code> applies the same pipeline independently to every input polygon feature, then keeps a
face only when the feature's source rings cover it an odd number of times. The fill rule is source
parity (even-odd), the GEOS <code>make_valid</code> linework method that shapely uses: a valid polygon with a
hole returns the annulus only (no second polygon filling the hole), an island inside a hole is kept
as its own polygon, and the doubly covered lens of mutually crossing rings is dropped. It repairs
self-crossing and mutually crossing rings into bounded polygon faces; dimensional collapse remains
available through diagnostics rather than being converted to mixed geometry. Parity is probed
exactly at the symbolic point infinitesimally left of the midpoint of the first edge of each face
shell (the shared probe of <code>utils/exact-geometry-wgsl.ts</code>; strictly inside the face, no rounded
sample point: the ray's height is the exact midpoint of the edge's two heights, so an edge one
float32 step tall is handled), one thread per face. Stable sorts order segments by height, then
exact uint32 source group. Each face binary-searches its group's contiguous leaf range before
traversing the height BVH; node ranges outside that group are pruned before testing segments.
Group ID gaps, outliers and float32 collisions therefore do not broaden the candidate search.
Inclusive height bounds retain edges on the symbolic ray. Candidates on both sides of
the probe are retained to preserve the uncertainty fallback. A face whose
orientation cannot be certified is kept. <code>status.count</code> is the number of kept polygons. Rings close
implicitly: the edge from a ring's last vertex back to its first is always part of the boundary,
whether or not the ring repeats its first vertex. <code>GPULineNoding</code> emits no zero-length row for a
repeated vertex.</li>
</ul>
<p>All three require an explicit <code>GPUTopologyPrecisionPolicy</code>. The current policy uses the shared exact
orientation predicates with an uncertainty counter, float32 coordinate storage, and a caller-chosen
Chebyshev vertex tolerance. For <code>GPULineNoding</code>, <code>requiredCount</code> is exact when <code>candidateOverflow</code> is
zero. For <code>GPUPolygonize</code> and <code>GPUMakeValid</code>, <code>status.requiredRingCount</code> is the unclamped ring-assembly
requirement (every directed face ring, including holes and unbounded walks), for sizing ring capacity
when noding is complete. <code>status.count</code> counts written features, after parity filtering for make-valid.
There is no <code>status.requiredCount</code>: an exact feature requirement is unknown after ring loss.
Both polygonize and make-valid reject a final <code>requiredCount</code> at construction, even when
<code>requiredRingCount</code> is also present. Noded and directed statuses retain their own <code>requiredCount</code>.
For polygonize, <code>output.polygons.positions.length</code> also bounds the intermediate directed-ring
vertex scratch, including each walk's closing vertex and unbounded walks. It must hold those
walks to avoid vertex overflow even when the final bounded polygons need fewer vertices. For
example, two disjoint triangles require 16 scratch vertices (four walks of four vertices) but
publish only six polygon vertices. With only 12 rows, the fourth walk's directed <code>ringIds</code> are
<code>GPU_TOPOLOGY_NONE</code>, <code>requiredRingCount</code> remains four, and final <code>overflow</code> is one.
<strong>Breaking (2026-11-17):</strong> rename the former ring-valued <code>status.requiredCount</code> to <code>requiredRingCount</code>.
Every supplied status view at the top-level, noded and directed destinations must be packed
<code>uint32</code> with at least one row; polygonize and make-valid validate these scalars at construction,
before any optional uncertainty destination is replaced internally. Declared status fields,
including inherited fields and retired names, are captured once; the validated views are the
ones bound by the graph. Writable status ranges across all three destinations must be disjoint
when they have different meanings or stages, including <code>count</code> and <code>requiredRingCount</code>.
The three copies of <code>uncertainCount</code> may intentionally share storage, because each publishes
the same count. Sharing an uncertainty counter with a capacity flag is refused at construction.
<code>overflow</code> always describes the current port's final capacity: segments for noding, directed edges
for the directed port, and rings/vertices for polygon publication. Directed requirements are twice
the noded segment requirement, so a full directed buffer can still overflow. <code>candidateOverflow</code>
reports intermediate loss or uncertainty separately. At polygon publication it includes noded
segment truncation as well as incomplete intersection/snap-rounding candidates. Check both flags
before using geometry or trusting requirements. Every supplied <code>uncertainCount</code> destination
(top-level, noded and directed) receives the same count on every submission, including zero.
<code>GPUMakeValid</code> refuses <code>invalidCount</code>, <code>iterationCount</code>, <code>converged</code>, <code>iterationLimitReached</code>
and <code>approximation</code> at all three status destinations: topology repair does not publish those
inherited vocabulary fields. Omit them and inspect <code>candidateOverflow</code>, <code>uncertainCount</code> and
the per-edge diagnostics for incomplete or collapsed input.
<code>GPULineNoding</code>, <code>GPUSnapRoundedNoding</code> and <code>GPUPolygonize</code> also refuse those five fields
at construction. Their <code>GPUTopologyStatusPort</code> exposes only cardinality, capacity and
uncertainty: these fixed-pass operations do not publish validation or iterative solver status.
Make-valid groups internally by feature row and maps retained rows to caller <code>sourceIds</code> only at
publication; all uint32 identities, including <code>0xffffffff</code>, are accepted in the active prefix.
Make-valid snapshots construction options and nested input/output maps while preserving GPU
view identities. Later mutations of caller maps do not change the contributor's bindings.
No CPU readback or compatibility adapter is involved.</p>
<p>Maximum: <code>positions</code> has at most <code>getGPUSegmentIntersectionMaximumVertexCount(device)</code> (4194304 on a default device: the 32-byte segment-table row per vertex must fit one storage binding) rows, and the line (or ring) count plus four times <code>intersectionCapacity</code> is at most <code>getGPULineSplitMaximumPieceBound(device)</code> (4194304 on a default device, the 32-byte piece-table row). Each contributor validates both under its own ID.</p>
<p>Planar only: <code>spatialContext</code> defaults to native planar coordinates and a longitude-latitude context throws; project to a planar frame first (<code>createGPULocalFrame</code>, <code>GPULocalFrameProjection</code>). The resolved context is passed on to the noding and ring-assembly stages.</p>
<h4 id="how-it-computes-7">How it computes</h4>
<p>{/* lens:GPULineNoding */}</p>
<p><a href="/luma-contributors/fn/line-noding">View Line noding (datum)</a></p>
<p><a href="/luma-contributors/fn/line-noding">View Line noding (kernel)</a></p>
<p><a href="/luma-contributors/fn/line-noding">View Line noding (graph)</a></p>
<p>{/* lens:GPUPolygonize */}</p>
<p><a href="/luma-contributors/fn/polygonize">View Polygonize (datum)</a></p>
<p><a href="/luma-contributors/fn/polygonize">View Polygonize (kernel)</a></p>
<p><a href="/luma-contributors/fn/polygonize">View Polygonize (graph)</a></p>
<p>{/* lens:GPUMakeValid */}</p>
<p><a href="/luma-contributors/fn/make-valid">View Make valid (datum)</a></p>
<p><a href="/luma-contributors/fn/make-valid">View Make valid (kernel)</a></p>
<p><a href="/luma-contributors/fn/make-valid">View Make valid (graph)</a></p>
<h3 id="sum-saturation-and-downstream-maps">Sum saturation and downstream maps</h3>
<p>The per-row limit is <code>CELL_MAXIMUM_SCALED_VALUE = 2^62 - 2^38</code> (4611685743549480960).
Even when a final total fits signed64, a scaled row can already have lost magnitude before merging:
with <code>sumScale: 1</code>, one retained value <code>2^62</code> publishes 4611685743549480960 and sets <code>sumOverflow</code>.
Exactness requires every rounded float32 scaled row to fit this row clamp, all retained contributions
to be available, and every published intermediate/final signed sum to fit without saturation.</p>
<p>Tiled aggregation retains a signed 96-bit accumulator through the retained-key merge and
applies final accumulator saturation only once, to signed 64-bit, at final publication.
This final-only rule does not remove the earlier per-row clamp. Tile boundaries do not change
the merged sum of the already clamped/scaled contributions when its final total is representable. A clamped row belonging only to a dropped key does not set the retained
table's <code>status.sumOverflow</code>; final <code>overflow</code> still reports dropped cells. Pyramids privately
carry saturation through intermediate levels when a downstream sum flag is requested; public
sum flags remain optional. A saturated published fine-level sum cannot later recover cancellation.</p>
<p>Keep three loss domains separate: <code>sumOverflow</code> means signed-sum saturation,
<code>candidateOverflow</code> means source-table loss, and <code>overflow</code> means this destination lost keys.
Forward named source <code>overflow</code>, <code>candidateOverflow</code> and <code>sumOverflow</code> views with a table.
For <code>measure: 'sum'</code>, saturation in either source suppresses all occupied numeric comparison
columns to NaN, even without an output sum-status view. Period-comparison recipes allocate
source and comparison sum flags and map suppressed sums to the no-data color. Count comparisons,
retained keys, presence and cardinalities remain usable; the documented empty-tail values remain
unchanged. A complete sum comparison requires all three loss domains clear.</p>
<p>Signed cell sums share the little-endian word/scale layout of
<code>decodeGPUGroupSum(words, row, sumScale)</code>: an exact signed <code>scaledInteger</code> and its binary64
<code>value</code>. Check <code>sumOverflow</code> before treating that decoded integer as the unclamped sum.
Plan allocation with <code>GPUCellPyramid.getExecutionPlan(shape, deviceLimits)</code>; level counts are
retained counts, not full requirements after loss.</p>
<p>The planner takes numeric shapes without allocating buffers: <code>rowCount</code> is the total input
row count, <code>inputChunkRowCounts</code> are the ordered chunk lengths (default one chunk), and
<code>levelCapacities</code> are allocated cell rows, finest first. <code>hasValues</code> declares a value column;
<code>includeLevelCounts</code> requests the count slots. <code>levelColumns</code> has one selection per level,
using booleans <code>fixedPointSum</code>, <code>sum</code>, <code>minimum</code>, <code>maximum</code> and <code>requiredCount</code>. Omitting it
conservatively plans every value column when <code>hasValues</code> is true, plus required counts;
explicit selections infer the finer-level intermediates needed by coarser levels.</p>
<p>Inspect <code>feasible</code>, <code>constraints</code>, <code>bindingRequirements</code> (bytes and scope), and
<code>stageRequirements</code> (storage binding count and workgroup lanes per stage). Both packed and
tiled routes require <strong>256 lanes</strong> within both <code>maxComputeInvocationsPerWorkgroup</code> and
<code>maxComputeWorkgroupSizeX</code>; storage binding limits also apply (the table stage needs seven,
and finishing all three float columns together needs eight). <code>GPUCellPyramid.limits</code> exposes
the numeric contracts. The input domain maximum is <strong>2,147,483,648 rows</strong> across all chunks,
and the power-of-two scratch tile maximum is <strong>1,073,741,824 rows per tile</strong>. The <strong>32,768-command</strong>
budget applies to the conservative whole-pyramid estimate, which includes aggregation, every
rollup, and the parameter upload and dispatch for optional level-count packing. Inspect
<code>commands.totalUpperBound</code> in the execution plan before allocating the tables.</p>
<p>Without an explicit tile width, automatic scratch is packed at
<code>rowCount * 4 &#x3C;= min(maxStorageBufferBindingSize, maxBufferSize)</code> and tiled above it;
<code>scratchMode: 'packed'</code> forces packed scratch. An explicit <code>scratchTileSize</code> in rows selects
tiling when the input is larger, unless packed is forced. Coarser levels remain packed.
An infeasible plan's optional <code>validAlternative</code> searches device-derived power-of-two tile
widths independently of a rejected explicit width; inspect feasibility again with the returned
settings. Planning does not validate actual view offsets, aliases, graph ownership or family/
resolution and column relationships; construction and lowering still check them.</p>
<p>For outline and compaction, <code>requiredCount</code> sizes the <strong>retained input</strong>, not the complete
source after loss. In a zoom-2 Quadbin world with wrapped longitude, omit tile <code>(0,0)</code> from
the 16 cells and the remaining 15 need 10 outline edges; omit tile <code>(0,1)</code> instead and they
need 12. All 16 need eight (four north and four south). Three retained siblings
compact to 3 rows, whereas all four siblings compact to 1 row. Recover missing input before
using these requirements to allocate the complete-source result.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCellPyramid, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellPyramidShape} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {decodeGPUGroupSum} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> planCells</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">shape</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCellPyramidShape</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">deviceLimits</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'limits'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellPyramid.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getExecutionPlan</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(shape, deviceLimits);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> planCellAllocationExample</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">deviceLimits</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'limits'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> planCells</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    rowCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">16</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, inputChunkRowCounts: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], levelCapacities: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">16</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    scratchMode: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'auto'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, scratchTileSize: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, hasValues: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, includeLevelCounts: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    levelColumns: [{fixedPointSum: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, {fixedPointSum: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, sum: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, requiredCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }, deviceLimits);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> readCellSumExample</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">status</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  count: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), overflow: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  candidateOverflow: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), sumOverflow: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}) {</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // Actual little-endian signed int64 words: row 0 is zero; row 1 is -80.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> words</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0xffffffb0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0xffffffff</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> row</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sumScale</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 16</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> decoded</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> decodeGPUGroupSum</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(words, row, sumScale); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// {-80n, -5}</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // Example status readbacks: all two cell rows fit, but their sums saturated upstream.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> cellsComplete</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> status.overflow[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> &#x26;&#x26;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> status.candidateOverflow[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sumSaturated</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> status.sumOverflow[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> fixedPointSumUsable</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> cellsComplete </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">&#x26;&#x26;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> row </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">&#x3C;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> status.count[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">&#x26;&#x26;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> !</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">sumSaturated;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">decoded, cellsComplete, sumSaturated, fixedPointSumUsable};</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>Here <code>scaledInteger</code> is exactly <code>-80n</code> and <code>value</code> is <code>-5</code> in the measure's units. Decoding
cannot undo saturation: <code>sumSaturated</code> is true and <code>fixedPointSumUsable</code> is false even though
cell-count completeness is true. Saturation is inspected independently even when cells were lost.
Usable fixed-point sums still carry the documented quantization; they do not certify an
unquantized measurement.
The decoder also accepts <code>Uint8Array</code> or <code>ArrayBuffer</code> buffer readbacks with checked word pairs.
Use <code>sum</code> for the float32 column. This decoder reads <code>fixedPointSum</code>.</p>
<h3 id="gpucelltablecompare"><code>GPUCellTableCompare</code></h3>
<p>Outer-joins two sorted cell tables into one union table of before, after, delta, ratio and z-score columns.</p>
<p><a href="/luma-contributors/fn/cell-table-compare">View Cell table compare (result)</a></p>
<p><code>GPUCellTableCompare</code> outer-joins two sorted cell tables (the outputs of <code>GPUCellAggregation</code> or <code>GPUCellRollup</code>) into one union table for period-over-period or A-versus-B compare maps. Both tables must use the same grid family and resolution; the contributor cannot check that.</p>
<p>It compares tables keyed by cell, so it takes no <code>spatialContext</code>.</p>
<p>Both inputs reject a supplied <code>status.complete</code> view at construction. Report input loss with
<code>status.overflow</code> and <code>status.candidateOverflow</code>. The comparison combines both inputs' loss flags
in its output <code>status.candidateOverflow</code>.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCellTableCompare} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addOperatorsCellsExample12</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  lastMonth</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellTableCompare>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'before'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  thisMonth</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellTableCompare>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'after'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  cells</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellTableCompare>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'cells'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  presence</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellTableCompare>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'presence'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  before</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellTableCompare>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'before'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  after</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellTableCompare>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'after'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  delta</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellTableCompare>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'delta'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  ratio</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellTableCompare>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'ratio'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  percentChange</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellTableCompare>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'percentChange'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  zScore</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellTableCompare>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'zScore'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  count</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellTableCompare>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'count'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  overflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellTableCompare>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'overflow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  candidateOverflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCellTableCompare>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'candidateOverflow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">lastMonth</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">thisMonth</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">cells</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">presence</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">before</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">after</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">delta</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">ratio</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">percentChange</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">zScore</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">count</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">overflow</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">candidateOverflow</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCellTableCompare</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    before: lastMonth, after: thisMonth,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    measure: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'sum'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, sumScale: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">65536</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {cells, presence, before, after, delta, ratio, percentChange, zScore, status: {count, overflow, candidateOverflow}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<ul>
<li><code>output.cells</code> holds the union keys ascending (<code>uint32x2</code>, little-endian <code>(low, high)</code>); its length is the capacity. When the retained-input union is larger, the smallest keys are kept, <code>status.count</code> is clamped and <code>status.overflow</code> is 1. Required <code>status.candidateOverflow</code> receives the OR of both inputs' final and inherited loss; it is separate from destination overflow and is rewritten on every submission. Optional <code>status.requiredCount</code> receives the retained-input union requirement, a lower bound on the full union when input cells were lost. For one retained before-cell, an empty after-table and four union slots, source loss gives <code>count = requiredCount = 1</code>, <code>overflow = 0</code>, <code>candidateOverflow = 1</code>. Increase the source capacity to recover the missing cell.
For an empty before-table and two ascending after-keys with counts <code>1</code> and <code>3</code>, capacity one
gives <code>requiredCount = 2</code>, <code>overflow = 1</code>, and a standardized score of <code>0</code> for the first key.
Capacity two gives <code>requiredCount = 2</code>, <code>overflow = 0</code>, and scores <code>[-1, 1]</code>.</li>
<li><code>presence</code>: bit 1 (<code>GPU_CELL_COMPARE_PRESENT_BEFORE</code>) when the cell is in <code>before</code>, bit 2 (<code>GPU_CELL_COMPARE_PRESENT_AFTER</code>) when in <code>after</code>.</li>
<li>The two loss flags publish separately and may share a buffer at adjacent word offsets.
Mapping both flags to the same word is rejected. <code>count</code>, <code>overflow</code> and <code>requiredCount</code>
publish together and must have nonoverlapping aligned storage binding ranges.</li>
<li><code>before</code> / <code>after</code>: the measure (<code>rowCount</code> for <code>'count'</code>, or the decoded <code>fixedPointSum</code> for <code>'sum'</code>), 0 when absent.</li>
<li><code>delta = after - before</code>, computed with an exact sign and unsigned 64-bit magnitude from the signed integer measures, then rounded once to nearest f32 (ties to even) and divided by <code>sumScale</code> for sums. Guard and sticky bits from both integer words decide rounding. Differences outside the signed 64-bit range retain their sign, and large sums with small differences are not lost to f32 cancellation. For example, sums of <code>-2^62</code> and <code>+2^62</code> at scale 1 produce <code>+2^63</code>.</li>
<li><code>ratio = after / before</code> and <code>percentChange = 100 * (after - before) / before</code>, NaN when <code>before</code> is 0.</li>
<li><code>zScore</code>: <code>'poisson'</code> (default for counts) is <code>delta / sqrt(before + after)</code>, 0 when both are 0. It is a statistic of counts. With <code>measure: 'sum'</code>, use it only for sums of non-negative values. A row where <code>before + after</code> is negative, or is 0 while the sums differ, gets NaN. For large finite positive sums, the kernel adjusts each operand's exponent before adding them and accounts for that scale in the final quotient.
<code>'standardized'</code> (default for sums) computes <code>(delta - mean) / sd</code> using the retained
ascending-key prefix of the union as the population. Equal finite deltas score 0.
Full-union scores require complete input tables and enough output capacity. A published
extent reduction supplies a common power-of-two normalization before the fixed-order
mean and standard-deviation reductions. Re-encoding is bitwise identical.</li>
<li>Rows past <code>status.count</code> hold the empty key (all ones), presence 0, <code>before</code>/<code>after</code> 0, and NaN in <code>delta</code>, <code>ratio</code>, <code>percentChange</code> and <code>zScore</code>.</li>
</ul>
<p>The merge is a binary-search merge path with an exclusive scan of matched rows, so every union row is written by exactly one invocation and no atomics are used. Cost is O((n + m) log(n + m)). Table contents are per-frame (re-encode without recompiling); capacities, columns, <code>measure</code> and <code>zScore</code> are topology.</p>
<h4 id="how-it-computes-8">How it computes</h4>
<p>{/* lens:GPUCellTableCompare */}</p>
<p><a href="/luma-contributors/fn/cell-table-compare">View Cell table compare (datum)</a></p>
<p><a href="/luma-contributors/fn/cell-table-compare">View Cell table compare (formula)</a></p>
<p><a href="/luma-contributors/fn/cell-table-compare">View Cell table compare (kernel)</a></p>
<p><a href="/luma-contributors/fn/cell-table-compare">View Cell table compare (graph)</a></p>
<h3 id="operation-forms-indexing-and-measures">Operation forms: indexing and measures</h3>
<p><code>GPUPointToCellOperation</code> / <code>CPUPointToCellOperation</code> take logical names for longitude/latitude
<code>float32x2</code> positions and an optional uint32 mask, plus <code>rowCount</code> and the contributor's family/
resolution settings. They publish uint32x2 <code>cells</code> and optional uint32 <code>validity</code>, one per row.</p>
<p>For S2 levels 26–30 with <code>precision: 'double-single'</code>, either operation can publish
<code>output.status.unresolvedCount</code> as a named one-row <code>uint32</code> value. A requested count is zero on
empty input. The array helper <code>computePointToCellOnCPU</code> returns a numeric
<code>status.unresolvedCount</code> when that S2 precision option is selected.</p>
<p><code>GPUCellMeasuresOperation</code> / <code>CPUCellMeasuresOperation</code> take a logical uint32x2 <code>cells</code> column
and <code>rowCount</code>, with the same family, word order, precision and unit settings. Select <code>areas</code>,
<code>perimeters</code>, <code>edgeLengths</code>, <code>edgeCounts</code> and <code>pentagons</code> by output name; there is no separate
packed status port. Invalid-key results follow the contributor's metric/edge-count contract.
The graph compiler lowers the GPU operation stages directly.</p>
<h3 id="counted-geometry-and-value-cube-handoffs">Counted geometry and value-cube handoffs</h3>
<p>Pass a table's live <code>status.count</code> into compaction and outlines, together with available
<code>overflow</code> and <code>candidateOverflow</code> evidence. Never outline spare allocation rows. Nested-ring
assembly can suppress geometry when upstream segments are incomplete; inspect source and
assembly losses before interpreting an empty polygon as an empty cell set.</p>
<p>For a cell-key lookup against a fixed dictionary, <code>GPUKeyLookup.output.rightRows</code> is the dictionary
row per event. Bind it to <code>GPUValueCube.cells</code>, pass gathered event periods, a float32 value of
one per event and the live event mask, and request <code>GPUValueCube.output.validCount</code>. Those counts
are cell-major (<code>cell * periodCount + period</code>), not raw dictionary row numbers. For an existing per-slice
table, align every slice to one shared key dictionary and zero-fill absent keys before building
the cube. Transpose from slice-major tables to the cube's declared row-major layout; independent
compact slices cannot be concatenated as though their rows had matching identities.</p>
<p>Counted compaction and outlines take <code>source: {cells, status: {count, overflow, candidateOverflow}}</code>.
Publish both <code>output.status.overflow</code> and <code>output.status.candidateOverflow</code>: local <code>overflow</code> means
that destination truncated its retained output; <code>candidateOverflow</code> propagates source loss. With
an exposed candidate flag, the retained compact/segment prefix is readable, but incomplete. If the
candidate destination is omitted, source loss suppresses the published count to zero; allocation
rows cannot be treated as a complete result. Required counts describe only retained source keys.
Nested outline rings are suppressed on either source loss flag even when local overflow is zero,
and on local segment overflow. Check both flags before interpreting zero rings as an empty set.</p>
<p>The stop-cube recipe takes <code>stops.status.overflow</code>, <code>stops.status.candidateOverflow</code>, optional
<code>sliceStatuses[].overflow</code>/<code>.candidateOverflow</code>, and the weights port's loss fields. Its aggregate
<code>status.overflow</code> and <code>status.candidateOverflow</code> OR the corresponding upstream losses. Either flag
suppresses counts to zero: the zero-filled cube cannot certify empty observed bins on loss.</p>
<h2 id="raster-and-h3-value-exchange">Raster and H3 value exchange</h2>
<p>Both contributors take original H3 keys as packed <code>uint32x2</code> low/high words by default. Set
<code>geometry.wordOrder: 'high-low'</code> for the reverse word order. Set <code>geometry.boundaryStride</code> to
the number of <code>float32x2</code> slots per row, from 3 to 11 (default 11). Supply the aligned
<code>geometry.boundaryCounts</code> view with the live vertex count of each boundary. Use simple
projected rings with every face-crossing vertex. Open and explicitly closed rings are accepted.
Nonadjacent edge crossings or contacts invalidate the supplied ring before area publication or
rasterization. Optional centers must be the projected H3 centers in the same original row order.</p>
<p>Project boundaries and centers into the raster CRS before upload. Use a planar native
<code>spatialContext</code> with <code>frame.crs</code> matching <code>grid.coordinateReferenceSystem.authority</code>. Supply a
positive linear <code>frame.unit</code> when the CRS resolver needs one. Areas are in squared projected
coordinate units. Rotated, reflected and sheared affines are supported. To retain local precision,
subtract <code>localOrigin</code> in float64 before packing positions. Use that origin with
<code>getGPURasterCellExchangeParameterValues(grid, localOrigin)</code> and upload the packet using
<code>GPUParameterBuffer</code> from <code>@luma-contributors/analysis/analysis-core</code> or an equivalent packed
<code>parameters</code> view. A point-pixel affine describes pixel centers. Sampling uses
lower-inclusive, upper-exclusive pixel footprints. Polygon clipping and rasterization can snap
to a boundary within four float32 steps, capped at <code>1e-5</code> pixel on nonidentity transforms.</p>
<h3 id="gpurastertoh3"><code>GPURasterToH3</code></h3>
<p>Import <code>GPURasterToH3</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code> and add it to a
command graph. Supply one published <code>GPURasterBand</code> and destination views in original H3 row order.
For each fractional row the contributor clips the supplied polygon to pixels and divides the sum
of calibrated value times overlapping pixel area by the valid overlapping area. <code>cellArea</code> gives
the full projected polygon area independently of raster placement. <code>coveredArea</code> includes no-data
inside the raster, and <code>validArea</code> includes only usable pixels. Outside polygons have zero overlap
and a missing mean. The original IDs remain in the caller's <code>geometry.cells</code> view.</p>
<p>A nonzero <code>centerSampling.mask</code> selects a containing-pixel sample using the unsnapped affine
inverse. All three area outputs are NaN for sampled rows, and <code>status.approximation</code> records use
of that route. <code>status.candidateOverflow</code> combines indexed-candidate and positive-tuple capacity
loss. Optional <code>output.coverage.status.candidateOverflow</code> and <code>.overflow</code> distinguish the two.
Either loss withholds results that depend on those tuples. Full projected area, independently
established zero overlap and valid center samples remain available.</p>
<p>The required <code>status.unresolvedCount</code> counts unavailable fractional rows caused by pixel-space
geometry loss or a zonal numerical failure. The inherited reducer can withhold a representable
mean if float32 dispersion is unrepresentable. Usable areas remain available, and <code>status.complete</code>
clears. Ordinary no-data and outside results can still be complete.</p>
<p>The reference tier accepts up to 65,536 H3 rows. <code>tupleCapacity</code> is 1 to 65,536 positive tuples,
and the zonal reducer can make several serial passes of up to <code>tupleCapacity</code> in one invocation,
including its median walk. <code>candidateCapacity</code> is 0 to 4,194,304, inclusive. Each grid axis is
limited to 2²³. Device storage and dispatch limits can further reduce supported shapes.</p>
<p>{/* lens:GPURasterToH3 */}</p>
<p>{/* parameters: GPURasterToH3 generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpurastertoh3-parameters"><code>GPURasterToH3</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPURasterToH3</code>.</p>
<ul>
<li>Packer: <code>getGPURasterCellExchangeParameterValues(grid, localOrigin?)</code>, writes <code>GPU_RASTER_CELL_EXCHANGE_PARAMETER_LENGTH</code> (8) <code>float32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
<li><code>localOrigin</code> (<code>readonly [number, number]</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h3 id="gpuh3toraster"><code>GPUH3ToRaster</code></h3>
<p>Import <code>GPUH3ToRaster</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>. Supply one
float32 value for each original H3 row and an optional uint32 <code>mask</code>. Zero masks and nonfinite
values exclude rows. To round-trip, pass <code>GPURasterToH3.output.mean</code> as <code>values</code>, its <code>validity</code>
as <code>mask</code> and its <code>status.complete</code> as <code>inputComplete</code>. A supplied <code>inputComplete</code> must equal 1
for the burn to publish. Pack the target affine separately when its grid differs. Both grids use
the same projected CRS as the supplied boundaries.</p>
<p>Target pixels take the value from the lowest eligible original row covering their centers, using
half-open scanlines and spans. <code>cellRows</code> writes the original winning input row. Unassigned
pixels carry NaN, validity 0 and row <code>0xffffffff</code>. If an eligible ring loses pixel-space area or
produces nonfinite pixel coordinates without a certified miss, <code>status.complete</code> clears and the
entire output raster is withdrawn with the same sentinels. This happens even when the optional
<code>status.unresolvedCount</code> destination is omitted. <code>status.candidateOverflow</code> separately reports
insufficient crossing capacity. An invalid affine or incomplete upstream input also withdraws
the output. Center assignment preserves constant intensive values on assigned pixels. Extensive
totals require a fractionally conservative burn.</p>
<p>The reference tier accepts up to 65,536 H3 rows and 2 to 4,194,304 scanline crossings. Each grid
axis is limited to 2²³, and <code>grid.height * (grid.width + 1)</code> must fit uint32. The rasterizer fills
each span in one invocation of up to <code>grid.width</code> columns. The crossing budget bounds a separate
table. Device storage and dispatch limits can further reduce supported shapes.</p>
<p>The <code>raster-cell-exchange</code> fixtures include a projected H3 exactextract mean and count comparison,
a constant-band conservation case and a pixel-center point-in-polygon reference. Run the independent
comparison on the identical projected polygon and raster with <code>verify-projected-h3.py</code> in the
test directory.</p>
<p>{/* lens:GPUH3ToRaster */}</p>
<p>{/* parameters: GPUH3ToRaster generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuh3toraster-parameters"><code>GPUH3ToRaster</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUH3ToRaster</code>.</p>
<ul>
<li>Packer: <code>getGPURasterCellExchangeParameterValues(grid, localOrigin?)</code>, writes <code>GPU_RASTER_CELL_EXCHANGE_PARAMETER_LENGTH</code> (8) <code>float32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
<li><code>localOrigin</code> (<code>readonly [number, number]</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>`};export{e as default};