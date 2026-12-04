var e={slug:`api/gpu-raster/isolines-tiles`,title:`GPUIsolines: seam-safe tiles and vector overlays`,html:`<h1 id="gpuisolines-seam-safe-tiles-and-vector-overlays">GPUIsolines: seam-safe tiles and vector overlays</h1>
<p><code>GPUIsolines</code>, <code>GPUIsolinesOperation</code> and <code>CPUIsolinesOperation</code> accept the same optional
<code>tile: GPUIsolinesTile</code>. Import these from <code>@luma-contributors/analysis/raster-analysis</code>.
Omitting <code>tile</code> retains the single-raster behavior described in
<a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpuisolines-and-gpuisobands">the raster API</a>.</p>
<h2 id="cell-ownership-and-halo-samples">Cell ownership and halo samples</h2>
<p>Marching cell <code>(column, row)</code> reads samples <code>(column, row)</code>, <code>(column + 1, row)</code>,
<code>(column + 1, row + 1)</code> and <code>(column, row + 1)</code>. Own the cell by its minimum column and row sample,
using the <strong>half-open</strong> local rectangle <code>ownedCells = [minColumn, minRow, maxColumn, maxRow]</code>.
The upper bounds are excluded. A cell on a core's higher-column or higher-row boundary belongs to the next
core. The owning core must include samples at <code>column + 1</code> and <code>row + 1</code> in its halo. Extra halo cells
emit nothing. Partition the domain's <code>(domainWidth - 1) × (domainHeight - 1)</code> marching cells
exactly once. Overlap or gaps between ownership rectangles are the caller's responsibility;
contributors process tiles independently and do not inspect other tiles on the CPU.</p>
<p>For a domain of 9 × 7 samples, four tiles without lower/left padding can be configured as:</p>
<table>
<thead>
<tr>
<th>Tile grid</th>
<th>Domain sample offset</th>
<th>Owned local cells</th>
</tr>
</thead>
<tbody>
<tr>
<td>5 × 4</td>
<td>(0, 0)</td>
<td>[0, 0, 4, 3)</td>
</tr>
<tr>
<td>5 × 4</td>
<td>(4, 0)</td>
<td>[0, 0, 4, 3)</td>
</tr>
<tr>
<td>5 × 4</td>
<td>(0, 3)</td>
<td>[0, 0, 4, 3)</td>
</tr>
<tr>
<td>5 × 4</td>
<td>(4, 3)</td>
<td>[0, 0, 4, 3)</td>
</tr>
</tbody>
</table>
<p>For example the top-right tile has:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> tile</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  domainWidth: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">9</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  domainHeight: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">7</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  columnOffset: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  rowOffset: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  ownedCells: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">as</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span></code></pre>
<p>Lower/left padding is also allowed: move <code>columnOffset</code>/<code>rowOffset</code> to the first halo sample
and increase the ownership lower bounds accordingly. Do not clamp or duplicate out-of-domain
samples as if they were real samples. No-data and <code>mask</code> apply to all four samples of an owned
cell. An empty ownership rectangle is valid and publishes zero counts and zero overflow.</p>
<p><code>grid</code> is the <strong>tile</strong> grid. Build <code>getGPUIsolinesParameterValues(settings, domainGrid)</code> using
the <strong>domain</strong> dimensions and affine, then reuse identical parameters, active levels and
<code>localOrigin</code> across every tile. The packer chooses shared float32-exact integer sample anchors
near an explicit origin. Tile offsets are added and these anchors are subtracted in integer
arithmetic <strong>before</strong> conversion to float32 and interpolation. This preserves small relative
coordinates even when a domain sample offset exceeds 2^24. Seam crossings therefore use
identical samples and the same expression, including at a four-tile corner. Packing a separate
affine or origin for each tile loses this guarantee.</p>
<p>Sample anchor positions are relative to <code>localOrigin</code> and calculated in float64. Without an
explicit origin the anchors remain zero. Anchors are rounded
from in-domain coordinates to float32-exact integers; at very large indices the anchor may be
several samples from the requested origin. Rounding follows the small distances from that
anchor and its world residual, rather than the absolute domain index. For example a 2×2 tile
at column offset 16,777,217 in a 16,777,220×2 domain, with unit samples and shared origin
<code>[16,777,218, 0]</code>, places the equality corner at <code>(0.5, 0.5)</code> on both incident edges.</p>
<p>Only owned cells contribute to <code>status.requiredCount</code>, <code>count</code> and <code>overflow</code>. A small segment
capacity publishes a deterministic prefix and reports overflow; it suppresses stitched output.
Polyline vertex overflow keeps complete fragments and sets <code>polylineOverflow</code>, as in the
single-raster contract. Raw equality-at-level zero-length bridges are retained for topology.</p>
<h2 id="joining-fragments">Joining fragments</h2>
<p>With <code>tile</code>, <code>segmentEdges</code> contains <strong>domain</strong> raster edge IDs, independent of halo layout:</p>
<ul>
<li>Horizontal edge <code>(column, row) → (column + 1, row)</code>:
<code>row * (domainWidth - 1) + column</code>.</li>
<li>Vertical edge <code>(column, row) → (column, row + 1)</code>:
<code>domainHeight * (domainWidth - 1) + row * domainWidth + column</code>.</li>
</ul>
<p>Match an end edge to a start edge with the same <code>segmentLevels</code> index to join fragments. The
oriented segments keep high values to their left. No coordinate snapping or geometric clipping
at tile boundaries is needed. Optional <code>polylines</code> stitch each owned rectangle independently;
this API does not assemble one cross-tile polyline buffer. Keep zero-length raw bridges when
joining by edges: although they have no geometric length, they connect different raster edges.</p>
<p>Tile dimensions, offsets, ownership, capacities and optional views are compile-time. Sample
values, masks, levels and placement parameters are per-frame. Construction validates integer
bounds, all four samples of every owned cell, and domain samples ≤ 2,147,483,647 so two edge
families fit in uint32. The maximum possible segment requirement
<code>ownedCellCount * levels.length * 2</code> must fit uint32. GPU scratch bindings are checked against
the device's storage-binding limit before command nodes are created. CPU arithmetic remains
float64 with one output rounding; its documented near-tie differences still apply.</p>
<h2 id="external-vector-overlays">External vector overlays</h2>
<p>The output uses the domain affine's world frame, relative to the shared <code>localOrigin</code>.
Subtract that origin from external polygon and line vertices before upload and use a common
planar projection. Keep raster samples and masks in their native order. The affine places row
zero and maps tile offsets in sample index space, including for rotated or reflected grids.</p>
<p>Use existing <code>GPUSegmentIntersection</code> for line/polygon-boundary intersections, or existing
line noding/clipping contributors for further overlay steps. Contour segments are packed
<code>float32x4</code>; their buffer can also be viewed as <code>float32x2</code> positions of two-vertex lines.
Write <code>lineOffsets[index] = 2 * min(index, count)</code> for all <code>segmentCapacity + 1</code> offsets on
the GPU. This makes every unused line empty and avoids exposing dirty output padding. Then
pass the positions and offsets as <code>left: {kind: 'lines', positions, lineOffsets}</code> and an external
polygon geometry as <code>right</code>. Overlay <code>leftRows</code> are start-vertex rows, so <code>leftRows / 2</code> recovers
the owning contour segment and its level; <code>rightRows</code> identify external boundary segments.
Check contour overflow and overlay overflow separately. Boundary intersections do not themselves
classify or clip the contour portions inside a polygon.</p>
<h2 id="oracle-and-acceptance">Oracle and acceptance</h2>
<p><code>test/oracles/isolines-tiles.py</code> generates the committed fixture from whole-domain
<code>skimage.measure.find_contours</code> and Shapely line/polygon-boundary intersection. The fixture
covers an affine plane, a masked hill and exact bilinear saddle ties, with a nonzero projected
origin and non-square samples. Node specs compare the CPU twin's tiled union to the whole
domain and the independent fixture, and check equality bridges, empty ownership, capacity and
invalid bounds. Headless specs check the GPU union, bit-identical seam endpoints, every defined
CPU/GPU operation port and resident composition with an external polygon, including dirty padding.
Coordinate comparisons use an absolute 3e-5 budget in a local domain smaller than 25 units;
edge IDs, counts and levels are exact. Large-offset regressions additionally execute the
scatter WGSL in the node interpreter and check the corresponding headless GPU and CPU
operations against hand-derived equality bridges, on both axes and with even/odd shared
origins near sample 2^24. These binary-exact cases require exact coordinate equality.
Headless execution must be run by the landing lead.</p>
<h2 id="reading-stitched-geometry-on-the-host">Reading stitched geometry on the host</h2>
<p><code>decodeGPUIsolinesPolylines({polylines, status}, {levels, localOrigin})</code> reads retained
polylines from typed arrays, <code>Uint8Array</code> buffer readbacks (including offset byte views), or
<code>ArrayBuffer</code> readbacks. The stitched decoder accepts Float32Array coordinate/level columns and
Uint32Array count/index/status columns, or Uint8Array/Buffer/ArrayBuffer byte readbacks. Other
typed-array brands are rejected rather than reinterpreted as successful geometry; cross-realm
arrays work. It validates whole elements, scalar status words, live counts, increasing
vertex offsets and level indices before returning geometry. Only <code>polylineCount</code> lines and
<code>vertexCount</code> XY rows are readable; allocated tails are ignored. <code>levelIndex</code> indexes the supplied
<code>levels</code>; <code>levelValue</code> is that level's raster-value unit. <code>closed</code> identifies a ring, whose final
vertex repeats its first. Coordinates include <code>localOrigin</code> in the grid affine's world units and are
not reprojected.</p>
<p><code>segmentComplete</code> means no raw segments were dropped. <code>polylineComplete</code> reflects the combined
<code>polylineOverflow</code> word: it is false if segments or complete polylines were dropped. Check
<code>complete</code> before treating the returned lines as the whole contour dataset. Even without
stitching, a requested <code>status.polylineOverflow</code> always receives segment loss (1) or completeness
(0), including on repeated submissions with empty output.</p>
<p>The CPU twin has the same column layout. Supply a positive <code>vertexCapacity</code> to request stitching;
the decoder rejects its segment-only result, which has no allocated polyline vertex rows.
This self-contained example uses EPSG:3857 XY in meters. It packs and decodes with the same
<code>localOrigin</code>, then explicitly transforms projected coordinates to longitude/latitude degrees.
For another projection, replace the typed transform with the appropriate projection transform.
A degenerate one-vertex chain can arise at an exact-level corner and is omitted from LineString
export. For GPU output, pass the corresponding readbacks of every polylines/status view.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  computeIsolinesOnCPU,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  decodeGPUIsolinesPolylines,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUIsolinesParameterValues,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  makeGPURasterMetadata</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> localOrigin</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">500000</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4600000</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">as</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> makeGPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  width: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, height: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, origin: localOrigin, cellSize: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, rowDirection: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'north'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> input</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values: Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  levels: Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1.5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUIsolinesParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    levelCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, localOrigin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }, grid)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> result</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> computeIsolinesOnCPU</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(input, {grid, segmentCapacity: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, vertexCapacity: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">12</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> decoded</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> decodeGPUIsolinesPolylines</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  {polylines: result, status: result}, {levels: input.levels, localOrigin}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> toLongitudeLatitude</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">x</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">y</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> radiusMeters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 6378137</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    (x </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">/</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> radiusMeters) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">*</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 180</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> /</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Math.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">PI</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    (</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> *</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Math.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">atan</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(Math.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">exp</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(y </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">/</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> radiusMeters)) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Math.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">PI</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> /</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">*</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 180</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> /</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Math.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">PI</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  ];</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">decoded.complete) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Contour output is incomplete; increase capacity'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> geojson</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  type: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'FeatureCollection'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  features: decoded.polylines.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">filter</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">line</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> line.coordinates.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> >=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">map</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">line</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> ({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    type: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Feature'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    properties: {levelIndex: line.levelIndex, level: line.levelValue, closed: line.closed},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    geometry: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      type: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'LineString'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      coordinates: line.coordinates.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">map</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(([</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">x</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">y</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> toLongitudeLatitude</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(x, y))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">console.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(geojson);</span></span></code></pre>`};export{e as default};