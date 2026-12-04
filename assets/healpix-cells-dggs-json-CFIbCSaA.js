var e={slug:`api/gpu-spatial-analysis/healpix-cells-dggs-json`,title:`HEALPix cells and DGGS-JSON zone data`,html:`<h1 id="healpix-cells-and-dggs-json-zone-data">HEALPix cells and DGGS-JSON zone data</h1>
<p>RTS-08. Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>. HEALPix nested point-to-cell, aggregation, and DGGS-JSON output are implemented.
<a href="/luma-contributors/docs/api/geospatial#a5-point-lookup">A5 point lookup and aggregation</a> are available from
<code>@luma-contributors/analysis/geospatial-analysis</code>, along with
<a href="/luma-contributors/docs/api/geospatial#dggs-json-zone-data">OGC HEALPix zone data</a>.</p>
<h2 id="point-to-cell-gpuhealpixpointtocell">Point to cell: <code>GPUHealpixPointToCell</code></h2>
<p>Longitude/latitude (degrees, float32) to a 64-bit HEALPix cell key, orders 0 to 29, in the layout of <code>GPUPointToCell</code> (little-endian <code>(low, high)</code> words,
optional <code>validity</code>, masked and non-finite rows get key 0). The projection is the closed-form <code>ang2pix_nest</code> of Gorski et al. (2005) on the sphere: cells have equal area,
and there is no ellipsoid. <code>scheme: 'nested'</code> (default) is the nested pixel number; its cell 0 has key 0, so read <code>validity</code>.
<code>scheme: 'uniq'</code> adds <code>4^(order + 1)</code> (IVOA UNIQ), which is never zero and carries the order.
All constructors, the pure CPU function, and both JSON builders accept only <code>nested</code> or <code>uniq</code>.
Only an omitted (<code>undefined</code>) scheme defaults to nested; RING numbering is unsupported and rejected.</p>
<p>Reference: healpix-geo 0.4.1 <code>nested.lonlat_to_healpix</code> with <code>ellipsoid='sphere'</code> (<code>rts08-healpix-geo.py</code>, 3000 random points and 23 vertex probes, 14 orders, float32 inputs).
A binary64 TypeScript implementation of the same algorithm (a test file) equals healpix-geo on all random points at all 14 orders, including order 29.
A5 was installed for the same item (<code>pya5</code> 1.0.0, Apache-2.0) but no A5 fixture was written.</p>
<h3 id="graph-operation-forms">Graph operation forms</h3>
<p><code>GPUHealpixPointToCellOperation</code> names graph values with <code>positions</code>, optional <code>mask</code>, and
<code>output.cells</code> / optional <code>output.validity</code>; <code>rowCount</code> fixes their lengths. Outputs are
<code>uint32x2</code> cells and optional <code>uint32</code> validity per position, with no additional packed status word.
For example, <code>positions: 'lonlat', output: {cells: 'healpixCells', validity: 'healpixValid'}</code>
maps the contributor ports to logical graph values. It takes the same
<code>order</code>, <code>scheme</code> and <code>spatialContext</code> as the contributor. The graph compiler lowers the GPU
operation directly. <code>CPUHealpixPointToCellOperation</code> is the binary64 CPU twin.
<code>computeHealpixPointToCellOnCPU</code> is its pure typed-array form. The CPU projection uses binary64
arithmetic, so points near cell edges can differ from the float32 GPU projection. All forms
preserve nested pixel zero and use validity to distinguish invalid rows. Supply the validity
output as the aggregation mask when composing either operation with aggregation.
The pure function returns the named <code>CPUHealpixPointToCellResult</code> type, with <code>cells: Uint32Array</code>
and <code>validity: Uint32Array</code>. At <code>rowCount: 0</code>, both named forms produce zero-length <code>cells</code>
(and zero-length <code>validity</code> when requested), with no phantom row or GPU dispatch. Resolved positions and optional mask lengths must still
match <code>rowCount</code>; declaring zero rows for a nonempty vector throws. The pure
function accepts an empty <code>Float32Array</code> and returns both empty arrays. The direct
<code>GPUHealpixPointToCell</code> contributor requires at least one position row; use the named form
for batches that may be empty.</p>
<p>{/* lens:GPUHealpixPointToCell */}</p>
<h3 id="float32-accuracy-of-point-to-cell">float32 accuracy of point-to-cell</h3>
<p>The projection is evaluated in float32 (no double-float emulation), so a point within the rounding error of a cell edge can take the neighbouring cell.
Measured against healpix-geo on the fixture's random points (share of keys that differ; each difference was an adjacent cell, at most 1.6 cell widths between centers):</p>
<table>
<thead>
<tr>
<th>Order</th>
<th>Cell width</th>
<th>Differing keys</th>
</tr>
</thead>
<tbody>
<tr>
<td>0 to 12</td>
<td>58.6 to 0.014 degrees</td>
<td>none in 3000 points</td>
</tr>
<tr>
<td>14</td>
<td>0.0036 degrees (about 400 m)</td>
<td>0.5%</td>
</tr>
<tr>
<td>16</td>
<td>0.0009 degrees (100 m)</td>
<td>1.8%</td>
</tr>
<tr>
<td>18</td>
<td>0.0002 degrees (25 m)</td>
<td>6.8%</td>
</tr>
<tr>
<td>20</td>
<td>0.00006 degrees (6 m)</td>
<td>23%</td>
</tr>
<tr>
<td>24</td>
<td>4e-6 degrees</td>
<td>90%; the cell is still within 1e-3 degrees of the point</td>
</tr>
<tr>
<td>29</td>
<td>1e-7 degrees</td>
<td>99.6%; not usable for exact cells</td>
</tr>
</tbody>
</table>
<p>The share grows about linearly with <code>nside</code> (<code>4 nside 6e-8</code>). Float32 longitude itself is quantized to 1.5e-5 degrees near 180, so beyond order 14 the key is the cell of the rounded position even before the projection error.
Use orders 12 or coarser for exact cells, 14 for under 1% error. Points exactly on a cell vertex (for example the equator at longitudes that are multiples of 45 degrees) belong to several cells; healpix-geo and this kernel break the tie differently, always to an adjacent cell.
Points a few metres west of a 90 degree meridian at the belt edge (latitude ±41.8103°) take one of the three cells meeting at that face corner (the kernel clamps the belt diagonals there, where float32 rounding would otherwise leave face 4 or reach the invalid face 12).
Longitude wrapping corrects residuals just west of a meridian even when reciprocal division
rounds the number of turns upward (for example <code>1799.9998779296875°</code> and <code>359.9998779296875°</code>).
Longitude may be any finite value: magnitudes from 2^24 up (where float32 longitudes are integers) are reduced modulo 360 exactly before the projection.
Sphere only: healpix-geo's WGS84 mode applies an authalic latitude conversion that is not done here.</p>
<h2 id="aggregation-gpuhealpixcellaggregation">Aggregation: <code>GPUHealpixCellAggregation</code></h2>
<p>Takes the keys of <code>GPUHealpixPointToCell</code> (with <code>order</code> and <code>scheme</code>), an optional <code>mask</code> (pass <code>validity</code>) and optional <code>values</code>, and writes the distinct cells in ascending key order with
<code>rowCount</code> and optional <code>sum</code>, <code>minimum</code>, <code>maximum</code>. The writable status fields are <code>count</code>,
<code>requiredCount</code>, <code>overflow</code> and <code>invalidCount</code>, each a one-row uint32 view. Construction rejects
other writable fields, including <code>status.complete</code>.</p>
<p>The lexicographic radix sort preserves source-row order within a cell. After a run-start inclusive
scan, each cell uses 256 lanes to sum its float32 values. Lane <code>j</code> sums cell rows
<code>j, j + 256, ...</code> in order, and the lane sums merge in a fixed binary tree with strides
<code>128, 64, ..., 1</code>. For example, one cell with values <code>[16777216, 1, -16777216]</code> sums to <code>1</code>.</p>
<p>Pass point-to-cell <code>output.validity</code> as the aggregation <code>mask</code>. For nested keys, invalid rows
and real pixel zero both have key 0: without the mask both are grouped into pixel zero. For UNIQ
keys, zero is impossible and is always excluded, even without a mask. <code>status.invalidCount</code>
counts each excluded row once, including zero UNIQ keys, masked-out rows and non-finite values.
Each cell's <code>rowCount</code> includes the rows that remain after these exclusions.
For example, one invalid row and one valid order-0 pixel zero produce keys <code>[0, 0]</code> (nested) or
<code>[0, 4]</code> (UNIQ), with validity <code>[0, 1]</code>. Passing validity retains one cell with <code>rowCount[0] = 1</code>
in either scheme. Omitting it gives <code>rowCount[0] = 2</code> for nested and <code>rowCount[0] = 1</code> for UNIQ.
Use <code>createHealpixDGGSJSONFromReadback</code> for aggregation export: request and read <code>count</code>,
<code>requiredCount</code> and <code>overflow</code>, and pass them with the packed cell words. It refuses overflow
and reports <code>requiredCount</code> so dropped cells cannot become ordinary missing data. It bounds-checks
<code>count</code> and joins exactly that prefix; unused tail cells and property values are ignored.
Both JSON builders reject foreign keys with the offending key and scheme in the error.</p>
<p>HEALPix uses its own aggregation operator for nested and UNIQ keys. <code>GPUCellAggregation</code> handles
the Quadbin, H3 and S2 key layouts.</p>
<p>Checked against an independent grouping of the read-back keys, including a high-word case (order 24), masks, non-finite values, overflow and cell 0.</p>
<p>{/* lens:GPUHealpixCellAggregation */}</p>
<h2 id="dggs-json-sparse-cells-and-checked-aggregation-readback">DGGS-JSON: sparse cells and checked aggregation readback</h2>
<p>OGC API - DGGS Part 1 (approved 2025-10-24) zone data in DGGS-JSON: <code>dggrs</code>, <code>zoneId</code>, <code>depths</code>, <code>schema</code> and <code>values</code> with <code>depth</code>, <code>shape {count, subZones}</code> and a dense <code>data</code> array (null where a cell is absent), following <code>dggs-json.json</code> and the OGC example <code>1-temperature.json</code>.
The output is checked in a spec against the required members and shapes of that schema; the schema was not run through a validator, and DGGS-JSON-FG and the binary encodings are not produced.</p>
<p>The spherical serializers on this page use <code>healpix-nested:&#x3C;order>:&#x3C;index></code> zone IDs and nested
ordering. For the WGS84-authalic workflow with Annex B.8 zone IDs and scanlines, use
<a href="/luma-contributors/docs/api/geospatial#dggs-json-zone-data"><code>createOGCHealpixDGGSJSON</code></a> with authalic HEALPix keys.
One ancestral zone and one relative depth (at most 10) per document.
Property names are preserved as own keys in both <code>schema.properties</code> and <code>values</code>, including
<code>__proto__</code>. These two dictionaries have null prototypes; serialization preserves every supplied
property name and its aligned data array. Non-finite values become <code>null</code>.</p>
<p><code>createHealpixDGGSJSON</code> retains the explicitly sparse-data API. <code>cells</code> accepts
<code>ArrayLike&#x3C;bigint></code>, including <code>bigint[]</code> and <code>BigUint64Array</code>; property <code>values</code> accepts
<code>ArrayLike&#x3C;number></code> aligned to those cells. No status is inferred for explicit sparse data.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {createHealpixDGGSJSONFromReadback} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> document</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> createHealpixDGGSJSONFromReadback</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  order: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  scheme: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'nested'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  ancestorOrder: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  ancestor: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">n</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    cells: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// (low, high), exactly two cells</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    status: {count: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, requiredCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, overflow: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  },</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  properties: {count: {values: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">7</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// document.values.count[0].data is [4, null, null, 7].</span></span></code></pre>
<p>Readback <code>cells</code> accepts <code>Uint32Array</code>, <code>Uint8Array</code>, or <code>ArrayBuffer</code>; byte views preserve their
byte offset and length and must contain whole pairs of 4-byte words. <code>wordOrder</code> is
<code>'little-endian'</code> (default: low, high) or <code>'high-low'</code> (high, low); bytes within each word use
little-endian encoding. Property <code>values</code> must already contain decoded numeric elements
(for example <code>Uint32Array</code> counts or <code>Float32Array</code> sums). The readback helper rejects
<code>Uint8Array</code> and other raw byte views as ambiguous property values: decode the buffer read with
<code>getPackedUint32Values</code> or <code>getPackedFloat32Values</code> first, using the producer's element format.
For intentionally byte-sized numeric values, pass <code>Array.from(values)</code> to make that intent explicit.
The sparse builder continues interpreting all numeric array elements, including <code>Uint8Array</code>,
as values. Each status scalar accepts a number, a <code>Uint32Array</code>, raw <code>Uint8Array</code>
or <code>ArrayBuffer</code> containing at least one whole uint32. Missing or truncated words throw.
<code>count</code> is the readable number of cells, <code>requiredCount</code> is the total distinct cell count, and
<code>overflow</code> is nonzero when output capacity dropped cells. Export requires <code>overflow === 0</code>
and <code>count === requiredCount</code>; increase <code>cellCapacity</code> and rerun otherwise.</p>
<table>
<thead>
<tr>
<th>Exact host interchange</th>
<th>Encoding and round trip</th>
</tr>
</thead>
<tbody>
<tr>
<td>H3 hexadecimal text</td>
<td><code>const key = BigInt('0x' + '85888bdbfffffff'); key.toString(16)</code> returns <code>'85888bdbfffffff'</code>.</td>
</tr>
<tr>
<td>S2 token</td>
<td><code>const key = BigInt('0x' + '1'.padEnd(16, '0'))</code> gives <code>0x1000000000000000n</code>; <code>key.toString(16).replace(/0+$/, '')</code> returns <code>'1'</code>.</td>
</tr>
<tr>
<td>HEALPix nested</td>
<td>At order 1, pixel <code>3n</code> is packed <code>[3, 0]</code>; <code>scheme: 'nested'</code> exports it to descendant slot 3.</td>
</tr>
<tr>
<td>HEALPix UNIQ</td>
<td>At order 1, <code>3n + 4n ** 2n</code> is <code>19n</code>, packed <code>[19, 0]</code>; <code>scheme: 'uniq'</code> subtracts the marker and exports the same slot 3.</td>
</tr>
</tbody>
</table>
<p>Never convert a cell key through <code>Number</code>. Join little-endian words with
<code>BigInt(low) | (BigInt(high) &#x3C;&#x3C; 32n)</code>; the JSON builder's <code>ancestor</code> is always a nested bigint,
even when cells use UNIQ. <code>order</code> and <code>ancestorOrder</code> are dimensionless integer levels (0–29);
<code>order - ancestorOrder</code> is at most 10, or 1,048,576 dense descendants per property. Property
<code>unit</code> is caller-supplied metadata; cell keys, row counts, validity, masks and capacities are
unitless. Position coordinates and boundary coordinates are in degrees.</p>
<h2 id="a5-keys-and-zone-data">A5 keys and zone data</h2>
<p><a href="/luma-contributors/docs/api/geospatial#a5-point-lookup">CPU lookup</a> uses the A5 0.8 reference.
<a href="/luma-contributors/docs/api/geospatial#gpua5pointtocell">GPU lookup</a> emits the same native key layout and reports
unresolved rows. <a href="/luma-contributors/docs/api/geospatial#gpua5cellaggregation">A5 aggregation</a> groups resolved keys.
<a href="/luma-contributors/docs/api/geospatial#dggs-json-zone-data"><code>createA5DGGSJSON</code></a> writes a caller-defined A5 reference
system's native zone identifiers and descendant order. A5 topology and A5 1.x keys remain open.</p>
<h2 id="display-boundary-gethealpixcellboundary">Display boundary: <code>getHealpixCellBoundary</code></h2>
<p><code>getHealpixCellBoundary(nestedKey, order, edgeSegments = 8)</code> returns a closed longitude/latitude ring with <code>4 * edgeSegments + 1</code> positions. It decodes the nested face and interleaved cell coordinates and samples the inverse spherical face projection along each edge. Orders 0–29 and 1–64 segments per edge are accepted. Longitudes follow a continuous branch and can extend beyond ±180°; a polar vertex uses its face meridian. This is sampled display geometry, not an ellipsoidal boundary or OGC ZIRS identifier.</p>
<p>The Kepler catalog's <code>healpix-cell-aggregation</code> binding uses this helper to publish GPU cell counts and optional sums/extrema as polygon geometry. The point-to-cell binding retains original point geometry and exact decimal cell ids. Node specs check face corners, seam continuity, validation and interior round trips against the existing CPU indexing twin through order 10; GPU catalog specs check cell ids, aggregate values, polygon publication and overflow refusal.</p>`};export{e as default};