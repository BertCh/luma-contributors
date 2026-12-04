var e={slug:`api/gpu-raster/fractional-categorical-statistics`,title:`GPURasterFractionalCategoricalStatistics`,html:`<h1 id="gpurasterfractionalcategoricalstatistics">GPURasterFractionalCategoricalStatistics</h1>
<p><code>GPURasterFractionalCategoricalStatistics</code> summarizes categorical raster values over fractional
zone coverage. It consumes <code>GPURasterFractionalCoverage</code> tuples, groups them by zone and category,
and returns class coverage, planar class area, composition and majority/minority categories.
It does not count intersected cells or apply observation weights.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterBand, GPURasterMetadata} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-raster'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterFractionalCategoricalStatisticsProps} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterFractionalCategoricalStatistics} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Borrow inputs from the earlier coverage producer in this graph.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> zoneCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> coverage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterFractionalCategoricalStatisticsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'coverage'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// categories and categoryValidity each cover width * height cells.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> categories</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> categoryValidity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// The three class columns hold zoneCount * 6 rows; other outputs hold zoneCount rows.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> coverageSums</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> classAreas</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> proportions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> coveredArea</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> validArea</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> missingArea</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> majority</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> minority</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> validity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterFractionalCategoricalStatistics</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  grid,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  input: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'land-cover'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    storage: {kind: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'buffer'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, values: categories},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    validity: categoryValidity,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    noDataValue: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0xffffffff</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  },</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  zoneCount,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  categoryCapacity: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">6</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  coverage,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    coverageSums,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    classAreas,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    proportions,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    coveredArea,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    validArea,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    missingArea,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    majority,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    minority,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    validity</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<p>The input accepts a native uint32 buffer band or sampled uint32 texture band with a selected
channel. Texture gathering uses public <code>GPURasterTextureToBuffer</code> with calibration disabled,
preserving every uint32 ID and native nodata sentinel, including values above 2²⁴. Masks and
texture contents are read on each submission. Category capacity remains at most 65,534; larger
external codes require a dense dictionary, while nodata may use any uint32 value.
Other data arguments are graph views over caller-owned buffers. <code>coverage</code> contains
<code>zoneIds</code>, <code>cellIds</code>, <code>fractions</code>, <code>zoneValidity</code>, and <code>status: {count, requiredCount, overflow}</code>.
The active tuples must contain unique <code>(zone, cell)</code> pairs with fractions in <code>[0, 1]</code>. Unused
capacity after <code>status.count</code> is ignored. Duplicate pairs are not deduplicated: the producer's
unique-pair contract is required. Disjoint tile cores can be combined only after their cell IDs
are mapped into the common input grid; overlapping halo coverage must not be included twice.</p>
<h2 id="category-and-output-contract">Category and output contract</h2>
<p>Categories are uncalibrated <code>uint32</code> identifiers in <code>[0, categoryCapacity)</code>. Their numeric order
is the stable tie order. Noncontiguous external codes must be explicitly encoded into a dense
ordered dictionary before upload. Zero is a valid class. A validity mask of zero or the explicit
<code>noDataValue</code> marks missing support; a valid out-of-range code is an error. Calibration other than
<code>scale: 1</code> and <code>offset: 0</code> is rejected.</p>
<p>The three category columns have <code>zoneCount * categoryCapacity</code> rows, in zone-major order:</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>coverageSums</code></td>
<td>Sum of covered cell fractions for a category; this is fractional support, not an integer count</td>
</tr>
<tr>
<td><code>classAreas</code></td>
<td>Category coverage multiplied by the absolute affine determinant</td>
</tr>
<tr>
<td><code>proportions</code></td>
<td>Category coverage divided by total valid category coverage in the zone</td>
</tr>
</tbody>
</table>
<p>The remaining columns have <code>zoneCount</code> rows:</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>coveredArea</code></td>
<td>All represented coverage, including nodata cells</td>
</tr>
<tr>
<td><code>validArea</code></td>
<td>Represented area with valid category values</td>
</tr>
<tr>
<td><code>missingArea</code></td>
<td>Represented area whose categories are masked or nodata</td>
</tr>
<tr>
<td><code>majority</code></td>
<td>Present category with greatest fractional support; greatest category wins exact ties</td>
</tr>
<tr>
<td><code>minority</code></td>
<td>Present category with least fractional support; lowest category wins exact ties</td>
</tr>
<tr>
<td><code>validity</code></td>
<td>One when coverage is complete and valid category support is positive</td>
</tr>
</tbody>
</table>
<p>For complete zones, class areas sum to valid area, and valid plus missing area equals covered
area, within float32 rounding. Proportions sum to one when valid support is positive. Absent
categories have zero coverage and area and never win minority. Complete empty or fully missing
zones have zero class areas, NaN proportions, <code>0xffffffff</code> winners and zero validity. Their area
outputs still distinguish an empty zone from a zone containing only missing categories.</p>
<p>Overflow, inconsistent active/required counts, malformed active tuples, and covered unmasked
out-of-range category IDs invalidate every zone. Failed polygon triangulation invalidates its
zone. Float32 overflow of a zone's covered area also invalidates that zone. Invalid zones return
NaN in every floating output, <code>0xffffffff</code> winners and zero validity. This separates incomplete
or numerically unrepresentable results from explicit missing category area. Input and output
buffers must be distinct; input updates are read on every execution of the same compiled graph.</p>
<h2 id="sparse-and-string-zone-ids">Sparse and string zone IDs</h2>
<p>Pass <code>zoneDictionary</code> as a packed <code>uint32</code> view with <code>Buffer.STORAGE</code> usage and exactly
<code>zoneCount</code> strictly increasing source IDs in <code>[0, 4294967294]</code>. The value <code>0xffffffff</code> is
reserved for missing IDs. Put source IDs in <code>coverage.zoneIds</code> and order <code>coverage.zoneValidity</code>
by dictionary row. Output row <code>i</code> belongs to <code>zoneDictionary[i]</code>. Class output row
<code>i * categoryCapacity + category</code> uses the same zone order. Omit <code>zoneDictionary</code> to consume
the dense IDs from <code>GPURasterFractionalCoverage</code> directly.</p>
<p>Dictionary mode requires caller-owned <code>uint32</code> views for <code>output.sourceZoneIds</code> and
<code>output.denseZoneRows</code>, each with at least <code>zoneCount</code> rows, and a one-row <code>uint32</code> view for
<code>output.status.invalidCount</code>. A valid dictionary produces the source IDs and zero-based row
indices in the first <code>zoneCount</code> mapping rows. The contributor leaves the suffix of each view
untouched. Tuple and dictionary contents can change across submissions with the same views and
capacities.</p>
<p>With a valid dictionary, <code>invalidCount</code> counts active tuples whose IDs are absent or missing.
With a malformed dictionary, it counts dictionary entries equal to <code>0xffffffff</code> or less than
or equal to their predecessor, counting each offending entry once. In that case <code>sourceZoneIds</code>
echoes the supplied IDs and the <code>denseZoneRows</code> prefix contains <code>0xffffffff</code>. Either error
invalidates all statistics for that submission, with NaN floats, <code>0xffffffff</code> winners and zero
validity. The inactive tuple suffix is ignored.</p>
<p>Each supplied <code>coverage.status</code> view is a single <code>uint32</code> row. When supplied,
<code>coverage.status.complete</code> must contain <code>1</code> for the statistics to be valid. The contributor
checks it on every submission in both dense and dictionary modes.</p>
<p>For string IDs, supply one label per tuple and a caller dictionary with a distinct integer in
<code>[0, 4294967294]</code> for each label. <code>encodeRasterFractionalZoneIds</code> sorts the numeric assignments
and encodes unknown labels as <code>0xffffffff</code>.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {encodeRasterFractionalZoneIds} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> labelIds</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Map</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  [</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'north'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4000000000</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  [</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'west'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">7</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">zoneIds</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">zoneDictionary</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> encodeRasterFractionalZoneIds</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'north'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'west'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], labelIds);</span></span></code></pre>
<p>Upload <code>zoneIds</code> as <code>coverage.zoneIds</code> and <code>zoneDictionary</code> as the dictionary input. For this
example the output rows are west, then north. Retain <code>labelIds</code> to resolve the returned IDs
to labels.</p>
<h2 id="bounds-and-units">Bounds and units</h2>
<table>
<thead>
<tr>
<th>Route</th>
<th>Logical groups <code>zoneCount * (categoryCapacity + 1)</code></th>
<th>Coverage tuple capacity</th>
<th>Sort tile size</th>
</tr>
</thead>
<tbody>
<tr>
<td>Default <code>mode: 'tiled'</code></td>
<td>At most 4,294,967,294 (<code>2^32 - 2</code>)</td>
<td>1 through 4,294,967,294</td>
<td><code>tupleTileSize</code>: 1 through 1,048,576</td>
</tr>
<tr>
<td>Reference <code>mode: 'exact'</code></td>
<td>At most 65,535</td>
<td>1 through 1,048,576</td>
<td>One full sort; an explicit tile size must cover the tuple capacity</td>
</tr>
</tbody>
</table>
<p>Both routes require <code>categoryCapacity</code> from 1 through 65,534 and positive <code>zoneCount</code>.
The extra group per zone stores missing support. Tiling bounds one sort allocation, while
caller-owned output bindings and dense group scratch must each fit the device. In particular,
category columns have <code>zoneCount * categoryCapacity</code> float32 rows, and segment offsets need
<code>4 * (groups + 1)</code> bytes. Each backing buffer must also fit <code>maxBufferSize</code>.</p>
<p>The command estimate for dense IDs is <code>8 + 256 * ceil(tupleCapacity / tupleTileSize) &#x3C;= 32768</code>,
which allows up to 127 tiles. With <code>zoneDictionary</code>, the estimate is
<code>11 + 260 * ceil(tupleCapacity / tupleTileSize) &#x3C;= 32768</code>, which allows up to 125 tiles.
The dictionary path adds two <code>uint32</code> scratch words per tile slot and six scalar words.
These are hard logical and allocation bounds.
Use the side-effect-free planner before graph declaration, with the same props and device limits:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPURasterFractionalCategoricalStatistics,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterFractionalCategoricalStatisticsProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> planFractionalCategories</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">props</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterFractionalCategoricalStatisticsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> plan</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterFractionalCategoricalStatistics.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getExecutionPlan</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(props, device.limits);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">plan.feasible) {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    console.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(plan.constraints.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">filter</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">constraint</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =></span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> !</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">constraint.satisfied));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // plan.route, plan.tupleTileSize, plan.tiles, plan.estimatedCommandNodeCount</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> plan;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>The planner uses the constructor's side-effect-free port, option, format, length and alias checks,
and shares selection, binding/scratch expressions and per-stage device checks with declaration. It declares no graph resources. Invalid option spellings and invalid
explicit tile sizes throw; supported shapes report fit through <code>feasible</code> and named constraints.
Exact mode preserves the historical full-sort reduction order. Tiled mode uses the same planar
coverage, merging support in tile order before normalization; changing the tile size can change
float32 sum rounding and near-tie outcomes. No tolerance merges nearly equal categories.
Cell area must be positive and representable in float32.</p>
<p>Public coverage and patch-metrics packets retain the signed physical determinant of the original
affine in word 6. Clipping inverts the packed axes independently. The analysis-core resolver's
coordinate packet instead carries its packed-axes determinant and exposes <code>affineDeterminant</code>
separately.</p>
<p>Areas are squared coordinate units from the affine determinant. By default that is the
determinant of <code>grid.affine</code>, fixed at compile time. Pass the optional <code>parameters</code> prop (the
per-frame georeference view given to <code>GPURasterFractionalCoverage</code>) to read the determinant on
every encoding instead, so <code>classAreas</code>, <code>coveredArea</code>, <code>validArea</code> and <code>missingArea</code> follow a
georeference repacked for another cell size. By default geographic degree grids do not
produce square meters; set <code>cellSizeMode: 'geographic'</code> (degrees) or <code>'web-mercator'</code> (EPSG:3857
meters) for WGS84 ground square meters. Each coverage fraction is then weighted by the ground area
per world area of its row using the grid-derived WGS84 midpoint model (the product of
the two local ground scales at the row midpoint, rather than an integrated geodesic cell area, so
<code>coverageSums</code> holds weighted coverage and <code>proportions</code> are area proportions). The row edges are
read from <code>parameters</code> (origin y and row step y, slots 1 and 5) on every encoding when it is given,
so the ground scale follows a repacked georeference together with the cell area; without
<code>parameters</code> they are baked from <code>grid.affine</code>. The grid must be axis-aligned. Nonzero packed
cross-axis terms suppress every dependent result for that frame (NaN areas/proportions and
validity zero), and an aligned later submission restores validity. The default <code>'uniform'</code> keeps planar coordinate units. Missing area describes nodata inside the supplied raster footprint; it
does not estimate a polygon's area outside that footprint. This API does not add observation
weights, spherical areas, category dictionary discovery, or implicit tile stitching.</p>
<h2 id="reference-evidence">Reference evidence</h2>
<p>The checked-in generator <code>modules/analysis/test/oracles/rs02-fractional-categories.py</code> pins
exactextract 0.3.0, NumPy 2.2.6 and Shapely 2.1.2. It calls exactextract <code>frac</code>, <code>majority</code>,
<code>minority</code>, <code>count</code>, and Cartesian area-weighted count directly. A separate all-valid raster
retains missing-cell coverage. Shapely constructs partial-cell multipart and hole geometries;
it does not compute the expected statistics. Fixtures retain versions and generator hash.</p>
<p>The majority/minority tie rules match the <a href="https://github.com/isciences/exactextract/blob/v0.3.0/src/raster_stats.h">pinned exactextract implementation</a>.
Coverage and observation-weight meanings follow the <a href="https://isciences.github.io/exactextract/operations.html">official operations reference</a>.
The tests compare every category, retain empty classes, verify area conservation, compose actual
GPU polygon coverage with the reducer, and update categories, masks and failure status on one
compiled graph. Tests are executable evidence only after the corresponding GPU run succeeds.</p>
<h2 id="executable-examples">Executable examples</h2>
<p>These examples use explicit synthetic inputs and expose real GPU graph captures.</p>
<h3 id="gpurasterfractionalcategoricalstatistics-1">GPURasterFractionalCategoricalStatistics</h3>
<p>{/* lens:GPURasterFractionalCategoricalStatistics */}</p>
<p><a href="/luma-contributors/fn/fractional-category-composition">View Fractional category composition (graph)</a></p>
<p>The polygon-composition test compares floating outputs and input coverage tuples with an absolute
plus relative bound of <code>4 * 2^-23 + 4 * 2^-23 * abs(reference)</code>. Triangle clipping can introduce
nonbinary intersection ratios even for these dyadic polygon coordinates. The observed hole-zone
class area was <code>11.999998092651367</code> versus <code>12</code> (two float32 ULP). Direct tuple-fed comparisons
retain an absolute <code>5e-7</code> bound; category winners, tuple identities and validity flags remain exact.</p>
<p>Discrete majority/minority ties apply to <strong>represented float32 coverage sums</strong>, not ideal polygon
areas. Clipping roundoff can split an ideal geometric tie: in the updated hole-zone fixture,
exactextract chooses minority category 0 while the GPU composition chose category 3. The composed
test therefore validates each captured GPU coverage tuple against exactextract first, then computes
expected winners independently from those captured input weights and asserts exact category
equality. Each fixture zone/class has at most two contributing cells, allowing an independent
double sum followed by one float32 rounding without copying the GPU reduction tree. The test logs
the captured fractions and class supports when these winners differ from ideal geometry. This is
composition validation under represented weights; direct exactextract tie parity remains covered
by the separate reference-tuple test. No near-tie epsilon changes the API's tie rule.</p>
<p>For large absolute coordinates, pack coverage with
<code>getGPURasterFractionalCoverageParameterValues(grid, {localOrigin: [originX, originY]})</code>
and subtract that origin from the original binary64 polygon vertices before float32 upload.
Pass this same georeference as <code>parameters</code>. This overload returns ten float32 words: the legacy
first eight words (word 7 remains ignored padding), followed by layout discriminator <code>2</code> and the
absolute Y offset in words 8 and 9. The explicit layout restores absolute Y for geographic and
Web Mercator row-area weighting. The historical <code>(grid, target?)</code> overload still writes eight words,
preserves destination identity across JavaScript realms, and ignores nonzero legacy padding.
A reused destination for the options overload must have at least ten words.</p>`};export{e as default};