var e={slug:`api/reused-analysis-preparation`,title:`Source topology and wide numeric profiling`,html:`<h1 id="source-topology-and-wide-numeric-profiling">Source topology and wide numeric profiling</h1>
<h3 id="preparearrowtableforgpuanalytics"><code>prepareArrowTableForGPUAnalytics</code></h3>
<p>Import from <code>@luma-contributors/analysis/analysis-core</code>. Preparation is a host step before upload;
it retains source record-batch order, row offsets, null validity and field metadata. Use
<code>sourceBatches</code> to map a batch-local row to <code>sourceRowIndexOffset + localRow</code>; retain
<code>sourceRowCount</code> even for time-only tables, whose prepared <code>table</code> has no columns.</p>
<table>
<thead>
<tr>
<th>Source Arrow type</th>
<th>Prepared representation</th>
<th>Precision and validity</th>
</tr>
</thead>
<tbody>
<tr>
<td>Float16</td>
<td>Float32</td>
<td>Exact widening of each stored half-precision value; nulls remain null. No narrowing policy required.</td>
</tr>
<tr>
<td>Float32</td>
<td>Float32</td>
<td>Existing portable scalar data is borrowed.</td>
</tr>
<tr>
<td>Boolean / integers through 32 bits</td>
<td>Uint32 / Int32</td>
<td>Exact widening; nulls remain null.</td>
</tr>
<tr>
<td>Utf8 / LargeUtf8</td>
<td>Dictionary with Uint32 codes and Utf8 labels</td>
<td>Lossless label preparation; nulls remain null, not category zero. LargeUtf8's 64-bit source offsets are not numeric values to narrow.</td>
</tr>
<tr>
<td>Float64 / wide integers / supported wide Decimal</td>
<td>Float32</td>
<td>Explicit precision policy required, as described below.</td>
</tr>
<tr>
<td>Numeric dictionary (<code>extendedNumericTypes: true</code>)</td>
<td>Int32, Uint32 or Float32</td>
<td>Decode values using each batch's dictionary. A null index or a null dictionary value yields a null.</td>
</tr>
<tr>
<td>Numeric <code>FixedSizeList</code> (<code>extendedNumericTypes: true</code>)</td>
<td>Width 2–4 with Int32, Uint32 or Float32 components</td>
<td>Preserve the parent null and each component null in visible rows.</td>
</tr>
<tr>
<td>Timestamp</td>
<td>Separate low/high Uint32 words and Uint32 validity</td>
<td>Exact ticks in the Timestamp type's unit. Retain words, validity and chunk boundaries.</td>
</tr>
<tr>
<td>DateDay / DateMillisecond</td>
<td>Separate low/high Uint32 words and Uint32 validity</td>
<td>Both normalize to milliseconds; a DateDay value of 2 becomes 172800000 millisecond ticks.</td>
</tr>
<tr>
<td>Explicitly declared Int64 time</td>
<td>Separate low/high Uint32 words and Uint32 validity</td>
<td>Exact ticks in the unit declared through <code>timeColumns</code>.</td>
</tr>
<tr>
<td>Duration (<code>extendedTemporalTypes: true</code>)</td>
<td>Low/high Uint32 words and Uint32 validity in <code>timeSpanColumns</code></td>
<td>Exact signed ticks in the original Arrow unit.</td>
</tr>
<tr>
<td>IntervalYearMonth / IntervalDayTime (<code>extendedTemporalTypes: true</code>)</td>
<td>Signed interval components and Uint32 validity in <code>timeSpanColumns</code></td>
<td>Exact total months or independently signed days and milliseconds.</td>
</tr>
</tbody>
</table>
<p>Category preparation reconciles labels across selected batches. Reuse returned <code>dictionaries</code>
for stable unordered codes in a later call; independently prepared tables do not automatically
share a codebook. The resulting dictionary enforces
<code>MAXIMUM_ARROW_ANALYTICS_CATEGORY_COUNT = 4294967295</code> categories: codes 0 through 4294967294;
<code>0xffffffff</code> is reserved for missing keys. Capacity is checked before adding a new label.
Independently, each rebuilt physical Utf8 dictionary permits at most
<code>MAXIMUM_ARROW_ANALYTICS_DICTIONARY_BYTE_LENGTH = 2147483647</code> encoded bytes across all labels,
including when the source is LargeUtf8. Split larger string sets into separately prepared
dictionaries. These are preparation limits; downstream device and producer limits still apply.
Installed and reused labels must be unique strings. An ordered dictionary must preserve its exact
ordinal definition (labels and order) across batches <strong>within one source</strong>. For cross-source
equality, <code>prepareArrowKeyPairForGPUAnalytics</code> reconciles the two sources by decoded label into
one unordered equality codebook; the left and right sources may have different ordinal orders.
The per-source consistency check still applies. For unordered source dictionaries, a valid index
that decodes to a null label has eligibility zero; index validity alone does not establish a usable
key. An observed ordered definition requires unique string labels: a null label is rejected before
any eligibility mask is returned.</p>
<p>A schema-only ordered dictionary has no observed ordinal definition and does not install an empty
definition in returned <code>dictionaries</code>. The first actual dictionary establishes that definition.
A physically observed empty dictionary, or an explicitly reused empty definition, is a real
definition and must agree with later batches. See the
<a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpukeylookup">paired-key example</a> for shared codes, chunk boundaries,
source-aligned eligibility and exact integer keys.</p>
<p><code>prepareArrowMeasureColumnsForGPUAnalytics</code> accepts Float16, Float32 and Float64 measures.
With <code>extendedNumericTypes: true</code>, it also accepts dictionary columns whose decoded values have
one of these float types. Integer measures are unsupported. Float16 widens exactly, Float32 retains
its stored values, and Float64 needs the explicit precision policy below. Measures retain the
source field's units and record-batch boundaries. Each measure has independent validity. Null lanes
become NaN and real zeros remain zero. Keep these masks separate from key eligibility and from each
other. The <a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpugroupstatistics">nullable-measure example</a> shows
COUNT(*) = 3, COUNT(x) = 2 and separate means 1 and 8 without intersecting the masks.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> *</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> as</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'apache-arrow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {prepareArrowTableForGPUAnalytics} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> source</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Table</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  measurement: arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">vectorFromArray</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1.5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">null</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3.25</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Float16</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">()),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  label: arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">vectorFromArray</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'a'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">null</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'b'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">LargeUtf8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">())</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> prepared</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> prepareArrowTableForGPUAnalytics</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(source);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> measurement</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> prepared.table.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getChild</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'measurement'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Float32 [1.5, null, -3.25]</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> label</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> prepared.table.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getChild</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'label'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// labels ['a', null, 'b'], not ['a', 'a', 'b']</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> codebook</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> prepared.dictionaries[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'label'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// values ['a', 'b']</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Preserve Arrow validity when uploading: a null's physical numeric lane can contain zero.</span></span></code></pre>
<p>These two routes are lossless preparation, separate from wide-number narrowing.
Float64, Int64, Uint64 and wide Decimal
columns (<code>bitWidth >= 64</code>, including Decimal64, Decimal128 and Decimal256) require an explicit
<code>float64</code> precision policy before narrowing to Float32. Decimal32 is unsupported. For wide
integers and decimals, preparation rounds the original signed coefficient and decimal scale
directly to nearest-even Float32. <code>mode: 'exact'</code> rejects any changed value, including
<code>9007199254740993</code> and Decimal128 <code>1.0000000000000001</code>.</p>
<p>Round mode compares the error of a finite candidate with
<code>maximumAbsoluteError + maximumRelativeError * abs(original)</code>. Int64, Uint64 and supported Decimal
columns compare budgets with exact rational arithmetic. Float64 columns compute the error and
budget expression with JavaScript binary64 arithmetic. For example, with relative budget
<code>1 / 16777281</code> and absolute budget <code>0</code>, Float64 <code>16777281</code> accepts candidate <code>16777280</code>, while
Decimal128 rejects it because the binary64 relative budget is slightly too small.</p>
<p>Wide integer and Decimal error reports round each exact rational error once to nearest-even
binary64, including subnormals. An Int64 value of <code>9007199254740993</code> accepts an absolute budget
of <code>1</code> and reports an error of <code>1</code>. Extreme Decimal scales do not require constructing an enormous
power of ten: zero remains exact, definite overflow rejects, and definite underflow respects the
budget and preserves the sign of zero. An absolute error below half <code>Number.MIN_VALUE</code> reports
zero while its relative error is still <code>1</code>. Nulls and record-batch topology are preserved.
The standalone <code>convertWideNumericValue</code> / <code>convertWideNumericVector</code> helpers convert through JavaScript numbers;
they do not establish an exact Float32 precision policy for Decimal values.</p>
<h3 id="numeric-dictionaries-and-fixed-size-vectors">Numeric dictionaries and fixed-size vectors</h3>
<p>Set <code>extendedNumericTypes: true</code> in <code>PrepareArrowTableForGPUAnalyticsOptions</code> to prepare numeric
dictionaries and numeric <code>FixedSizeList</code> columns. The option defaults to <code>false</code> and also applies
to <code>prepareArrowBatchesForGPUAnalytics</code>.</p>
<p>Numeric dictionaries decode one value per row using the dictionary of that source batch.
Preparation checks signed and unsigned 64-bit indices against the dictionary length before
converting them to JavaScript lookup positions. Decoded numeric fields and dictionary-encoded
list components are declared nullable across batches. <code>prepared.dictionaries</code> holds the codebooks
for string categories only.</p>
<p>Fixed-size lists with widths 2 through 4 prepare as packed vectors. Portable Int32, Uint32 and
Float32 lists borrow their Arrow buffers. Conversion supports Arrow slices and offset parents
with padded children. Each non-null parent row requires a complete physical component range.
The prepared Arrow table preserves parent nulls and the nulls of components in visible rows.
On upload, row validity is zero if the parent or any component is null.</p>
<p>The same <code>float64</code> precision policy applies to Float64, Int64, Uint64 and supported wide Decimal
values in dictionaries and list components. Unreferenced dictionary values and components of
null parent rows are skipped when computing conversion errors.</p>
<p>Each batch supports at most 2,147,483,647 components per vector column. A combined prepared Arrow
table supports at most 4,294,967,295 rows and 4,294,967,295 flattened components per vector column.
Use <code>prepareArrowBatchesForGPUAnalytics</code> for larger combined totals. Uploads are subject to device
limits.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Table} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'apache-arrow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {makeGPUAnalyticsTableFromArrowTable} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/arrow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {prepareArrowTableForGPUAnalytics} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> source</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Table</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Arrow batches with numeric dictionaries or fixed-size lists</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> prepared</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> prepareArrowTableForGPUAnalytics</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(source, {extendedNumericTypes: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> uploaded</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> makeGPUAnalyticsTableFromArrowTable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, prepared.table);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Use uploaded.table and uploaded.validity together. After the graph is destroyed:</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">uploaded.table.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">destroy</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">for</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> validity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Object.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">values</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(uploaded.validity)) validity?.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">destroy</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span></code></pre>
<h3 id="nullable-arrow-time-keep-words-and-validity-together">Nullable Arrow time: keep words and validity together</h3>
<p>Declare the unit for an Int64 time column with <code>timeColumns</code>. Timestamp retains its Arrow unit;
both DateDay and DateMillisecond normalize to milliseconds. Use the prepared column's <code>unit</code> for window endpoints and relative-time origins,
rather than assuming the physical source unit: two DateDay days become <code>172800000n</code> milliseconds,
so an exact window for that date is <code>[172800000n,172800000n]</code>, not <code>[2n,2n]</code>.
<code>prepared.timeColumns[name]</code> contains independent low/high word chunks and
one Uint32 validity value per source row (nonzero means valid), in the same record-batch layout.
<code>makeGPUTimeVectorFromPreparedArrowColumn(device, column)</code> uploads both and returns their
temporal context. Import both vectors into the same graph, keep their ordered chunks aligned,
and call the upload's <code>destroy()</code> after the compiled graph is destroyed.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> *</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> as</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'apache-arrow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {prepareArrowTableForGPUAnalytics} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> source</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Table</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  time: arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">vectorFromArray</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">null</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">n</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">n</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Int64</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">())</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> prepared</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> prepareArrowTableForGPUAnalytics</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(source, {timeColumns: {time: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'millisecond'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> time</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> prepared.timeColumns[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'time'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// time.chunks[0]: [0, 0, 0, 0, 10, 0]; time.validity[0]: [0, 1, 1].</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// A zero word pair alone cannot distinguish the null at row 0 from epoch zero at row 1.</span></span></code></pre>
<p>For <code>GPUTimeWindowFilter</code>, use the unsorted route with
<code>additionalPredicates: [{kind: 'selection', mask: timeValidity}]</code>, where <code>timeValidity</code> is the
uploaded validity vector aligned with <code>timestamps</code>. Window <code>[0n, 0n]</code> then selects source row
1 only, with count 1. <code>sorted: true</code> requires all-valid, nondecreasing instants in a single packed view.
It rejects additional predicates and a <code>GraphVectorView</code>, even one containing a single chunk.
Select an established all-valid, nondecreasing packed chunk or contiguous slice; an all-valid
slice alone does not establish order. Retain its original source-row offset. For the example,
the valid slice starts at source row 1; add 1 to each returned slice-local row. An order check
alone cannot distinguish the two zero pairs. Use <code>validateOrder: true</code> with an
<code>output.orderViolations</code> word during development to check order; also establish validity separately.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphVectorView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> timestamps</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphVectorView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// uploaded [null, 0n, 10n], one chunk</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> chunkIndex</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> chunk</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> timestamps.data[chunkIndex]; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// packed GraphDataView, not the vector wrapper</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> chunkSourceRowOffset</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// prepared.sourceBatches[chunkIndex].sourceRowIndexOffset in general</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> firstValidRow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> validRowCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// caller established that this entire slice is valid AND nondecreasing</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sortedTimestamps</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(chunk.buffer, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  byteOffset: chunk.byteOffset </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> firstValidRow </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> chunk.byteStride,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  byteStride: chunk.byteStride,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  length: validRowCount</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Use sortedTimestamps with sorted: true; omit additionalPredicates on that route.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// For a whole verified chunk use chunk itself and firstValidRow = 0 instead.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sourceRowOffset</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> chunkSourceRowOffset </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> firstValidRow;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sliceLocalRow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// zero-window result from this slice</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> originalRow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> sourceRowOffset </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> sliceLocalRow; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// original row 1</span></span></code></pre>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Buffer, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUParameterBuffer,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  readPackedBuffer,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  makeGPUTimeVectorFromPreparedArrowColumn,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> PreparedArrowAnalyticsTimeColumn</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUTimeWindowFilter,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUTimeWordsRelative,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPU_TIME_WINDOW_FILTER_WORD_PARAMETER_LENGTH,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUTimeWindowFilterWordParameterValues</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> time</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> PreparedArrowAnalyticsTimeColumn</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// prepared millisecond ticks, including validity</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> upload</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> makeGPUTimeVectorFromPreparedArrowColumn</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, time);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> timestamps</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importGPUVector</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'arrow-times'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, upload.timestamps);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> timeValidity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importGPUVector</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'arrow-time-validity'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, upload.validity);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> windowParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'time-window'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">GPU_TIME_WINDOW_FILTER_WORD_PARAMETER_LENGTH</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUTimeWindowFilterWordParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({start: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">n</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, end: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">n</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">})</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> outputUsage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Buffer.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">STORAGE</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Buffer.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">COPY_SRC</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> rowsBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> device.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'selected-time-rows'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, byteLength: Math.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">max</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, timestamps.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">*</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, usage: outputUsage</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> countBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> device.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'selected-time-count'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, byteLength: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, usage: outputUsage});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> overflowBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> device.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'selected-time-overflow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, byteLength: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, usage: outputUsage});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> rows</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'selected-time-rows'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, byteLength: rowsBuffer.byteLength, usage: outputUsage}, rowsBuffer),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  {format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: timestamps.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> count</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'selected-time-count'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, byteLength: countBuffer.byteLength, usage: outputUsage}, countBuffer),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  {format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> overflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'selected-time-overflow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, byteLength: overflowBuffer.byteLength, usage: outputUsage}, overflowBuffer),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  {format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTimeWindowFilter</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  timestamps,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  window: windowParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  additionalPredicates: [{kind: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'selection'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, mask: timeValidity}],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {rows, status: {count, overflow}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Keep the same ordered timestamp/validity chunks for relative-time conversion.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> relativeColumns</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> timestamps.data.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">map</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">((</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">chunk</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">chunkIndex</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> id</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> \`relative-time-\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">chunkIndex</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> buffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> device.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    id, byteLength: Math.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">max</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, chunk.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">*</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, usage: outputUsage</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  });</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({id, byteLength: buffer.byteLength, usage: outputUsage}, buffer),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    {format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: chunk.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  );</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (chunk.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> ></span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTimeWordsRelative</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      id,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      timestamps: chunk,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      mask: timeValidity.data[chunkIndex],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      temporalContext: upload.temporalContext,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      origin: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">n</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// milliseconds after Unix epoch here; use the prepared column's unit</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      output</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    }));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {buffer, output};</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Call only after encoding and submitting the graph; do not rewrite inputs during these reads.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">async</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> readSelectedRows</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">() {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">countWords</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">overflowWords</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> Promise</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">all</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">    readPackedBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(countBuffer, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">    readPackedBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(overflowBuffer, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  ]);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> selectedRows</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> readPackedBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(rowsBuffer, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, countWords[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {rows: selectedRows, count: countWords[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], overflow: overflowWords[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]};</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">async</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> readRelativeChunks</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">() {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> Promise</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">all</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(relativeColumns.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">map</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(({</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">buffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">output</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">    readPackedBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(buffer, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, output.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  ));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Only the compact prefix is read; any tail beyond status.count is unspecified.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// After reads and compiled-graph destruction: destroy rowsBuffer, countBuffer, overflowBuffer,</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// each relativeColumns buffer, windowParameters and upload. These resources are caller-owned.</span></span></code></pre>
<p><code>GPUTimeWordsRelative</code> accepts the optional chunk-aligned <code>mask</code> shown above: a zero mask writes
NaN, while a valid timestamp equal to the origin writes 0. With origin <code>0n</code>, <code>[null,0n,10n]</code>
therefore produces <code>[NaN, 0, 10]</code> milliseconds, with the same source-row layout. The input word
pair <code>[0,0]</code> alone is insufficient; omit the mask only for established all-valid input.
Consumers such as <code>GPUKnoxTest</code>, <code>GPUMantelTest</code>,
<code>GPUSpaceTimeVariogram</code>, float-mode <code>GPUTemporalReduction</code> and float trajectory paths need
valid-row compaction when their particular input contract has no aligned missing-time mask.
Do not pass a null's stored zero as a real observation.</p>
<h3 id="exact-arrow-durations-and-intervals">Exact Arrow durations and intervals</h3>
<p>Set <code>extendedTemporalTypes: true</code> in <code>PrepareArrowTableForGPUAnalyticsOptions</code> to prepare selected
Arrow duration and interval columns with <code>prepareArrowTableForGPUAnalytics</code> or
<code>prepareArrowBatchesForGPUAnalytics</code>. When enabled, <code>timeSpanColumns</code> holds each prepared column's
field metadata and one owned <code>Uint32Array</code> of value words in <code>chunks</code> and one <code>Uint32Array</code> in
<code>validity</code> per source batch. Null rows have zero words and validity zero. A valid zero has validity
one. Use <code>sourceRowCount</code> and <code>sourceBatches</code> to recover row topology when <code>table</code> has no scalar
or vector columns. The batch API checks selected time span layouts and declarations at iterator
creation, including for schema-only tables and physical zero-row batches.</p>
<table>
<thead>
<tr>
<th>Arrow type</th>
<th><code>kind</code></th>
<th>GPU <code>values</code> format</th>
<th>Row encoding</th>
</tr>
</thead>
<tbody>
<tr>
<td>Duration</td>
<td><code>duration</code></td>
<td><code>uint32x2</code></td>
<td>Signed 64-bit ticks stored low word first. <code>unit</code> retains <code>second</code>, <code>millisecond</code>, <code>microsecond</code> or <code>nanosecond</code>.</td>
</tr>
<tr>
<td>IntervalYearMonth</td>
<td><code>year-month</code></td>
<td><code>sint32</code></td>
<td>Signed 32-bit total months, with <code>unit: 'month'</code>.</td>
</tr>
<tr>
<td>IntervalDayTime</td>
<td><code>day-time</code></td>
<td><code>sint32x2</code></td>
<td>Signed 32-bit days followed by signed 32-bit milliseconds, with <code>units: ['day', 'millisecond']</code>.</td>
</tr>
</tbody>
</table>
<p>Interpret the CPU interval words as signed 32-bit components. Each day-time field retains its
own sign and magnitude. Durations and intervals carry no epoch or time zone. Use <code>timeColumns</code>
and <code>makeGPUTimeVectorFromPreparedArrowColumn</code> for Arrow Date, Timestamp and explicitly declared
signed Int64 instants. A <code>timeColumns</code> declaration for a selected duration or interval is rejected.</p>
<p>Import <code>makeGPUTimeSpanVectorFromPreparedArrowColumn</code> and its types from
<code>@luma-contributors/analysis/analysis-core</code>. Call it with the device and a
<code>PreparedArrowAnalyticsTimeSpanColumn</code> to upload its words and validity. It validates the layout
and chunk sizes before allocating and returns <code>values</code>, <code>validity</code> and the prepared column as
<code>metadata</code>. Call the returned <code>destroy()</code> when both vectors are no longer in use. Each values or
validity chunk must fit the device's storage binding and buffer size limits. Use smaller Arrow
record batches when a chunk exceeds either limit.</p>
<p>For a nonempty chunk with a validity bitmap, the Arrow bit offset plus row count must be at most
2,147,483,647. Rebase the bitmap to a smaller offset before preparing a slice that exceeds this
limit. Preparation rejects <code>MONTH_DAY_NANO</code> because Arrow JS 17 lacks the required decoding and
uses a three-word slice stride for its four-word layout. General nested types and binary
interpretation remain open.</p>
<h4 id="kepler-residency">Kepler residency</h4>
<p>Set <code>normalization.extendedTemporalTypes: true</code> on <code>KeplerComputeSession.importArrowDataset</code>
or <code>KeplerArrowStreamPublisher</code> from <code>@luma-contributors/kepler</code>. Read
<code>snapshot.value.timeSpanColumns[name]</code> for the dataset-owned GPU <code>values</code> and <code>validity</code>
vectors and their prepared <code>metadata</code>. The map is read-only. The vectors use the formats
above, with one <code>uint32</code> validity word per row. The CPU words remain in
<code>snapshot.value.prepared.timeSpanColumns</code>. Use <code>prepared.sourceBatches</code> for batch row counts
and source offsets, including physical zero-row batches.</p>
<p>Keep a dataset lease while using the vectors and pass the caller's submission fence to
<code>lease.release(completion)</code>. Stream revisions share the earlier buffers in their original
batch order. Import accounts for each retained CPU backing allocation once per dataset.
Stream admission counts a shared CPU backing allocation once across queued admissions,
published batches and leased revisions. The stream queue byte limit counts each batch's
source backing capacity separately. Timestamp and span uploads account for the bytes in
each values and validity buffer, including an eight-byte backing allocation per empty
chunk buffer. Each buffer must fit the device's storage binding and buffer size limits.</p>
<p><code>adoptArrowDataset</code> accepts a retained Arrow table whose span fields match the prepared
layouts, units and source batch boundaries. It wraps the caller's batch-aligned scalar
outputs and uploads the prepared spans separately. Include the actual scalar buffer
sizes and span uploads in the GPU reservation. Imported and adopted Arrow tables and
completed Arrow streams can restore spans on a replacement device from the retained
prepared words.</p>
<p><code>adoptResidentDataset</code> accepts a prepared <code>timeSpanColumns</code> map, with names distinct from
scalar and timestamp columns and one values chunk and one validity chunk per scalar
batch. Budget for the scalar buffers, timestamp uploads and span uploads in the GPU
reservation. The CPU reservation covers the row cache and counts backing allocations
shared by timestamps and spans once. The lazy Arrow view exposes the scalar schema.
Lazy resident datasets require re-creation after device loss. Both adoption methods
return <code>null</code> before staging uploads when the request is already aborted.</p>
<p>The session exposes spans alongside <code>columns</code> and <code>timeColumns</code>. Scalar exploration and
timestamp filtering do not consume spans. In the Kepler Compute example, GPU SQL refuses
span references and wildcard projections that would include a span. Explicit projections
of supported scalar fields remain available. DuckDB refuses registration of lazy relations
whose Arrow schema omits retained spans before paging rows or transferring the relation.
Exact span materialization for lazy DuckDB relations remains open.</p>
<h3 id="preparegeometryinput"><code>prepareGeometryInput</code></h3>
<p>Import <code>prepareGeometryInput</code> and its types from
<code>@luma-contributors/analysis/gpu-spatial-analysis</code>. The native Arrow adapter takes
<code>(vector, options)</code>, accepts Polygon and MultiPolygon nesting directly, and produces compact
metric XY geometry. This typed example checks null, valid empty and nonempty rows across two
Arrow batches. Coordinates are already local planar metres stored relative to the declared UTM
origin <code>[500000, 0]</code>: the adapter neither projects coordinates nor subtracts <code>frame.origin</code>.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> *</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> as</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'apache-arrow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  prepareGeometryInput,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> PrepareGeometryInputOptions,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> PreparedGeometryInput</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> coordinateType</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">FixedSizeList</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Field</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'xy'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Float64</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">()));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> ringType</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">List</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Field</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'vertices'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, coordinateType));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> polygonType</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">List</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Field</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'rings'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, ringType));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> multiPolygonType</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">List</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Field</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'polygons'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, polygonType));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> shell</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">20</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">30</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">20</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">35</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">20</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> polygon</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [shell];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> polygonColumn</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">vectorFromArray</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">null</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, []], polygonType).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">concat</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">vectorFromArray</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([polygon], polygonType)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> multiPolygonColumn</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">vectorFromArray</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">null</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, []], multiPolygonType).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">concat</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">vectorFromArray</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([[polygon]], multiPolygonType)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> options</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> PrepareGeometryInputOptions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  sourceRowOffset: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">40</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  sourceIds: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">700</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">701</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">702</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  frame: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'local-utm-33n'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, kind: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'crs'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, crs: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'EPSG:32633'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, origin: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">500000</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    anchor: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'relative-origin'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, precision: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32-origin-relative'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    unit: {name: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'meters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, metersPerUnit: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> preparedPolygon</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> PreparedGeometryInput</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> prepareGeometryInput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(polygonColumn, {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  ...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">options, encoding: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'geoarrow.polygon'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> preparedMultiPolygon</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> PreparedGeometryInput</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> prepareGeometryInput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(multiPolygonColumn, {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  ...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">options, encoding: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'geoarrow.multipolygon'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Both: validity [0, 1, 1], empty [0, 1, 0], batchRowOffsets [0, 2, 3].</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Both: sourceRows [40, 41, 42], sourceIds [700, 701, 702].</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Both: geometry.positions [10, 20, 30, 20, 10, 35, 10, 20] (metres).</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Both: geometry.ringOffsets [0, 4]; roundedCoordinateCount = collapsedPositionCount = 0.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Polygon: featureOffsets [0, 0, 1, 2], polygonOffsets [0, 0, 1].</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// MultiPolygon: featureOffsets [0, 0, 0, 1], polygonOffsets [0, 1].</span></span></code></pre>
<p><code>validity = 0</code> identifies a source null; <code>validity = 1, empty = 1</code> identifies a valid empty
geometry. Neither becomes a nonempty feature. Polygon's empty row retains an empty polygon part;
MultiPolygon's empty row has zero parts. Both preserve source feature slots. Malformed schemas or
coordinates reject rather than being silently skipped. Only native XY is supported; project
spherical edges before preparation. Supply authoritative Arrow extension metadata through <code>field</code>
when available; conflicting explicit encoding or metadata is rejected.</p>
<p><code>batchRowOffsets</code> starts each batch in the supplied vector's row domain and ends with its length;
it remains vector-relative after slicing. <code>sourceRows</code> adds <code>sourceRowOffset</code>, so set that offset
to the slice's actual source-row start. Optional <code>sourceIds</code> must contain one caller ID per supplied
row, including null and empty rows; otherwise IDs default to <code>sourceRows</code>. IDs and frame metadata
are copied. Geometry offsets are zero-based vertex, ring and polygon-part indices, with terminal
offsets, rather than caller IDs.
The frame's <code>anchor</code> and <code>precision</code> explicitly identify origin-relative storage. Coordinate
compatibility rejects an otherwise identical relative frame with origin <code>[600000, 0]</code>; equal
frame IDs alone do not make coordinates stored against different origins interchangeable.</p>
<p>The default <code>precision: 'reject-loss'</code> rejects any coordinate changed by Float32 conversion.
To accept rounding explicitly, write
<code>prepareGeometryInput(polygonColumn, {...options, encoding: 'geoarrow.polygon', precision: 'allow-loss'})</code>.
Inspect <code>roundedCoordinateCount</code> (changed scalar coordinates) and <code>collapsedPositionCount</code>
(distinct original XY positions beyond one per rounded XY; repeated vertices do not add loss).
For example, <code>(1073741824, 1)</code> and <code>(1073741825, 1)</code> collapse to the same Float32 XY under
<code>allow-loss</code>: one rounded coordinate and one collapsed position. Prefer subtracting an appropriate
local origin in binary64 before preparation when that loss is unacceptable.
For Polygon/MultiPolygon, both policies reject nonfinite XY or finite values that overflow Float32.
The helper also accepts other native geometry
types: a native Point <code>[NaN, NaN]</code> is a valid empty point under either policy, returning
<code>validity = [1]</code> and <code>empty = [1]</code> rather than a rejection.</p>
<h3 id="preparepolygoncontiguitytopology"><code>preparePolygonContiguityTopology</code></h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>. Accepts source-aligned Arrow
polygon lists, retaining empty and invalid rows, batches and diagnostics. Original binary64 XY
coordinates are interned into Float32 integer identity tokens. They are equality-only values:
never use them for rendering, metric distances or positive snap tolerance. Z is ignored; signed
zero compares equal. No snapping, noding, repair or Float32 coordinate rounding changes adjacency.
Limits are 4096 source rows, 65536 inspected vertex occurrences (including closures and rejected
rows), and 1 MiB of batch metadata. Temporary preparation reserves a conservative 24 MiB.</p>
<p>This preparer requires a <code>PreparedPolygonTopologySource</code> wrapper whose <code>batches[].polygons</code>
contains each original native Arrow Polygon or MultiPolygon vector. Native Polygon nesting is
<code>source row → ring → XY[Z…]</code>; native MultiPolygon adds a polygon-part level. Pass either vector
directly in the batch, retaining source validity and batch offsets. The preparer reads original
XY and <strong>produces</strong> equality tokens; do not replace its input coordinates with tokens or metric
Float32 positions. For metric coordinates use
<a href="#preparegeometryinput"><code>prepareGeometryInput(vector, options)</code></a> above.</p>
<p>Both native forms below retain <code>[null, [], triangle]</code> without manually adapting individual rows:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> *</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> as</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'apache-arrow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  preparePolygonContiguityTopology,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> PreparedPolygonTopologySource</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> coordinateType</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">FixedSizeList</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Field</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'xy'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Float64</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">()));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> ringType</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">List</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Field</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'vertices'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, coordinateType));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> polygonType</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">List</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Field</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'rings'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, ringType));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> multiPolygonType</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">List</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Field</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'polygons'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, polygonType));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> triangle</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">20</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">30</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">20</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">35</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">20</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> nativePolygon</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">vectorFromArray</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">null</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, [], [triangle]], polygonType);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> nativeMultiPolygon</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arrow.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">vectorFromArray</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">null</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, [], [[triangle]]], multiPolygonType);</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> prepareNativeTopology</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">polygons</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> arrow</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Vector</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> topologySource</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> PreparedPolygonTopologySource</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    metadata: {rowCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, invalidRows: []},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    batches: [{id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'native'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, rowCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, sourceRowOffset: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, polygons}]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  };</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> preparePolygonContiguityTopology</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(topologySource);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> polygonTopology</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> prepareNativeTopology</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(nativePolygon);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> multiPolygonTopology</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> prepareNativeTopology</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(nativeMultiPolygon);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Both: geometryMask [0, 0, 1], invalidRows [], positions [0, 0, 1, 0, 2, 0].</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// The three distinct original XY vertices produce three equality tokens; closure is implicit.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Both: featureOffsets [0, 0, 0, 1], polygonOffsets [0, 1], ringOffsets [0, 3].</span></span></code></pre>
<p>The returned zero-based offsets are:</p>
<table>
<thead>
<tr>
<th>Array</th>
<th>Index space</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>ringOffsets</code></td>
<td>Position rows delimiting each ring.</td>
</tr>
<tr>
<td><code>polygonOffsets</code></td>
<td>Ring rows delimiting each polygon part.</td>
</tr>
<tr>
<td><code>featureOffsets</code></td>
<td>Polygon-part rows delimiting each original source feature.</td>
</tr>
<tr>
<td><code>batches[].sourceRowOffset</code></td>
<td>Original source-row start of each retained batch.</td>
</tr>
</tbody>
</table>
<p>Each offsets array includes its terminal offset. Feature slots are not compacted: empty,
source-invalid and malformed rows retain their source row with empty ranges and <code>geometryMask = 0</code>.
Retain original Arrow validity to distinguish null from a valid empty geometry, and
<code>invalidRows</code> for source-invalid or malformed geometry; the mask alone cannot make that distinction.
Caller feature IDs remain separate from these row indices. This preparer returns equality tokens,
not a metric coordinate buffer or a spatial frame declaration.</p>
<p>For example, source vertices <code>(10,20)</code> and <code>(30,20)</code> can become tokens <code>(0,0)</code> and <code>(1,0)</code>.
Their planar distance is 20 source units; the token distance is 1 and has no distance unit.
Keep original XY separately for distance, area, refinement or rendering, project to an appropriate
planar frame when necessary, and subtract a local origin before converting metric XY to Float32.
Never reuse token positions for a metric port, even though their array type is Float32.</p>
<h3 id="computepolygoncontiguityoncpu"><code>computePolygonContiguityOnCPU</code></h3>
<p>Optional CPU route on the prepared tokens, for queen or whole-edge rook adjacency. GPU consumers
use <code>GPUContiguityWeights</code> with zero snap tolerance. The CPU result reports final
capacity loss in <code>status.overflow</code> and the exact slot requirement in <code>status.requiredCount</code>. This
route has no intermediate candidate overflow. geometryMask still controls
which source rows participate in downstream statistics.</p>
<h3 id="gpuwidenumericscan"><code>GPUWideNumericScan</code></h3>
<p>Import from <code>@luma-contributors/analysis/dataframe-analysis</code>. Chunked packed word phases run in
parallel over rows. The caller initializes result words. Props and chunk layout are compile-time;
no per-frame CPU row validation occurs. Command-node budget and device binding limits are checked.
Fewer than 2^32 total rows keep counters and carry sums exact. No readback occurs in the contributor.</p>
<h3 id="exact-aggregates-and-cpu-references">Exact aggregates and CPU references</h3>
<p><code>aggregateInteger64OnGpu</code> / <code>aggregateInteger64Range</code> preserve signed or unsigned 64-bit extrema,
null counts and bigint sums (44-byte summaries). <code>aggregateDecimal128OnGpu</code> /
<code>aggregateDecimal128Column</code> preserve 128-bit unscaled bigint values, decimal scale and exact
scale-normalized comparisons (76-byte summaries). Optional selection skips unselected nulls.
<code>summarizeInteger64Reference</code> and <code>summarizeDecimal128Reference</code> are pure CPU reference routes.
Integer reference inputs are normalized to the declared word width, as resident storage is.</p>
<p><code>makeDecimal128WordVectors(device, column)</code> accepts an Arrow <code>Vector&#x3C;Decimal></code> only when its
physical <code>bitWidth</code> is 128. Every chunk must also be Decimal128 and have the column's scale;
mixed-width or mixed-scale concatenations reject before any device allocation. The upload rejects
other types and widths, including Decimal256. It retains each source chunk, including empty chunks.
When any chunk has nulls, <code>validity</code> has the same topology as <code>words</code>; otherwise it is absent and consumes no
device memory. Call the returned <code>destroy()</code> to free all uploaded vectors.
<code>aggregateDecimal128Column</code> owns and frees its upload.</p>
<h3 id="narrowing-diagnostics">Narrowing diagnostics</h3>
<p><code>diagnoseFloat32Narrowing</code> and <code>scanWideNumericColumnOnGpu</code> share <code>NumericNarrowingReport</code>.
<code>maximumAbsoluteError</code> is an exact bigint for Int64/Uint64, including zero; subtraction happens
before conversion to Number. Integer rounding is nearest-even and avoids binary64 double rounding.
For other formats it is a number: CPU JS absolute difference, or a GPU Float64 lower bound within
relative 2^-31. Overflow and nonfinite counts are separate from the maximum finite error. The GPU
reads six words (24 bytes) over two phases. <code>mergeNumericNarrowingReports</code> keeps the maximum across
chunks. <code>summarizeNarrowingReference</code> independently rounds integer candidates for qualification.
Arithmetic, WGSL-expression and upload helpers are public building blocks, not catalog operators.</p>`};export{e as default};