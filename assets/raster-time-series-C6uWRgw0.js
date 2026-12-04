var e={slug:`api/gpu-raster/raster-time-series`,title:`Raster time series`,html:`<h1 id="raster-time-series">Raster time series</h1>
<p><code>GPURasterHarmonicRegression</code>, <code>GPURasterClimateRunAccumulator</code>, <code>GPURasterGeometricMedianComposite</code>,
<code>GPURasterBestAvailablePixel</code>, <code>GPURasterBFASTMonitor</code>, <code>GPURasterClimateAnomaly</code>, <code>GPURasterHANTS</code>,
<code>GPURasterEOFProjection</code> and <code>GPURasterCOLDMonitor</code> accept aligned chunked cell
records. Keep each complete time series, mask and output record within a chunk; slice limits still
apply per cell. Harmonic regression defaults to storage-backed QR; the other reference slice caps remain.</p>
<p>Both time-series execution routes use the same cell topology: packed fields can accompany a
single-chunk vector when each field holds exactly <code>cellCount * entriesPerCell</code> entries. Once a
field has multiple chunks, every cell field must have the same number of chunks and the same
cell counts per chunk, with no split cell records. Shared date and parameter tables stay packed.
Calls using only packed fields retain their documented spare-capacity support.
HANTS and temporal resampling type their output views independently of the source view: a packed
source can feed matching one-chunk outputs, and a one-chunk source can feed packed outputs.</p>
<p>Writable logical ranges must be disjoint across fields and chunks. Co-bound writable ranges
must also have disjoint storage-aligned binding ranges. HANTS and temporal resampling can use
one pooled output buffer under these rules. A dispatch's read-only inputs and writable outputs
must use separate physical buffers, even for disjoint ranges. A physical buffer participating in
writes must use one imported handle; a buffer used only by read-only inputs may have multiple
imports. Pooling output fields requires an explicit per-dispatch access declaration in the
contributor; callers without one retain separate output buffers because a later dispatch may read
one output while writing another. HANTS and temporal resampling declare their accesses explicitly.</p>
<p>Contributors for stacks of raster time slices beyond regular composites: an irregular acquisition-date
axis, streaming accumulators for bounded chunks and declared total stream lengths, penalised and harmonic smoothers, gap filling onto a
regular grid, and climate indices. Import from <code>@luma-contributors/analysis/raster-analysis</code>. All are
<code>GPUCommandNodeProducer</code> classes. Every contributor is cell-major (<code>cell * sliceCount + slice</code>) and takes
<code>mask</code> per observation with zero rejecting a sample; non-finite values are missing. Each class
documents its per-frame and compile-time props in its source.</p>
<h2 id="irregular-date-axis">Irregular date axis</h2>
<p><code>GPURasterIrregularDateAxis</code> declares a stack's acquisition dates: one <code>uint32x2</code> Int64 <code>(low, high)</code> row
per slice, with a <a href="/luma-contributors/docs/api/gpu-spatial-analysis/temporal-context"><code>GPUTemporalContext</code></a> of encoding
<code>int64-words</code> and <code>{kind: 'irregular'}</code>, any unit and epoch. Dates must be strictly increasing.
Algorithms that fit trends or seasonality convert the dates to
<strong>centred fractional years</strong> in float32: years of 365.2425 days after the midpoint of the first and last
acquisition, so the trend column is O(1) and harmonics stay in <code>[-1, 1]</code>. Elapsed years come from the Int64
words directly, so nearby dates keep full float32 precision. <code>getGPURasterCentredFractionalYears</code> gives the
same axis on the CPU, for example to choose a regular output grid. It rounds the word difference
to float32, then multiplies by a pinned float32 reciprocal of the rounded ticks per year:
<code>f32(f32(wordDifference) * f32(1 / f32(ticksPerYear)))</code>. The shader uses that same reciprocal literal
and multiplication sequence. This avoids backend division-versus-reciprocal endpoint drift, including
a 419-day millisecond span whose endpoints are <code>±0.5735914707183838</code> years.</p>
<p><code>GPURasterTemporal</code>, <code>GPUChangeDetection</code> and <code>GPURasterSeasonalBreak</code> take this axis as <code>dateAxis</code>.
Omitted, slot behaviour and results are unchanged.</p>
<ul>
<li>
<p><code>GPURasterTemporal</code>: the Savitzky-Golay polynomial is fitted on real elapsed time over the same window of
neighbouring acquisitions. Composites do not depend on time.</p>
</li>
<li>
<p><code>GPUChangeDetection</code>: <code>senSlope</code> is per year of real elapsed time. Other outputs depend on order only.</p>
</li>
<li>
<p><code>GPURasterSeasonalBreak</code>: <code>period</code> is in fractional years, the slope is per year, and <code>missingPolicy: 'interpolate'</code> uses elapsed time. Dummy seasons are defined on regular slots and are rejected.</p>
</li>
<li>
<p><code>GPURasterRollingMean</code> uses elapsed ticks for window membership.</p>
</li>
<li>
<p><code>GPURasterStreamingAccumulator</code> and <code>GPURasterClimateAnomaly</code> resolve dates through a supplied
interval table.</p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/raster-eof-analysis">Raster EOF analysis and lagged correlation</a> uses elapsed-time
weights for covariance and projection, and signed tick offsets for lagged pairs.</p>
</li>
</ul>
<h2 id="gpurasterstreamingaccumulator"><code>GPURasterStreamingAccumulator</code></h2>
<p>For irregular acquisitions, supply <code>dateAxis</code> and <code>dateSlots</code> in place of per-slice <code>slotIndices</code>.
<code>GPURasterDateSlots.boundaries</code> is a strictly increasing <code>uint32x2</code> view in the same unit and epoch
as the acquisition dates. It has one more row than the <code>uint32</code> view <code>dateSlots.slotIndices</code>, up
to 1,048,576 intervals. A date in <code>[boundaries[i], boundaries[i + 1])</code> uses <code>slotIndices[i]</code>.
Repeated slot IDs can represent the same calendar phase in different years. Uncovered dates and
IDs outside <code>[0, slotCount)</code> are skipped. The caller supplies the dates, boundaries and slot IDs
and defines the calendar and time zone.</p>
<p>Accumulates counts, sums, squared deviations and extrema chunk by chunk.
Each dispatch consumes at most 256 slices (<code>MAXIMUM_RASTER_STREAM_CHUNK_SLICE_COUNT</code>); memory is
O(cells x calendar slots), with at most 366 slots (<code>MAXIMUM_RASTER_STREAM_SLOT_COUNT</code>). The caller
declares the total stream bound with <code>maximumStreamSliceCount</code> (default 16,777,216 slices) for fixed-point
headroom and must reset or start a new stream before exceeding it; this is not an unlimited-total guarantee. Slot indices assign a
calendar slot (for example a month) to each chunk slice.</p>
<p>Set <code>reset: true</code> on the first chunk, then <code>reset: false</code> on every continuing dispatch; leaving it true
clears prior state on every dispatch. <code>activeSliceCount</code> allows a short last chunk, but the cell-major
input pitch remains the compile-time <code>chunkSliceCount</code>: pad the last chunk or use a matching constructor.
Keep the magnitude and total-stream bounds (hence fixed-point exponents) unchanged until reset. Declare
<code>maximumValueMagnitude</code>: a sample above it is treated as missing. Sums and squared deviations are <strong>96-bit
fixed-point integers</strong> (three <code>uint32</code> words per slot, decoded with <code>getGPURasterFixedPointValues</code>), because
float32 compensated summation was optimized away by the shader compiler on the tested GPU (the low word stayed
zero). Fixed-point sums are exact to the declared unit, about <code>maximumValueMagnitude * 2^-70</code> at the default
stream length.</p>
<p>Squared deviations center in fixed-point units before float conversion and scale before multiplication.
The first valid observation contributes zero; <code>10000000</code> and <code>10000001</code> contribute a total of <code>0.5</code>
in either order, within one chunk or across two one-slice submissions. Moments keep three words per slot
in squared observation units. General moment updates still round to float32 precision before quantization.</p>
<p>Moment-unit selection retains the wide squared magnitude bound instead of narrowing it to float32.
For <code>[2^69, 2^70]</code> with <code>maximumStreamSliceCount: 2</code>, both producer plans select moment exponent <code>50</code>
and retain M2 <code>2^137</code>. Reset all retained state when adopting corrected units for an existing
large-magnitude stream; repack its parameters with a newly created plan rather than reinterpreting old words.</p>
<p>The three independent limits are <strong>256 slices per update</strong>, <strong>2^24 declared slices by default</strong>
(<code>DEFAULT_MAXIMUM_RASTER_STREAM_SLICE_COUNT</code>) for fixed-point headroom over the whole stream, and
<strong>4,294,967,295 (2^32−1) valid observations per cell/slot</strong> (<code>MAXIMUM_RASTER_STREAM_OBSERVATION_COUNT</code>).
<code>GPURasterStreamingAccumulator</code> saturates its count at that last limit and retains the prior statistics
when another valid observation arrives. Supply optional <code>state.status</code> (one <code>uint32</code> per cell/slot):
0 certifies no count overflow, and 1 records overflow, sticky until reset. Check every affected slot with
<code>decodeGPURasterStreamingAccumulatorStatus</code> and publish derived means/variances only when <code>complete</code> is
true. Counts alone cannot certify completeness. This certificate does not check cumulative declared
headroom: the caller must track total submitted slices and reset before exceeding its promise.
Count saturation and this certificate describe this producer, not calibration or climate-run counters.
Zero declared headroom is accepted only for <code>reset: true, activeSliceCount: 0</code>, an empty reset.</p>
<p>The Kepler <code>runRasterTimeSeries</code> wrapper accepts rolling <code>windowLength</code> from 1 to 128 slices and
optional <code>activeSliceCount</code> from 0 to the allocated <code>sliceCount</code>; short chunks preserve
<code>cell * sliceCount + slice</code> pitch and inactive outputs are NaN. Fractional or out-of-range active
counts reject, and magnitude limits apply to live observations only. Omitted <code>calibrationSliceCount</code>
is <code>min(12, sliceCount)</code>, while explicitly oversized counts reject. Its <code>zeroAtom</code> boolean controls
calibration and evaluation together. Wrapper defaults are gamma on and Fisk off. Streaming results expose raw <code>columns.streamingStatus</code> and
decoded <code>streamingCountStatus</code>, in cell-major slot order. These certify observation-count saturation
only, not moment arithmetic. The status read must contain exactly <code>cellCount * slotCount</code> words;
malformed lengths reject the result. Statistics for a slot with count loss are NaN, using the
submitted slot indices even if caller dates change during readback. Streaming standard deviation
uses sample normalization (<code>n - 1</code>); Fisk APP calibration uses population variance (<code>n</code>).</p>
<p>This complete two-cell example retains one immutable encoding plan for writes and readback. Each update
has one active slice in a physical width of two; values and masks both keep that width. It assumes a
WebGPU <code>Device</code> supplied by the application; all buffers and the graph are created here.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPURasterStreamingAccumulator,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  createGPURasterStreamingAccumulatorEncodingPlan,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPURasterStreamingAccumulatorParameterValues,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPURasterFixedPointValues,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  decodeGPURasterStreamingAccumulatorStatus</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">async</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> accumulateTwoUpdates</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> plan</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> createGPURasterStreamingAccumulatorEncodingPlan</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    maximumValueMagnitude: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">32</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, maximumStreamSliceCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1_000_000</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'values'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> mask</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'mask'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'parameters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> counts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'counts'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sums</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'sums'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">6</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> moments</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'moments'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">6</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> status</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterStreamingAccumulator</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    cellCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, chunkSliceCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    values: values.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), mask: mask.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    parameters: parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    state: {counts: counts.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), sums: sums.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      moments: moments.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), status: status.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph)}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> compiled</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">compileAsync</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> packet</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Float32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  try</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> updates</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">12</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">22</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">14</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">24</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    for</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">let</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> update </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; update </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">&#x3C;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> updates.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; update</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">++</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">      // Validate/pack before any GPU write. On rejection, packet keeps its last valid bytes;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">      // do not submit or advance the stream, and retry with corrected frame settings.</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">      getGPURasterStreamingAccumulatorParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(plan, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">        reset: update </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, activeSliceCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      }, packet);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(packet);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      values.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(updates[update]);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      mask.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">      const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> encoder</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> device.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createCommandEncoder</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      compiled.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">encode</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(encoder, {parameters: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">undefined</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      device.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">submit</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(encoder.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">finish</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">()); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// submit before overwriting queue-visible inputs</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">      const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> certificates</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> status.buffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">readAsync</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">      for</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">let</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> cell </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; cell </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; cell</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">++</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">        if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">decodeGPURasterStreamingAccumulatorStatus</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(certificates.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">subarray</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> *</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> cell, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> *</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> cell </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)).complete) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">          throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Partial statistics: reset before publishing derived values'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">        }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    }</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      sums: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPURasterFixedPointValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> sums.buffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">readAsync</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(), plan.sumUnitExponent),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      moments: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPURasterFixedPointValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> moments.buffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">readAsync</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(), plan.momentUnitExponent)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    }; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// sums [26, 46], squared-deviation sums [2, 2]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  } </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">finally</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    compiled.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">destroy</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    for</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> storage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [values, mask, parameters, counts, sums, moments, status]) storage.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">destroy</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>Analogous retained-state plans are
<code>createGPURasterClimateRunAccumulatorEncodingPlan({threshold, maximumIncrement, maximumStreamSliceCount}, chunkSliceCount)</code>
with <code>getGPURasterClimateRunAccumulatorParameterValues(plan, {reset, activeSliceCount})</code> and readback
<code>getGPURasterFixedPointValues(bytes, plan.degreeDayUnitExponent)</code>; and
<code>createGPURasterStandardizedIndexCalibrationEncodingPlan({location, maximumValueMagnitude, maximumStreamSliceCount}, chunkSliceCount)</code>
with <code>getGPURasterStandardizedIndexCalibrationParameterValues(plan, {reset, activeSliceCount})</code>.
Decode each calibration slot's three-word sums, logarithm sums and squared deviations using
<code>plan.sumUnitExponent</code>, <code>plan.logarithmUnitExponent</code> and <code>plan.momentUnitExponent</code>, respectively.
Changing magnitude, total-stream headroom, an encoding exponent, climate threshold/increment bound,
or calibration location requires a new plan and reset of all retained state. Changes to slot meaning,
mask policy, climate comparison condition, distribution or zero-atom policy likewise require a fresh model/reset rather than mixing
incompatible observations. Legacy settings signatures remain supported, with encoding settings fixed
until reset. Every packer validates the entire packet before writing a supplied target; preserve the
last valid GPU packet by packing first and skipping GPU writes/submission when validation rejects.</p>
<p>Supplied frame-packet targets need at least <code>GPU_RASTER_STREAMING_ACCUMULATOR_PARAMETER_LENGTH = 5</code>,
<code>GPU_RASTER_CLIMATE_RUN_ACCUMULATOR_PARAMETER_LENGTH = 4</code>,
<code>GPU_RASTER_STANDARDIZED_CALIBRATION_PARAMETER_LENGTH = 7</code>, or
<code>GPU_RASTER_STANDARDIZED_INDEX_PARAMETER_LENGTH = 2</code> float32 elements, respectively. Short targets
reject before any write; oversized subview tails and surrounding backing elements survive.</p>
<p>{/* parameters: GPURasterStreamingAccumulator generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterstreamingaccumulator-parameters"><code>GPURasterStreamingAccumulator</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterStreamingAccumulator</code>.</p>
<ul>
<li>Packer: <code>getGPURasterStreamingAccumulatorParameterValues(settings, chunkSliceCount)</code>, writes <code>GPU_RASTER_STREAMING_ACCUMULATOR_PARAMETER_LENGTH</code> (5) <code>float32</code> values.
<ul>
<li><code>chunkSliceCount</code> (<code>number</code>)</li>
</ul>
</li>
<li>Packer: <code>getGPURasterStreamingAccumulatorParameterValues(plan, frame)</code>, writes <code>GPU_RASTER_STREAMING_ACCUMULATOR_PARAMETER_LENGTH</code> (5) <code>float32</code> values.
<ul>
<li><code>frame</code> (<code>GPURasterStreamFrameSettings</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterStreamingAccumulatorParameterValues(settings, chunkSliceCount)</code> for <code>GPURasterStreamingAccumulatorSettings</code>:</p>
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
<td><code>reset</code></td>
<td><code>boolean</code></td>
<td>True on the first chunk of a stream, which clears the state first.</td>
</tr>
<tr>
<td><code>activeSliceCount</code> (optional)</td>
<td><code>number</code></td>
<td>Slices of this chunk that hold data; defaults to the whole chunk.</td>
</tr>
<tr>
<td><code>maximumValueMagnitude</code></td>
<td><code>number</code></td>
<td>Absolute sample bound in input value units, above which the streaming accumulator skips samples when building its state. It sets the fixed-point unit of the sums, about <code>maximumValueMagnitude * 2^-70</code> at the default stream length.</td>
</tr>
<tr>
<td><code>maximumStreamSliceCount</code> (optional)</td>
<td><code>number</code></td>
<td>Longest stream in slices, for the fixed-point headroom. Defaults to 2^24.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPURasterStreamingAccumulatorParameterValues(plan, frame)</code> for <code>Readonly&#x3C;{ kind: "raster-streaming-accumulator"; chunkSliceCount: number; maximumValueMagnitude: number; maximumStreamSliceCount: number; sumUnitExponent: number; momentUnitExponent: number; }></code>:</p>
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
<td><code>kind</code></td>
<td><code>'raster-streaming-accumulator'</code></td>
<td>Identifies the streaming accumulator encoding plan.</td>
</tr>
<tr>
<td><code>chunkSliceCount</code></td>
<td><code>number</code></td>
<td>Slices allocated per chunk, from 1 to 256.</td>
</tr>
<tr>
<td><code>maximumValueMagnitude</code></td>
<td><code>number</code></td>
<td>Absolute sample bound in input value units, above which the streaming accumulator skips samples when building its state.</td>
</tr>
<tr>
<td><code>maximumStreamSliceCount</code></td>
<td><code>number</code></td>
<td>Declared maximum number of slices in the stream, with zero reserved for an empty reset.</td>
</tr>
<tr>
<td><code>sumUnitExponent</code></td>
<td><code>number</code></td>
<td>Base-2 exponent of one fixed-point unit of the sample sum, in input value units.</td>
</tr>
<tr>
<td><code>momentUnitExponent</code></td>
<td><code>number</code></td>
<td>Base-2 exponent of one fixed-point unit of the sum of squared deviations, in squared input value units.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpurasterrollingmean"><code>GPURasterRollingMean</code></h2>
<p>Trailing rolling mean over a chunked stream, the aggregation SPI and SPEI apply before fitting. A missing
sample in the window makes that output missing, as xclim's <code>rolling(...).mean(skipna=False)</code>. Window state
lives in caller-owned buffers between chunks.</p>
<p><code>windowLength</code> accepts <strong>1–128 observations</strong>. On a short update, both <code>values</code> and the optional mask
retain the physical <code>chunkSliceCount</code> pitch, not <code>activeSliceCount</code>. For two cells, physical width 2,
active count 1 and <code>windowLength: 1</code>, write values <code>[12, 0, 22, 0]</code> with mask <code>[1, 0, 1, 0]</code>.
The active outputs at indices 0 and 2 are 12 and 22: both cells survive the one-sample window.
Indices 1 and 3 are padding, not samples of the second cell.</p>
<p>For regular windows, <code>regularAccumulation</code> defaults to <code>'float32'</code>, which sums in ring order.
Set <code>regularAccumulation: 'fixed-point'</code> to sum in signed 96-bit fixed point and round the
retained mean once to float32. This preserves every input bit when the nonzero exponent span is
at most 63, using the minimum normal exponent for subnormals. With wider spans each sample can
round by up to half the accumulator unit. The fixed-point mode adds a scale pass over the window
and uses integer division. Omit <code>regularAccumulation</code> when using <code>dateAxis</code>.</p>
<p>With <code>dateAxis</code>, <code>windowLength</code> is the ring capacity. The mean gives equal weight to observations
in <code>(time - windowDuration, time]</code>. Supply a caller-owned <code>timeRing</code> with two <code>uint32</code> words per
entry of <code>ring</code>. The low word is at <code>2 * (cell * windowLength + ringEntry)</code> and the high word follows.
Retain both rings and <code>seenCount</code> across submissions. Acquisition dates must increase across
active chunks until reset.</p>
<p>Pack the dated <code>uint32</code> controls with
<code>getGPURasterRollingMeanDateParameterValues({reset, activeSliceCount, windowDuration}, chunkSliceCount)</code>.
<code>windowDuration</code> is a bigint in <code>[1, 2^63 - 1]</code> in axis ticks. The four words hold reset, active
slice count, duration low word and duration high word. Change the controls between submissions
using the same view. A reset starts a new history. NaN indicates insufficient elapsed history or
ring capacity, invalid duration, a missing observation, saturated <code>seenCount</code>, or a nonzero
magnitude exponent span above 63. Subnormal values use exponent −126 for that check.</p>
<p>{/* parameters: GPURasterRollingMean generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterrollingmean-parameters"><code>GPURasterRollingMean</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterRollingMean</code>.</p>
<ul>
<li>Packer: <code>getGPURasterRollingMeanDateParameterValues(settings, chunkSliceCount)</code>, writes <code>GPU_RASTER_ROLLING_MEAN_DATE_PARAMETER_LENGTH</code> (4) <code>uint32</code> values.
<ul>
<li><code>chunkSliceCount</code> (<code>number</code>)</li>
</ul>
</li>
<li>Packer: <code>getGPURasterStreamingAccumulatorParameterValues(settings, chunkSliceCount)</code>, writes <code>GPU_RASTER_STREAMING_ACCUMULATOR_PARAMETER_LENGTH</code> (5) <code>float32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li><code>chunkSliceCount</code> (<code>number</code>)</li>
</ul>
</li>
<li>Packer: <code>getGPURasterStreamingAccumulatorParameterValues(plan, frame)</code>, writes <code>GPU_RASTER_STREAMING_ACCUMULATOR_PARAMETER_LENGTH</code> (5) <code>float32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
<li><code>frame</code> (<code>GPURasterStreamFrameSettings</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterRollingMeanDateParameterValues</code>:</p>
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
<td><code>reset</code></td>
<td><code>boolean</code></td>
<td>-</td>
</tr>
<tr>
<td><code>activeSliceCount</code> (optional)</td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>windowDuration</code></td>
<td><code>bigint</code></td>
<td>-</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPURasterStreamingAccumulatorParameterValues(settings, chunkSliceCount)</code> for <code>GPURasterStreamingAccumulatorSettings</code>:</p>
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
<td><code>reset</code></td>
<td><code>boolean</code></td>
<td>True on the first chunk of a stream, which clears the state first.</td>
</tr>
<tr>
<td><code>activeSliceCount</code> (optional)</td>
<td><code>number</code></td>
<td>Slices of this chunk that hold data; defaults to the whole chunk.</td>
</tr>
<tr>
<td><code>maximumValueMagnitude</code></td>
<td><code>number</code></td>
<td>Absolute sample bound in input value units, above which the streaming accumulator skips samples when building its state. It sets the fixed-point unit of the sums, about <code>maximumValueMagnitude * 2^-70</code> at the default stream length.</td>
</tr>
<tr>
<td><code>maximumStreamSliceCount</code> (optional)</td>
<td><code>number</code></td>
<td>Longest stream in slices, for the fixed-point headroom. Defaults to 2^24.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPURasterStreamingAccumulatorParameterValues(plan, frame)</code> for <code>Readonly&#x3C;{ kind: "raster-streaming-accumulator"; chunkSliceCount: number; maximumValueMagnitude: number; maximumStreamSliceCount: number; sumUnitExponent: number; momentUnitExponent: number; }></code>:</p>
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
<td><code>kind</code></td>
<td><code>'raster-streaming-accumulator'</code></td>
<td>Identifies the streaming accumulator encoding plan.</td>
</tr>
<tr>
<td><code>chunkSliceCount</code></td>
<td><code>number</code></td>
<td>Slices allocated per chunk, from 1 to 256.</td>
</tr>
<tr>
<td><code>maximumValueMagnitude</code></td>
<td><code>number</code></td>
<td>Absolute sample bound in input value units, above which the streaming accumulator skips samples when building its state.</td>
</tr>
<tr>
<td><code>maximumStreamSliceCount</code></td>
<td><code>number</code></td>
<td>Declared maximum number of slices in the stream, with zero reserved for an empty reset.</td>
</tr>
<tr>
<td><code>sumUnitExponent</code></td>
<td><code>number</code></td>
<td>Base-2 exponent of one fixed-point unit of the sample sum, in input value units.</td>
</tr>
<tr>
<td><code>momentUnitExponent</code></td>
<td><code>number</code></td>
<td>Base-2 exponent of one fixed-point unit of the sum of squared deviations, in squared input value units.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpurasterwhittakersmoother"><code>GPURasterWhittakerSmoother</code></h2>
<p>A supplied packer target must hold at least <code>GPU_RASTER_WHITTAKER_SMOOTHER_PARAMETER_LENGTH = 2</code>
float32 elements. Short targets throw before any write. Oversized targets, including nonzero-offset
subviews, keep every tail element after the two-word record and every surrounding backing element.</p>
<p>Weighted Whittaker smoother per cell: minimises <code>sum w (y - z)^2 + lambda |D z|^2</code> by a banded Givens QR of
<code>[sqrt(W); sqrt(lambda) D]</code> on the values minus their per-cell mean (added back afterwards; the smoother is
exact on constants), with zero weight on missing observations so gaps are filled. <code>D</code> is the order <code>d</code> difference (1 to 3). With
<code>dateAxis</code> it is the divided difference on acquisition dates, scaled by the mean spacing, so a regular axis
reduces to ordinary differences and <code>lambda</code> keeps its usual meaning. <code>lambda</code> is limited to <code>1e7</code>.</p>
<p>Fixed robust reweighting passes: Tukey <code>bisquare</code> on the residual over 6 MAD, or <code>upper-envelope</code> for
cloud-depressed series. Reference: the phenofit <code>smooth_wWHIT</code> definition (Eilers 2003, divided differences);
R is not installed, so the fixtures use a binary64 SciPy <code>solve_banded</code> implementation of the same algorithm
(<code>test/oracles/rts02-whittaker-hants-scipy.py</code>). phenofit itself remains a pending oracle.</p>
<p>float32 limits: the result agrees with a binary64 solve to about one float32 step of the published value
for every difference order and every <code>lambda</code> up to the cap of <code>1e7</code> (256 slices, series at 0.5, 300 and
3000 with one gap in five), and to within <code>2e-5</code> on the irregular fixture series. The error does not grow
with the offset of the data (kelvin, scaled reflectance). Status 2 means the triangular factor has a zero
or non-finite diagonal or the solution is not finite, for example <code>lambda = 0</code> with a gap; it is not raised
for a system that is only badly conditioned. Very sparse support is solved, with status 0: 2, 3 or 5 valid
observations out of 256 slices, at either end, in the middle or spread out, agree with an exact rational
solve (<code>test/oracles/rts02-whittaker-sparse-exact.py</code>) for <code>lambda</code> from 1 to <code>1e7</code>. There, orders 2 and 3
continue the curve as a line or a parabola across the gap and the float32 error grows with the gap: over
250 slices beyond 3 or 5 adjacent observations it stays within <code>6e-4</code> (order 2) and <code>1.3e-2</code> (order 3) of
the spread of the curve, and within one float32 step of the values for order 1 or for observations spread
over the series (order 3 spread: <code>1e-3</code> of the spread).</p>
<p>{/* parameters: GPURasterWhittakerSmoother generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterwhittakersmoother-parameters"><code>GPURasterWhittakerSmoother</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterWhittakerSmoother</code>.</p>
<ul>
<li>Packer: <code>getGPURasterWhittakerSmootherParameterValues(settings)</code>, writes <code>GPU_RASTER_WHITTAKER_SMOOTHER_PARAMETER_LENGTH</code> (2) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterWhittakerSmootherParameterValues</code>:</p>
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
<td><code>smoothingParameter</code></td>
<td><code>number</code></td>
<td>Penalty weight lambda of the Whittaker smoother; larger is smoother.</td>
</tr>
<tr>
<td><code>minimumWeight</code> (optional)</td>
<td><code>number</code></td>
<td>Robust-weight floor, so a point is never removed outright. Defaults to <code>0.01</code>.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpurasterhants"><code>GPURasterHANTS</code></h2>
<p>A supplied packer target must hold at least <code>GPU_RASTER_HANTS_PARAMETER_LENGTH = 3</code> float32 elements.
Short targets throw before any write; oversized subview tails and surrounding backing elements survive.</p>
<p>Harmonic ANalysis of Time Series (Roerink, Menenti and Verhoef 2000; GRASS <code>r.hants</code>): a least-squares
harmonic fit (<code>getRasterLeastSquaresWGSL</code>) with a bounded reject-and-refit loop that drops the worst
observation beyond the fit-error tolerance on the chosen side. A cell out of rejection passes publishes its
latest fit and reports status 8 (<code>converged = 0</code>). <code>2 * harmonicCount + 1 + degreeOfOverdetermination</code>
observations are always kept. Coefficients are centred on the axis midpoint. The GRASS module is a definition
reference only; the fixture is a binary64 NumPy implementation, and GRASS itself remains a pending oracle.</p>
<p>Working memory is checked at construction: 256 slices allow two harmonics; 128 slices allow six.</p>
<p>The harmonic count, slice count, and view bindings are fixed at construction for both packed and chunked inputs. To change the number of coefficient columns, create a new contributor with a matching output view.</p>
<p>{/* parameters: GPURasterHANTS generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterhants-parameters"><code>GPURasterHANTS</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterHANTS</code>.</p>
<ul>
<li>Packer: <code>getGPURasterHANTSParameterValues(settings)</code>, writes <code>GPU_RASTER_HANTS_PARAMETER_LENGTH</code> (3) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterHANTSParameterValues</code>:</p>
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
<td><code>period</code></td>
<td><code>number</code></td>
<td>Base period of the harmonics, in fractional years with a date axis, otherwise in slices.</td>
</tr>
<tr>
<td><code>fitErrorTolerance</code></td>
<td><code>number</code></td>
<td>Fit-error tolerance: observations further than this from the curve are rejected.</td>
</tr>
<tr>
<td><code>degreeOfOverdetermination</code> (optional)</td>
<td><code>number</code></td>
<td>Observations kept above the <code>2 * harmonicCount + 1</code> minimum; defaults to 1.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpurastertemporalresample"><code>GPURasterTemporalResample</code></h2>
<p>Fills a regular time grid (<code>gridStart</code>, <code>gridStep</code> in centred fractional years, up to 4096 points) by linear
interpolation between bracketing valid observations. Grid points outside the observed range get status 1;
points inside a gap larger than <code>maximumGap</code> get status 2. An exact match to a retained observation
keeps that observation with status 0 even when an adjacent gap exceeds <code>maximumGap</code>.
For an endpoint-inclusive grid, set optional compile-time <code>gridEnd</code> to the final centred coordinate
from <code>getGPURasterCentredFractionalYears</code>. It replaces the final step-derived coordinate, avoiding
float32 step-rounding overshoot; it must not precede the previous grid point. Kepler supplies the
final input date this way for its default 24-point grid. Without <code>gridEnd</code>, every coordinate remains
<code>gridStart + point * gridStep</code>, including the last.
The source route accepts 2–256 acquisitions per cell (<code>MAXIMUM_RESAMPLE_SLICE_COUNT</code>), and the
output route accepts 1–4096 target points per cell (<code>MAXIMUM_RESAMPLE_GRID_COUNT</code>). Fractional-year
coordinates are float32: distinct acquisitions can round to the same coordinate, so that route cannot
preserve exact acquisition identity. Interpolation uses those same rounded coordinates in both the
numerator and denominator, guards nonpositive spans and clamps its fraction to <code>[0,1]</code>. <code>maximumGap</code>
always uses elapsed years converted from the exact Int64 difference.</p>
<p>For exact identity, pass optional <code>targetTimes</code>: one packed <code>uint32x2</code> Int64 <code>(low, high)</code> row per
output point, strictly increasing in the acquisition axis's unit and epoch. It overrides the fractional
grid and cannot be combined with <code>gridEnd</code>. Word comparisons select exact hits and brackets; only
elapsed numerator/denominator differences are converted to float32 for interpolation. The three-word
<code>parameters</code> view remains required; its <code>maximumGap</code> still applies, while <code>gridStart</code>/<code>gridStep</code> are ignored.</p>
<p>Nothing is extrapolated. A Whittaker or HANTS output
is finite in its gaps, so it feeds this node directly, which then feeds regular-time operations.</p>
<p>{/* parameters: GPURasterTemporalResample generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurastertemporalresample-parameters"><code>GPURasterTemporalResample</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterTemporalResample</code>.</p>
<ul>
<li>Packer: <code>getGPURasterTemporalResampleParameterValues(settings)</code>, writes <code>GPU_RASTER_TEMPORAL_RESAMPLE_PARAMETER_LENGTH</code> (3) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterTemporalResampleParameterValues</code>:</p>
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
<td><code>gridStart</code></td>
<td><code>number</code></td>
<td>First regular grid coordinate in the source date axis's centred fractional years.</td>
</tr>
<tr>
<td><code>gridStep</code></td>
<td><code>number</code></td>
<td>Nonnegative interval between regular grid coordinates, in fractional years.</td>
</tr>
<tr>
<td><code>maximumGap</code> (optional)</td>
<td><code>number</code></td>
<td>Largest allowed span between the bracketing observations; defaults to no limit.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="compositing-and-phenology">Compositing and phenology</h2>
<p>Per-cell compositing across the slices of a stack, and phenology metrics on a smoothed curve. The multivariate
contributors use the layout <code>(cell * sliceCount + slice) * bandCount + band</code> and treat an observation with any
non-finite band as missing as a whole; <code>mask</code> is per observation (<code>cell * sliceCount + slice</code>) and zero
rejects it. A cell without a valid observation publishes NaN and <code>0xffffffff</code> as its slice.</p>
<p>Reference: hdmedians (Apache-2.0) defines <code>nanmedoid</code> and the geometric median. hdmedians is not installed
here, so the fixture <code>test/oracles/fixtures/rts05-compositing-numpy.json</code> comes from binary64 NumPy
implementations of those definitions (<code>test/oracles/rts05-compositing-numpy.py</code>); the geometric median is
also checked against the true minimiser found by SciPy. TIMESAT parity and double-logistic fits are out of
scope: the latter are ill-conditioned in float32.</p>
<h3 id="preparing-acquisition-planes">Preparing acquisition planes</h3>
<p><code>prepareRasterStackInput</code> copies host arrays into the composite layout and returns <code>values</code>, optional
<code>mask</code>, <code>cellCount</code>, <code>sliceCount</code> and <code>bandCount</code>. Pass <code>sourceLayout: 'acquisition-major'</code> for one
row-major cells-times-bands plane per acquisition, or <code>'cell-major'</code> for one slices-times-bands history
per cell. Bands are innermost in both layouts. All acquisitions must already share the grid, band order,
calibration and chronological order; packing does not resample or calibrate them. If a mask is supplied,
<code>maskLayout</code> is required independently: one uint32 per cell/acquisition, zero rejects it.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {prepareRasterStackInput} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> prepared</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> prepareRasterStackInput</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  grid: {width: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, height: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, affine: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], pixelInterpretation: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'area'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  bandCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  sourceLayout: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'acquisition-major'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  slices: [Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">100</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">20</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">200</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">30</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  maskLayout: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'acquisition-major'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  mask: [Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// prepared.values = [0,100,200, 10,20,30]; the per-cell medoids are [100,20].</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Upload prepared.values/mask and pass prepared's counts to either composite constructor.</span></span></code></pre>
<p>For resident single-band data, use <code>GPUCubeLayoutTranspose</code> from
<code>@luma-contributors/analysis/dataframe-analysis</code>: <code>from: 'period-major'</code>, <code>periodCount: sliceCount</code>,
<code>cellCount</code>, <code>values: acquisitionMajorValues</code>, <code>output: cellMajorValues</code>. Transpose a uint32 QA mask
the same way. For multiband resident data, transpose each band's scalar cube separately before
interleaving bands in the composite layout.</p>
<h3 id="from-acquisition-ndvi-to-a-temporal-mean">From acquisition NDVI to a temporal mean</h3>
<p>On buffer bands, import <code>GPURasterNDVI</code> from <code>@luma.gl/graph/gpu-raster</code> and schedule each acquisition
with a distinct ID for every acquisition (where <code>slice</code> is its acquisition index):</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterNDVI} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-raster'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> ndviProps</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterNDVI>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> slice</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterNDVI</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">ndviProps, id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`ndvi-\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">slice</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">addToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph);</span></span></code></pre>
<p>Store each date's row-major output in its own
<code>cellCount</code> prefix of a period-major buffer, at element offset <code>slice * cellCount</code>. Store externally
supplied QA or per-date validity in the same observation layout; a nonzero mask accepts the sample.
Transpose values and mask into cell-major views before reducing:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCubeLayoutTranspose} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterTemporal, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterTemporalProps}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> TemporalProps</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterTemporalProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> cellCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> TemporalProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'cellCount'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sliceCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> TemporalProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'sliceCount'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> dateMajorNDVI</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> TemporalProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'values'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> dateMajorQA</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">TemporalProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'mask'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> cellMajorNDVI</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> TemporalProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'values'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> cellMajorQA</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">TemporalProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'mask'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> meanNDVI</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> TemporalProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'values'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> validCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> TemporalProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'validCount'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> chosenSlice</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> TemporalProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'chosenSlice'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> status</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> TemporalProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// dateMajorNDVI and dateMajorQA hold consecutive acquisition planes; destination views have</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// cellCount * sliceCount scalar elements. GraphDataView offsets use bytes (element offset * 4).</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCubeLayoutTranspose</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'ndvi-values-to-cell-major'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values: dateMajorNDVI, from: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'period-major'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, cellCount, periodCount: sliceCount,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: cellMajorNDVI</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCubeLayoutTranspose</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'ndvi-qa-to-cell-major'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values: dateMajorQA, from: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'period-major'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, cellCount, periodCount: sliceCount,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: cellMajorQA</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterTemporal</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  cellCount, sliceCount, values: cellMajorNDVI, mask: cellMajorQA, operation: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'mean'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {values: meanNDVI, validCount, chosenSlice, status}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Date planes [0,.2] and [.6,1] become [0,.6,.2,1], yielding means [.3,.6].</span></span></code></pre>
<p>For texture inputs, use the buffer/texture-capable local normalized-difference route described in
<a href="/luma-contributors/docs/api/gpu-raster/spectral-indices">spectral indices</a>, or gather a published texture band into a buffer before the
NDVI step. Keep masks in the same named observation layout throughout.</p>
<h3 id="gpurastermedoidcomposite"><code>GPURasterMedoidComposite</code></h3>
<p>The valid observation with the smallest sum of Euclidean distances (over all bands) to the other valid
observations. The result is a real acquisition, so <code>output.sliceIndex</code> is the provenance of every band. Ties go
to the earliest slice. Work is <code>O(slices^2 * bands)</code> per cell on one invocation, so <code>sliceCount</code> is limited to 64
and <code>bandCount</code> to 16. Float32 distance sums that differ by less than rounding can pick a different slice than
binary64 when two or more bands vary. Multiband distances are compared after a common power-of-two
scaling chosen from inter-observation differences per cell, so
finite spectra at scales such as <code>1e-25</code> and <code>1e20</code> do not lose their ordering through squared-distance
underflow or overflow. Constant bands contribute zero distance, even with a large absolute value
such as <code>1e24</code>, and cannot change provenance. With at most one varying band, both CPU and GPU
select the earliest observation in its closed median interval,
including even sample counts and a permuted acquisition order.</p>
<h3 id="gpurastergeometricmediancomposite"><code>GPURasterGeometricMedianComposite</code></h3>
<p>The point minimising the sum of Euclidean distances to the valid observations over all bands together (Roberts,
Mueller and McIntyre 2017). Bands are fitted jointly and the result is a synthetic spectrum. Compute
NDVI from that spectrum when you want the index of the composite. To obtain the temporal median of
acquisition-level NDVI, compute NDVI per valid acquisition, then take that scalar's temporal median.
These are different scientific quantities; NDVI does not commute with joint fitting. With band order
<code>[nearInfrared, red]</code> and <code>NDVI = (nearInfrared - red) / (nearInfrared + red)</code>:</p>
<ul>
<li><code>[[1,1],[3,1],[1,2]]</code> gives composite NDVI approximately <code>-0.0195127</code>, while the acquisition NDVIs
<code>[0,0.5,-1/3]</code> have median <code>0</code>.</li>
<li><code>[[0.5,0.25],[1,0.25],[0.5,0.75]]</code> gives composite NDVI approximately <code>0.2600577</code>, while
<code>[1/3,0.6,-0.2]</code> have median <code>0.3333333</code>.</li>
</ul>
<p>A singleton is copied exactly with <code>lastStep = 0</code>; identical nonzero observations stay unchanged.
Updates accumulate weighted displacements from the current estimate to avoid rounding an absolute
weighted coordinate. With at least two valid observations it runs Weiszfeld's recursion from the mean
for exactly <code>iterationCount</code> iterations (at most 64), on at most 256 slices and 16 bands per cell,
with each distance floored at
<code>distanceEpsilon</code>. The GPU accumulates the initial mean in power-of-two units for bands with
extreme magnitudes. It scales extreme distances and step displacements before computing their
Euclidean lengths and rescales the weights together if their sum risks overflowing. <code>output.lastStep</code>
is the length of the last step, the convergence indicator to read when the observations are few or
skewed. The fixture cells agree with binary64 to within <code>2e-5</code> and sit within <code>1e-5</code>
relative of the SciPy minimum after 32 iterations.</p>
<p>Call <code>getGPURasterGeometricMedianCompositeOutputLayout({cellCount, bandCount, lastStep})</code> before
allocating outputs. It returns scalar formats and element counts without allocating storage.
<code>lastStep</code> defaults to false: its descriptor is absent unless requested. The contributor's
validation, <code>GPURasterGeometricMedianCompositeOperation</code>, the CPU operation's graph outputs and
the pure CPU result's allocation all use this layout. The pure CPU function always returns
<code>lastStep</code>; the operation publishes it only when <code>output.lastStep</code> names a graph value.</p>
<p>{/* geometric-median-output-layout:start */}</p>
<table>
<thead>
<tr>
<th>Output field</th>
<th>Scalar format</th>
<th>Element count</th>
<th>Condition and meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>composite</code></td>
<td><code>float32</code></td>
<td><code>cellCount * bandCount</code></td>
<td>Always: <code>cell * bandCount + band</code>; NaN when the cell has no valid observation.</td>
</tr>
<tr>
<td><code>status</code></td>
<td><code>uint32</code></td>
<td><code>cellCount</code></td>
<td>Always: per-cell code 0 for a composite, 1 for no valid observation.</td>
</tr>
<tr>
<td><code>lastStep</code></td>
<td><code>float32</code></td>
<td><code>cellCount</code></td>
<td>When <code>lastStep: true</code>: final step length per cell; NaN when there is no valid observation.</td>
</tr>
</tbody>
</table>
<p>{/* geometric-median-output-layout:end */}</p>
<p>The table is checked against the public layout in the node tests. Counts and the
<code>cellCount * bandCount</code> product must be positive integers no greater than 4,294,967,295.
The layout covers both execution forms; GPU execution additionally limits each cell to 256 slices,
16 bands and 64 iterations. The CPU twin retains the iteration budget and uint32 indexing limits,
and allows larger slice, band and iteration counts. The GPU operation uses exact-sized packed
graph values; a direct contributor also accepts packed output views with spare capacity and
nonzero byte offsets, writing only the used prefix. Chunked cell fields must follow the shared
time-series topology rules above. Output formats must match the table, including <code>uint32</code> status.</p>
<p>For example, two cells with three bands need six <code>float32</code> composite entries and two <code>uint32</code>
status entries. Requesting <code>lastStep: true</code> adds two <code>float32</code> entries. Input masks and output
buffers remain caller-owned.</p>
<p>{/* parameters: GPURasterGeometricMedianComposite generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpurastergeometricmediancomposite-parameters"><code>GPURasterGeometricMedianComposite</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterGeometricMedianComposite</code>.</p>
<ul>
<li>Packer: <code>getGPURasterGeometricMedianCompositeParameterValues(settings?)</code>, writes <code>GPU_RASTER_GEOMETRIC_MEDIAN_COMPOSITE_PARAMETER_LENGTH</code> (1) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterGeometricMedianCompositeParameterValues</code>:</p>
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
<td><code>distanceEpsilon</code> (optional)</td>
<td><code>number</code></td>
<td>Smallest distance used as a Weiszfeld weight denominator, in value units: an estimate that lands on an observation stays there instead of dividing by zero. Defaults to <code>1e-5</code>.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpurasterbestavailablepixel"><code>GPURasterBestAvailablePixel</code></h3>
<p>Best-available-pixel scoring (Griffiths et al. 2013): <code>score = wDay * exp(-0.5 (dDay / sigma)^2) + wYear * max(0, 1 - |year - targetYear| / maximumYearDistance) + wCloud * clamp((cloudDistance - minimum) / (maximum - minimum), 0, 1)</code>, with <code>dDay</code> the circular distance in days to the target day of year. The cell takes
the highest score, the earliest slice on ties, and optionally its band values. Per-slice day of year and year come
in <code>sliceAttributes</code>. <code>cloudDistance</code> is per observation, in pixels to the nearest cloud or shadow of its slice:
run <code>GPUDistanceField</code> on each slice's cloud mask and pass the result (positive infinity means no cloud in
reach; without the view the cloud score is zero).</p>
<p>Cloud-distance limits are in pixels and must satisfy <code>maximumCloudDistance > minimumCloudDistance</code>
both as requested and after float32 encoding. For example <code>[10, 10.0000001]</code> is rejected because both
encode as <code>10</code>; a rejected pack leaves the destination unchanged.</p>
<p>{/* parameters: GPURasterBestAvailablePixel generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpurasterbestavailablepixel-parameters"><code>GPURasterBestAvailablePixel</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterBestAvailablePixel</code>.</p>
<ul>
<li>Packer: <code>getGPURasterBestAvailablePixelParameterValues(settings)</code>, writes <code>GPU_RASTER_BEST_AVAILABLE_PIXEL_PARAMETER_LENGTH</code> (9) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterBestAvailablePixelParameterValues</code>:</p>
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
<td><code>targetDayOfYear</code></td>
<td><code>number</code></td>
<td>Target day of year in <code>[0, 366]</code>.</td>
</tr>
<tr>
<td><code>dayOfYearSigma</code></td>
<td><code>number</code></td>
<td>Standard deviation of the Gaussian day-of-year score, in days.</td>
</tr>
<tr>
<td><code>dayOfYearWeight</code></td>
<td><code>number</code></td>
<td>Weight of the day-of-year score; Griffiths et al. 2013 example <code>0.5</code>.</td>
</tr>
<tr>
<td><code>targetYear</code></td>
<td><code>number</code></td>
<td>Target year in the unit of the <code>sliceAttributes</code> year column.</td>
</tr>
<tr>
<td><code>maximumYearDistance</code></td>
<td><code>number</code></td>
<td>Year distance at which the linear year score reaches zero.</td>
</tr>
<tr>
<td><code>yearWeight</code></td>
<td><code>number</code></td>
<td>Weight of the year score; example <code>0.2</code>.</td>
</tr>
<tr>
<td><code>minimumCloudDistance</code></td>
<td><code>number</code></td>
<td>Cloud distance at or below which the cloud score is zero (pixels), example <code>10</code>.</td>
</tr>
<tr>
<td><code>maximumCloudDistance</code></td>
<td><code>number</code></td>
<td>Cloud distance at or above which the cloud score is one (pixels), example <code>100</code>.</td>
</tr>
<tr>
<td><code>cloudWeight</code></td>
<td><code>number</code></td>
<td>Weight of the cloud-distance score; example <code>0.3</code>.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpurasterphenologymetrics"><code>GPURasterPhenologyMetrics</code></h3>
<p>Up to two seasons per cell on 2–256 slices, from amplitude thresholds on the smoothed curve, for example <code>output.smoothed</code> of
<code>GPURasterWhittakerSmoother</code> (same <code>cell * sliceCount + slice</code> layout; pass the same <code>dateAxis</code> and times are
centred fractional years, otherwise slice indices). Base is the curve minimum and amplitude the maximum minus the
minimum. A season starts where the curve last falls below <code>startFraction</code> of the amplitude before its peak and ends
where it first falls below <code>endFraction</code> after it, both by linear interpolation (the Copernicus MR-VPP
definitions use 0.25 and 0.15). The first season is the highest sample; the second is the highest sample outside
the first season's span that reaches <code>secondSeasonMinimumFraction</code>. Seasons are ordered by peak time. A crossing
that is not found cuts the season at the series end or at the other season and sets a bit of
<code>GPU_RASTER_PHENOLOGY_FLAG</code>. <code>output.metrics</code> holds the ten fields of <code>GPU_RASTER_PHENOLOGY_METRIC</code> per season:
start, end, peak time, length, peak value, base value, amplitude, left and right slope, and the integral between
the curve and the base from start to end. Cell status is 1 for a non-finite curve and 2 for an amplitude below
<code>minimumAmplitude</code>. Start/end thresholds and the second-season threshold are fractions (0–1);
<code>minimumAmplitude</code> has the curve's value unit. When omitted, <code>secondSeasonMinimumFraction</code> is the
larger encoded start/end fraction, so ordinary decimal fractions such as start <code>0.7</code>, end <code>0.2</code> work
without rounding-dependent rejection. Explicit thresholds must respect the requested and encoded order.</p>
<p>{/* parameters: GPURasterPhenologyMetrics generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpurasterphenologymetrics-parameters"><code>GPURasterPhenologyMetrics</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterPhenologyMetrics</code>.</p>
<ul>
<li>Packer: <code>getGPURasterPhenologyMetricsParameterValues(settings)</code>, writes <code>GPU_RASTER_PHENOLOGY_METRICS_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterPhenologyMetricsParameterValues</code>:</p>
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
<td><code>startFraction</code></td>
<td><code>number</code></td>
<td>Fraction of the curve amplitude above the base where a season starts, in <code>(0, 1)</code>; MR-VPP uses <code>0.25</code>.</td>
</tr>
<tr>
<td><code>endFraction</code></td>
<td><code>number</code></td>
<td>Fraction of the curve amplitude above the base where a season ends, in <code>(0, 1)</code>; MR-VPP uses <code>0.15</code>.</td>
</tr>
<tr>
<td><code>minimumAmplitude</code></td>
<td><code>number</code></td>
<td>Cells whose amplitude (maximum minus minimum) is below this get status 2 and no season.</td>
</tr>
<tr>
<td><code>secondSeasonMinimumFraction</code> (optional)</td>
<td><code>number</code></td>
<td>A second season needs a peak at least this fraction of the amplitude above the base. It must be at least both start and end fractions, so the shoulders of the first season are not a second one. Defaults to the larger of the two.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="spi-and-spei">SPI and SPEI</h2>
<p><code>GPURasterStandardizedIndex</code> application evaluates up to 16,777,216 (2^24) slices per cell/chunk
(<code>MAXIMUM_STANDARDIZED_INDEX_CHUNK_SLICE_COUNT</code>), subject to device bindings. Calibration independently
accepts at most 256 slices per update (<code>MAXIMUM_RASTER_STREAM_CHUNK_SLICE_COUNT</code>); its declared total
headroom defaults to 2^24 slices and must cover the whole calibration stream. Cell records and aligned outputs
accept chunked input without changing the fitted calendar-slot model.</p>
<p><code>GPURasterStandardizedIndexCalibration</code> streams calibration chunks (for example 30 years of months) into
per-slot statistics and writes a fit per calendar slot. Positive location-adjusted values enter the
continuous fit; other finite observations are counted but excluded, subject to the magnitude bound.
With <code>zeroAtom: true</code>, original zeros instead enter the atom count and never the continuous fit. <code>GPURasterStandardizedIndex</code> then evaluates any chunk against that fit. Pass the rolling
mean output for aggregations such as SPI-3. Both match xclim's <code>method='APP'</code> (Thom's gamma estimator for
<code>gamma</code> with <code>floc</code>, the method-of-moments estimator for <code>fisk</code> with <code>floc</code>) and xclim's defaults for zero
atom handling (<code>prob_zero_interpolation='upper'</code>, <code>plotting_position_zero='ecdf'</code>) when enabled.
<code>location</code> is the fixed <code>floc</code> used for water-balance series that may be negative.</p>
<p>Set the construction option <code>zeroAtom</code> consistently on calibration and application; the library default
is <strong>false</strong>. Parameter packers cannot enable the atom. The atom is always at <strong>original zero</strong>, independently
of the continuous distribution's <code>location</code>: both +0 and -0 take its jump. If <code>q</code> is the fitted zero
probability and <code>G(x)</code> the location-shifted continuous CDF, the mixture CDF is <code>(1-q)G(x)</code> for <code>x &#x3C; 0</code>
and <code>(1-q)G(x) + q</code> for <code>x >= 0</code>. Its survival probability is <code>(1-q)(1-G(x)) + q</code> below zero and
<code>(1-q)(1-G(x))</code> at/above zero; the implementation evaluates a small continuous tail directly.</p>
<p>Reference: xclim 1.0.0, Apache-2.0, run for <code>test/oracles/fixtures/rts06-climate-indices-xclim.json</code> (numba and
dask imports stubbed; see the fixture). SPI-1, SPI-3 and SPEI agree with xclim to within 0.01 over 420 months in
float32.</p>
<p>float32 limits and what the code does about them:</p>
<ul>
<li><strong>APP, not iterative ML.</strong> Newton iterations on the shape are noisy in float32; APP is closed form. Only
sums over the slot enter it.</li>
<li><strong>Fit sums use fixed-point storage.</strong> The gamma estimator is driven by <code>ln(mean) - mean(ln x)</code>, a
difference of nearly equal numbers. Sums of <code>x</code>, <code>ln x</code> and squared deviations use 96-bit integers.
Squared-deviation updates center in integer units before float conversion and scale before multiplication;
the first observation contributes zero. Updates still round to float32 precision before quantization,
and fit evaluation retains float32 limits. Calibration's squared deviations occupy words 6–8 of each
nine-word slot, in squared units of the positive, location-adjusted observation.
Calibration retains low bits of <code>value - location</code> in both the sum and moment update: shifting
<code>[16, 16 + 2^-19]</code> by location <code>-64</code> preserves M2 <code>2^-39</code>. Fisk fitting uses a dimensionless
standard-deviation-to-mean ratio, avoiding overflow from cubing a large mean or decoding a whole
large moment. These arithmetic corrections preserve existing state units; reset/replay an older
calibration to recover observations whose low bits or moments were already discarded.</li>
<li><strong>Tails are computed directly.</strong> The gamma CDF and quantile near 1 cannot be represented as <code>1 - p</code> in
float32, so whichever tail is small is computed directly (series below, continued fraction above) and the
quantile is taken of that tail. Bounded gamma evaluation must converge: exhausting its evaluation
budget produces NaN with status 3 (<code>iterationLimitReached</code>), never an unfinished approximation marked usable.</li>
<li><strong>Clipped to <code>+-8.21</code></strong>, xclim's bound. Tails flush to zero near <code>1e-38</code> in float32, well beyond that.</li>
<li><strong>The fit needs at least two positive values per slot</strong>; a slot without a usable fit marks each active, finite, unmasked observation NaN
with status 2 (<code>calibrationUnavailable</code>), distinct from evaluation exhaustion. Invalid or masked
observations are checked first and return NaN with status 1 (<code>invalidInput</code>), even in an unusable slot.</li>
</ul>
<p>Check each observation's status before publishing its index: code 0 is usable, 1 is invalid input,
2 is unusable calibration, and 3 is bounded-evaluation exhaustion. The decoder returns named fields:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {decodeGPURasterStandardizedIndexStatus} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// A bounded byte view may start inside a larger GPU readback. Include the COMPLETE uint32 word.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> allocation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">99</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">88</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> oneStatus</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint8Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(allocation.buffer, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> status</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> decodeGPURasterStandardizedIndexStatus</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(oneStatus);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// {complete: false, invalidInput: false, calibrationUnavailable: false, iterationLimitReached: true}</span></span></code></pre>
<p>The decoder accepts <code>Uint32Array</code>, bounded <code>Uint8Array</code> or <code>ArrayBuffer</code> readbacks. Byte offset and
length are respected; a partial uint32 word (for example three bytes) or a missing status word rejects.
Similarly, <code>getGPURasterFixedPointValues</code> requires complete uint32 elements AND complete three-word
96-bit values, including when reading calibration words 6–8 as a bounded 12-byte view.</p>
<p>{/* parameters: GPURasterStandardizedIndex generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterstandardizedindex-parameters"><code>GPURasterStandardizedIndex</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterStandardizedIndex</code>.</p>
<ul>
<li>Packer: <code>getGPURasterStandardizedIndexParameterValues(settings, chunkSliceCount)</code>, writes <code>GPU_RASTER_STANDARDIZED_INDEX_PARAMETER_LENGTH</code> (2) <code>float32</code> values.
<ul>
<li><code>chunkSliceCount</code> (<code>number</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterStandardizedIndexParameterValues</code>:</p>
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
<td><code>activeSliceCount</code> (optional)</td>
<td><code>number</code></td>
<td>Number of leading slices to evaluate, defaulting to the full chunk.</td>
</tr>
<tr>
<td><code>location</code> (optional)</td>
<td><code>number</code></td>
<td>Fixed distribution location in input value units, defaulting to zero and matching calibration.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<p>{/* parameters: GPURasterStandardizedIndexCalibration generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterstandardizedindexcalibration-parameters"><code>GPURasterStandardizedIndexCalibration</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterStandardizedIndexCalibration</code>.</p>
<ul>
<li>Packer: <code>getGPURasterStandardizedIndexCalibrationParameterValues(settings, chunkSliceCount)</code>, writes <code>GPU_RASTER_STANDARDIZED_CALIBRATION_PARAMETER_LENGTH</code> (7) <code>float32</code> values.
<ul>
<li><code>chunkSliceCount</code> (<code>number</code>)</li>
</ul>
</li>
<li>Packer: <code>getGPURasterStandardizedIndexCalibrationParameterValues(plan, frame)</code>, writes <code>GPU_RASTER_STANDARDIZED_CALIBRATION_PARAMETER_LENGTH</code> (7) <code>float32</code> values.
<ul>
<li><code>frame</code> (<code>GPURasterStreamFrameSettings</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterStandardizedIndexCalibrationParameterValues(settings, chunkSliceCount)</code> for <code>GPURasterStandardizedIndexCalibrationSettings</code>:</p>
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
<td><code>reset</code></td>
<td><code>boolean</code></td>
<td>True to clear retained counts and moments before processing the chunk.</td>
</tr>
<tr>
<td><code>activeSliceCount</code> (optional)</td>
<td><code>number</code></td>
<td>Number of leading slices to process, defaulting to the full chunk.</td>
</tr>
<tr>
<td><code>location</code> (optional)</td>
<td><code>number</code></td>
<td>Fixed distribution location subtracted from samples in input value units, defaulting to zero.</td>
</tr>
<tr>
<td><code>maximumValueMagnitude</code></td>
<td><code>number</code></td>
<td>Positive upper bound on the shifted continuous observation in input value units, with zero-atom observations counted toward zero probability regardless of the bound.</td>
</tr>
<tr>
<td><code>maximumStreamSliceCount</code> (optional)</td>
<td><code>number</code></td>
<td>Stream length bound for fixed-point headroom, defaulting to 2^24 slices.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPURasterStandardizedIndexCalibrationParameterValues(plan, frame)</code> for <code>Readonly&#x3C;{ kind: "raster-standardized-index-calibration"; chunkSliceCount: number; maximumStreamSliceCount: number; location: number; maximumValueMagnitude: number; sumUnitExponent: number; logarithmUnitExponent: number; momentUnitExponent: number; }></code>:</p>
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
<td><code>kind</code></td>
<td><code>'raster-standardized-index-calibration'</code></td>
<td>Identifies the standardized-index calibration encoding plan.</td>
</tr>
<tr>
<td><code>chunkSliceCount</code></td>
<td><code>number</code></td>
<td>Slices allocated per chunk, from 1 to 256.</td>
</tr>
<tr>
<td><code>maximumStreamSliceCount</code></td>
<td><code>number</code></td>
<td>Declared maximum number of slices in the stream, with zero reserved for an empty reset.</td>
</tr>
<tr>
<td><code>location</code></td>
<td><code>number</code></td>
<td>Fixed distribution location subtracted from samples in input value units.</td>
</tr>
<tr>
<td><code>maximumValueMagnitude</code></td>
<td><code>number</code></td>
<td>Positive upper bound on the shifted continuous observation in input value units, with zero-atom observations counted toward zero probability regardless of the bound.</td>
</tr>
<tr>
<td><code>sumUnitExponent</code></td>
<td><code>number</code></td>
<td>Base-2 exponent of one fixed-point unit in the sum of positive shifted samples.</td>
</tr>
<tr>
<td><code>logarithmUnitExponent</code></td>
<td><code>number</code></td>
<td>Base-2 exponent of one fixed-point unit in the sum of natural logs of positive shifted samples.</td>
</tr>
<tr>
<td><code>momentUnitExponent</code></td>
<td><code>number</code></td>
<td>Base-2 exponent of one fixed-point unit of the sum of squared deviations, in squared input value units.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpurasterclimaterunaccumulator"><code>GPURasterClimateRunAccumulator</code></h2>
<p>Streaming spell lengths, exceedance counts and degree days per cell against a threshold. The condition
(<code>above</code>, <code>at-or-above</code>, <code>below</code>, <code>at-or-below</code>) is fixed at construction and matches xclim's comparison
operators; spell length, wet/dry spell and degree-day definitions match xclim 1.0.0 for reset-per-year chunks.
A missing sample breaks the run and is counted. <code>minimumSpellLength</code> counts spells when they reach the length.</p>
<p>{/* parameters: GPURasterClimateRunAccumulator generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterclimaterunaccumulator-parameters"><code>GPURasterClimateRunAccumulator</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterClimateRunAccumulator</code>.</p>
<ul>
<li>Packer: <code>getGPURasterClimateRunAccumulatorParameterValues(settings, chunkSliceCount)</code>, writes <code>GPU_RASTER_CLIMATE_RUN_ACCUMULATOR_PARAMETER_LENGTH</code> (4) <code>float32</code> values.
<ul>
<li><code>chunkSliceCount</code> (<code>number</code>)</li>
</ul>
</li>
<li>Packer: <code>getGPURasterClimateRunAccumulatorParameterValues(plan, frame)</code>, writes <code>GPU_RASTER_CLIMATE_RUN_ACCUMULATOR_PARAMETER_LENGTH</code> (4) <code>float32</code> values.
<ul>
<li><code>frame</code> (<code>GPURasterStreamFrameSettings</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterClimateRunAccumulatorParameterValues(settings, chunkSliceCount)</code> for <code>GPURasterClimateRunAccumulatorSettings</code>:</p>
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
<td><code>reset</code></td>
<td><code>boolean</code></td>
<td>True to clear the retained run and degree-day state before processing the chunk.</td>
</tr>
<tr>
<td><code>activeSliceCount</code> (optional)</td>
<td><code>number</code></td>
<td>Number of leading slices to process, defaulting to the full chunk.</td>
</tr>
<tr>
<td><code>threshold</code></td>
<td><code>number</code></td>
<td>Threshold in input value units for the run test and degree-day difference.</td>
</tr>
<tr>
<td><code>maximumIncrement</code></td>
<td><code>number</code></td>
<td>Positive upper bound on one degree-day term in input value units, used to set the fixed-point unit.</td>
</tr>
<tr>
<td><code>maximumStreamSliceCount</code> (optional)</td>
<td><code>number</code></td>
<td>Stream length bound for fixed-point headroom, defaulting to 2^24 slices.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPURasterClimateRunAccumulatorParameterValues(plan, frame)</code> for <code>Readonly&#x3C;{ kind: "raster-climate-run-accumulator"; chunkSliceCount: number; maximumStreamSliceCount: number; threshold: number; maximumIncrement: number; degreeDayUnitExponent: number; }></code>:</p>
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
<td><code>kind</code></td>
<td><code>'raster-climate-run-accumulator'</code></td>
<td>Identifies the climate-run accumulator encoding plan.</td>
</tr>
<tr>
<td><code>chunkSliceCount</code></td>
<td><code>number</code></td>
<td>Slices allocated per chunk, from 1 to 256.</td>
</tr>
<tr>
<td><code>maximumStreamSliceCount</code></td>
<td><code>number</code></td>
<td>Declared maximum number of slices in the stream, with zero reserved for an empty reset.</td>
</tr>
<tr>
<td><code>threshold</code></td>
<td><code>number</code></td>
<td>Fixed threshold in input value units for the run test and degree-day difference.</td>
</tr>
<tr>
<td><code>maximumIncrement</code></td>
<td><code>number</code></td>
<td>Positive upper bound on one degree-day term in input value units, used to set the fixed-point unit.</td>
</tr>
<tr>
<td><code>degreeDayUnitExponent</code></td>
<td><code>number</code></td>
<td>Base-2 exponent of one fixed-point unit of the accumulated degree-day sum.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpurasterclimateanomaly"><code>GPURasterClimateAnomaly</code></h2>
<p><code>GPURasterClimateAnomaly</code> reads the retained state of a <code>GPURasterStreamingAccumulator</code>. Use the
accumulator's <code>parameters</code> view for <code>accumulatorParameters</code> and pass the same caller-owned state
as <code>state: retainedState</code>. To detect observation-count overflow, allocate <code>state.status</code> on the
accumulator with one <code>uint32</code> word per cell and slot and pass that view in the retained state.
The status is sticky until reset, and a nonzero word makes the corresponding slot's mean, sample
standard deviation, and anomalies NaN. The status view is optional: a caller that omits it cannot
detect count saturation, and saturated slots then publish statistics over the retained prefix.</p>
<p>An anomaly is the query value minus its slot mean. When the query fits the fixed-point arithmetic,
the reader subtracts the retained sum from <code>count × encodedQuery</code> in integer units, then divides
by <code>count</code> and applies the encoding scale. For a wider query, it scales the query and mean to a
common power of two before subtracting. Centering this way preserves differences that can be lost
when subtracting the rounded <code>climatologyMean</code> output. With <code>standardized: true</code>, supply
<code>state.moments</code> to divide by the slot's sample standard deviation (<code>ddof = 1</code>). The reader divides
the scaled residual by the scaled deviation, then multiplies by two raised to the difference of
their exponents. A standardized anomaly is NaN if the slot has fewer than two observations or
its standard deviation is zero.</p>
<p>For dated <code>output.anomaly</code>, supply <code>dateAxis</code> and the same <code>dateSlots</code> interval table used for
accumulation. Use the same unit and epoch and omit the per-slice <code>slotIndices</code> view. Uncovered
dates and out-of-range slot IDs yield NaN. The table limits and half-open interval convention
are described under <a href="#gpurasterstreamingaccumulator"><code>GPURasterStreamingAccumulator</code></a>.</p>
<p>{/* parameters: GPURasterClimateAnomaly generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterclimateanomaly-parameters"><code>GPURasterClimateAnomaly</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterClimateAnomaly</code>.</p>
<ul>
<li>Packer: <code>getGPURasterStreamingAccumulatorParameterValues(settings, chunkSliceCount)</code>, writes <code>GPU_RASTER_STREAMING_ACCUMULATOR_PARAMETER_LENGTH</code> (5) <code>float32</code> values.
<ul>
<li>Input port: <code>accumulatorParameters</code>.</li>
<li><code>chunkSliceCount</code> (<code>number</code>)</li>
</ul>
</li>
<li>Packer: <code>getGPURasterStreamingAccumulatorParameterValues(plan, frame)</code>, writes <code>GPU_RASTER_STREAMING_ACCUMULATOR_PARAMETER_LENGTH</code> (5) <code>float32</code> values.
<ul>
<li>Input port: <code>accumulatorParameters</code>.</li>
<li><code>frame</code> (<code>GPURasterStreamFrameSettings</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterStreamingAccumulatorParameterValues(settings, chunkSliceCount)</code> for <code>GPURasterStreamingAccumulatorSettings</code>:</p>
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
<td><code>reset</code></td>
<td><code>boolean</code></td>
<td>True on the first chunk of a stream, which clears the state first.</td>
</tr>
<tr>
<td><code>activeSliceCount</code> (optional)</td>
<td><code>number</code></td>
<td>Slices of this chunk that hold data; defaults to the whole chunk.</td>
</tr>
<tr>
<td><code>maximumValueMagnitude</code></td>
<td><code>number</code></td>
<td>Absolute sample bound in input value units, above which the streaming accumulator skips samples when building its state. It sets the fixed-point unit of the sums, about <code>maximumValueMagnitude * 2^-70</code> at the default stream length.</td>
</tr>
<tr>
<td><code>maximumStreamSliceCount</code> (optional)</td>
<td><code>number</code></td>
<td>Longest stream in slices, for the fixed-point headroom. Defaults to 2^24.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPURasterStreamingAccumulatorParameterValues(plan, frame)</code> for <code>Readonly&#x3C;{ kind: "raster-streaming-accumulator"; chunkSliceCount: number; maximumValueMagnitude: number; maximumStreamSliceCount: number; sumUnitExponent: number; momentUnitExponent: number; }></code>:</p>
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
<td><code>kind</code></td>
<td><code>'raster-streaming-accumulator'</code></td>
<td>Identifies the streaming accumulator encoding plan.</td>
</tr>
<tr>
<td><code>chunkSliceCount</code></td>
<td><code>number</code></td>
<td>Slices allocated per chunk, from 1 to 256.</td>
</tr>
<tr>
<td><code>maximumValueMagnitude</code></td>
<td><code>number</code></td>
<td>Absolute sample bound in input value units, above which the streaming accumulator skips samples when building its state.</td>
</tr>
<tr>
<td><code>maximumStreamSliceCount</code></td>
<td><code>number</code></td>
<td>Declared maximum number of slices in the stream, with zero reserved for an empty reset.</td>
</tr>
<tr>
<td><code>sumUnitExponent</code></td>
<td><code>number</code></td>
<td>Base-2 exponent of one fixed-point unit of the sample sum, in input value units.</td>
</tr>
<tr>
<td><code>momentUnitExponent</code></td>
<td><code>number</code></td>
<td>Base-2 exponent of one fixed-point unit of the sum of squared deviations, in squared input value units.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="addstationstackrecipe"><code>addStationStackRecipe</code></h2>
<p>Import <code>addStationStackRecipe</code> from <code>@luma-contributors/analysis/raster-analysis</code>.</p>
<p>Build a dense time series from an unordered long station table. Assign each station a zero-based
ordinal and supply <code>stationCount</code>. The ordinal determines station order and reserves a series
for stations with no observations. Each row has a station ordinal, a float32 observation and
a signed Int64 timestamp in packed <code>uint32x2</code> low/high words. Supply an <code>int64-words</code>
<code>temporalContext</code> with the Unix epoch and the unit of the timestamp ticks. A nonzero word
in the optional uint32 <code>mask</code> selects that row.</p>
<p>Declare <code>periodAxis</code> as <code>{kind: 'fixed', origin, width, count}</code>. The origin is a signed Int64
bigint and the width is an exact positive integer below 2^63 in the same units. Periods are
half-open intervals. The final right edge lies outside the stack. Allocate each dense destination
with <code>stationCount * periodAxis.count</code> rows in station-major order
(<code>stationId * periodAxis.count + period</code>).</p>
<ul>
<li><code>duplicateObservations: 'mean'</code>, the default, uses the deterministic <code>GPUValueCube</code> fixed-point
mean. The quantization unit follows the magnitude and count in each bin.</li>
<li><code>'first'</code> and <code>'last'</code> use <code>GPUTemporalReduction</code> to select the earliest or latest exact
timestamp. Ties go to the lowest original row in either mode. Every accepted observation
in a bin maps to the same slot.</li>
<li>Empty bins publish NaN, validity 0 and count 0. Selected rows with an invalid station,
out-of-axis time or nonfinite value add one to <code>output.status.invalidCount</code>. Masked rows
contribute zero. All excluded rows receive <code>0xffffffff</code> in <code>output.rowSlots</code>.</li>
</ul>
<p>Use at least one input row, station and period. Each view must fit one device storage binding
and output byte ranges must be logically disjoint. Ranges bound in the same dispatch must also
satisfy alignment and storage access restrictions. The mean route requires a single 12-byte-per-slot
scratch binding. The endpoint route requires separate 8-byte-per-row and 8-byte-per-slot bindings
plus the temporal reduction's occupancy scan.</p>
<p>To roll immediately, pass <code>rollingMean</code> with <code>windowLength</code>, a dense float32 <code>values</code> destination
and <code>rows</code> containing float32 values and uint32 validity destinations sized to the original row
count. The recipe resets <code>GPURasterRollingMean</code> at every submission and sends the whole period
axis. This route accepts at most 256 periods and a window of 1–128 periods. Missing periods
or warmup make the trailing window missing. The recipe selects
<code>regularAccumulation: 'fixed-point'</code>. Its signed 96-bit accumulator preserves every input bit
when the nonzero exponent span is at most 63 at the maximum window length, using the minimum
normal exponent for subnormals. With a wider span each observation can round by up to half the
accumulator unit. The mean of the retained total rounds once to float32.</p>
<p>The period axis, station count, views, duplicate policy and optional rolling branch are fixed
at graph construction. Update the input buffer contents between submissions. The recipe returns
the output views, intermediate period indices and the row-mapper status stage.</p>
<p>{/* lens:addStationStackRecipe */}</p>`};export{e as default};