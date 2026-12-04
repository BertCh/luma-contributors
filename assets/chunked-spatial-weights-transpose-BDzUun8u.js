var e={slug:`api/gpu-spatial-analysis/chunked-spatial-weights-transpose`,title:`GPUChunkedSpatialWeightsTranspose`,html:`<h1 id="gpuchunkedspatialweightstranspose">GPUChunkedSpatialWeightsTranspose</h1>
<p>See also the <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-weights#gpuchunkedspatialweightstranspose">spatial weights API</a>.</p>
<p><code>GPUChunkedSpatialWeightsTranspose</code> accepts <code>GPUChunkedSpatialWeights</code> and writes either a packed
CSR or independently partitioned output chunks. Import it and
<code>GPUChunkedSpatialWeightsTransposeOutput</code> from
<code>@luma-contributors/analysis/gpu-spatial-analysis</code>.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {createTransientView, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUChunkedSpatialWeightsTranspose,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUChunkedSpatialWeights,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUChunkedSpatialWeightsTransposeOutput</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// input views must belong to graph; columnCount >= 2 for this two-chunk example.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addTranspose</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  input</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUChunkedSpatialWeights</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  columnCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  outputCapacities</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> readonly</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> firstRowCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> Math.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">floor</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(columnCount </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">/</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> makeChunk</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">name</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> string</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">rowStart</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">rowCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">capacity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> ({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    rowStart,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    rowCount,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    weights: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      offsets: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createTransientView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">name</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}-offsets\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, rowCount </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      neighbors: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createTransientView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">name</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}-neighbors\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, capacity),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      weights: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createTransientView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">name</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}-weights\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, capacity),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      status: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">        count: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createTransientView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">name</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}-count\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">        requiredCount: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createTransientView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">name</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}-required\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">        overflow: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createTransientView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">name</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}-overflow\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  });</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUChunkedSpatialWeightsTransposeOutput</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    chunks: [</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">      makeChunk</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'first'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, firstRowCount, outputCapacities[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]),</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">      makeChunk</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'second'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, firstRowCount, columnCount </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> firstRowCount, outputCapacities[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">])</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    ]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  };</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> transpose</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUChunkedSpatialWeightsTranspose</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({weights: input, columnCount, output});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(transpose);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // Feed transpose.outputWeights directly to a consumer accepting GPUChunkedSpatialWeights.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {outputWeights: transpose.outputWeights, output};</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p><code>outputCapacities</code> supplies independent slot capacities; each chunk's offsets and slot views must
fit the device binding limit. For example, two eight-slot input chunks can use <code>[8, 8]</code> output
capacities with a 32-byte binding limit. Summing all input capacities into each output chunk would
request a 64-byte binding and defeat this route's chunking.</p>
<p>After submission, read <code>outputWeights.status.candidateOverflow</code> for inherited capacity loss and
read <code>outputWeights.status.complete</code> when supplied. A zero input certificate
must be repaired at its producer and retried before the transpose's requirements certify sizing.
Then read each <code>output.chunks[index].weights.status.overflow</code> and <code>requiredCount</code>. Grow only an
overflowing chunk to its certified requirement, or repartition its rows if that capacity cannot
fit one binding. <code>count</code> is its readable retained prefix, not the unclamped requirement. Rebuild
the transpose and its consumer graph after changing capacities; same-shaped view correction does
not change capacities. The outer <code>outputWeights.status.overflow</code> reports whether any output chunk
truncated. A complete retry has both outer loss flags zero.</p>
<p>Each output chunk is an ordinary CSR with offsets starting at zero. Chunks cover
<code>[0, columnCount)</code> consecutively, with at least one row and one slot of physical capacity each.
Their boundaries can differ from the input chunk boundaries. Neighbor IDs remain global input
row IDs, ascending within each output row. Empty rows and entirely empty chunks are supported;
input padding and neighbor IDs outside <code>[0, columnCount)</code> are discarded.</p>
<p>Each chunk requires separate one-element <code>uint32</code> status views. <code>count</code> is the number of retained
slots, <code>requiredCount</code> is the exact requirement before truncation, and <code>overflow</code> is one when this
chunk dropped slots. An overflowing chunk retains the prefix of its complete CSR, possibly ending
inside a row; all its offsets are clamped to capacity. Extra capacity in a different chunk is not
borrowed. Unused slots are zeroed, including distances. These values reset on every encoding.
A supplied chunk <code>candidateOverflow</code> is also overwritten with zero: this transpose has no bounded
candidate stage. Matrix-level input loss remains attached to the returned description.
Matrix-level input <code>count</code> and <code>requiredCount</code> are omitted because output chunks can truncate;
read each output chunk's own count and requirement.
Other destination status fields are refused because transpose does not compute them; omit those
ports and run the corresponding diagnostic contributor afterward.</p>
<p><code>asymmetricSlots</code> counts mismatched positions in the union of the patterns of the input and its
transpose, using <code>symmetryTolerance</code> (default zero). It is computed from the input and remains
exact even when output chunks overflow. A structurally absent reverse slot counts as a mismatch
even when the present weight is zero. The input must satisfy the usual CSR invariants, including
sorted unique neighbor IDs in each row.</p>
<p>The described <code>outputWeights</code> retains the output layout and spatial context. For chunked output it
aggregates loss at matrix level, as chunked algebra does: <code>status.overflow</code> is one when any output
chunk dropped slots, and <code>status.candidateOverflow</code> is one when the input reported <code>overflow</code> or
<code>candidateOverflow</code>. If any input supplies a certificate, <code>outputWeights.status.complete</code> is zero
when any input certificate is zero or when any inherited or destination capacity loss occurred.
Optional <code>output.status.inputIncomplete</code> is a caller-owned uint32 row set to one when any root or
chunk input certificate is zero on this submission. Its chunk
descriptions keep <code>count</code> and <code>requiredCount</code> and omit local loss flags. Local Moran, hot spot
and the additional and global statistics accept certificate-free results. Results carrying a
matrix certificate require a completeness-aware consumer, such as another chunked transpose.
Packed output forwards matrix-level input status except <code>count</code> and <code>requiredCount</code>. When child
loss flags or completeness certificates are present, its <code>candidateOverflow</code> aggregates all
inherited capacity loss. Packed output forwards the root certificate by identity when it is the
only input evidence that needs checking. Otherwise it writes a derived certificate.</p>
<p>An input <code>requiredCount</code> must travel with the producer's final overflow flag for those slots.
For a child chunk, the flag can be on that chunk or aggregated at the matrix root by the producer.
Verify completeness before omitting <code>converged</code>, <code>iterationLimitReached</code> or <code>unresolvedCount</code> and
passing the CSR.</p>
<p>Read <code>offsets[columnCount]</code> for the retained slot count. The caller's output chunks still receive their
own capacity status. Output views must not share buffers with
matrix-level or chunk-level input status views. Row, variance and double transform metadata becomes
<code>unknown</code>: chunk capacity may truncate the result and break global normalization. Packed output
also reports <code>unknown</code> for double normalization: no source column bound is declared by the input
handle, so out-of-range neighbors can remove mass even when <code>columnCount</code> equals the focus row
count (two rows with neighbors <code>[2, 0]</code>, weights <code>[0.5, 0.5]</code> and <code>columnCount: 2</code> retain only
<code>0.5</code>). The exception is square packed output of input declared <code>symmetric: true</code>, whose neighbors
index <code>[0, rowCount)</code>: every slot is kept and <code>double</code> is carried over. Chunked output
symmetry metadata is also <code>unknown</code> because capacity can truncate it.</p>
<p>The packed output API remains supported: pass <code>offsets</code>, <code>neighbors</code>, <code>weights</code>, optional
<code>distances</code> and optional <code>asymmetricSlots</code> directly in <code>output</code>. Its capacity must still be at least
the sum of input capacities.
Packed output accepts <code>output.status.inputIncomplete</code>. It omits input <code>count</code> and
<code>requiredCount</code>, which can change when out-of-range columns are dropped. Read the terminal
output offset for the retained count. Use chunked output for destination capacity diagnostics.</p>
<h2 id="limits-and-work">Limits and work</h2>
<p>No chunked output path packs the whole CSR or allocates scratch for all output rows. Every input
sort and every output scan fits its own storage binding; device-dependent binding checks include
alignment prefixes and run before scratch allocation or node creation. A rejected binding preflight
leaves the graph available for retry with corrected views. The <code>outputWeights</code> description and its
chunk wrappers stay stable, and their CSR view properties and status ports follow same-shaped
corrections. Before scratch allocation, corrected inputs and outputs are checked again for the
original port presence, shapes, row ranges, required distances and aliases. Removing a port or
changing its shape requires rebuilding the contributor. A rejected correction can be repaired
with distinct same-shaped views and retried on the same graph, including descriptions saved
before a failed preflight.
Replace views before generating successful nodes or wiring downstream consumers; shapes, formats,
chunk ranges and optional-view presence remain fixed at construction. Packed input chunk capacities
are limited to <code>2^31</code> slots by published <code>GPUSort</code>.
The summed input capacity is at most <code>2^32 - 1</code>, or <code>2^31 - 1</code> with symmetry counting, so counts
cannot wrap. <code>columnCount</code> is in <code>[1, 2^32 - 2]</code>.</p>
<p>The shared transpose pipeline runs once per output range and repeats stable input sorts for that
range. Work grows with <code>inputChunks * outputChunks</code>; symmetry checking additionally visits input
chunk pairs. The construction-time <code>estimatedCommandNodeCount</code> includes conservative sort, scan
and reduction allowances and must fit the shared 32,768-node budget. Choose fewer, larger row
chunks when the command budget is exceeded, while respecting device binding sizes.</p>
<p>View shapes, chunk ranges, <code>columnCount</code> and optional output presence are compile-time, matching
the packed transpose. CSR buffer contents and a supplied <code>symmetryTolerance</code> view may change
between encodings; a numeric tolerance sets the construction-time default. There is no CPU operation twin;
the GPU specs compare against an independent column-first CPU transpose.</p>
<p>{/* parameters: GPUChunkedSpatialWeightsTranspose generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h2 id="gpuchunkedspatialweightstranspose-parameters"><code>GPUChunkedSpatialWeightsTranspose</code> parameters</h2>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUChunkedSpatialWeightsTranspose</code>.</p>
<ul>
<li>Packer: <code>getGPUSpatialWeightsTransposeParameterValues(settings?)</code>, writes <code>GPU_SPATIAL_WEIGHTS_TRANSPOSE_PARAMETER_LENGTH</code> (1) <code>float32</code> values.
<ul>
<li>Input port: <code>symmetryTolerance</code>.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSpatialWeightsTransposeParameterValues</code>:</p>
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
<td><code>symmetryTolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Non-negative absolute reverse-weight tolerance. Missing reverse slots always differ. Defaults to 0.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>`};export{e as default};