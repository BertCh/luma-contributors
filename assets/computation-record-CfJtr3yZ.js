var e={slug:`api/computation-record`,title:`Computation record`,html:`<h1 id="computation-record">Computation record</h1>
<h2 id="overview">Overview</h2>
<p>A <code>GPUComputationRecord</code> describes one recorded real execution. It identifies the adapter,
implementation variant, run, and creation time. Graphs and semantic metadata describe structure.
Metrics and captures are separate sidecars joined by <code>runId</code>, <code>executionId</code>, graph id, and node or
resource id.
This lets measurements from two runs share a structural comparison without mixing their timings.</p>
<p>The schema belongs to <code>@luma-contributors/analysis/computation-record</code> and does not promise external
compatibility. The entry builds on the public <code>GPUCommandGraph</code> of <code>@luma.gl/graph/gpu-core</code>, which has
no recording hooks, so recording is done beside the graph by this entry's own recorder. Record
construction and export operate on plain data without a GPU or DOM; the snapshot and mask-transfer
helpers below execute GPU work explicitly.</p>
<h2 id="graph-forms-and-identity">Graph forms and identity</h2>
<p>Graphs appear from most abstract to most concrete: <code>intent</code>, <code>lowered</code>, <code>compiled</code>, then <code>encoded</code>.
A record can omit forms. Each graph has a unique id without a colon. Node ids are unique within
that graph and may contain colons.</p>
<p>A node's <code>derivedFrom</code> array links to nodes in earlier graphs using <code>&#x3C;graphId>:&#x3C;nodeId></code>.
Fusion can reference several origins. Unrolled copies can share an origin. Use
<code>formatGPUComputationNodeRef(graphId, nodeId)</code> and <code>parseGPUComputationNodeRef(ref)</code> to handle these
references. Parsing splits at the first colon and throws if either part is empty.</p>
<p><code>namespace</code> is a slash-separated hierarchy. The empty string means top level. <code>loop</code> identifies
an unrolled copy by loop id and zero-based iteration. <code>dedupName</code> names the operation shared by
those copies. Consumers do not need to infer loops from node names.</p>
<p>Compiled resources carry ownership, byte size, allocation identity, and scheduled lifetimes.
Ownership is <code>imported</code> (caller-owned), <code>transient</code> (graph-owned), or <code>unknown</code> when no handle was
recorded. <code>bytesKind: 'logical'</code> identifies a buffer handle's size; <code>'lower-bound'</code> identifies the
largest observed <code>byteOffset + byteLength</code> without a handle; <code>'estimated'</code> identifies a texture
estimate. Recorded texture handles estimate all declared mips, layers/depth and samples using the
published texture-format decoder; preflight-only texture ranges supply a lower bound.
<code>unavailable</code> marks opaque storage (including external images); its numeric <code>bytes: 0</code> is a
placeholder, not a zero-byte estimate. A recorded external-image handle is imported even though
its storage size is unavailable. A lower bound may omit unused trailing storage. Text exports prefix lower bounds with
<code>>=</code> and estimates with <code>~</code>.
Transient resources may share allocations when their inclusive lifetimes do not overlap.
Retained resources describe observation runs that preserve intermediate storage.
Existing <code>/1</code> resources without <code>bytesKind</code> have unspecified size precision. Older unannotated
records could incorrectly say <code>imported</code>; use newly recorded handles to establish ownership.
Lens and website views conservatively display legacy imported resources without size precision as
unknown ownership. Unknown resources are listed separately from transient allocations; their sizes
cannot establish aliasing savings or a complete transient peak. Website summaries carry precision
through totals, lifetimes and dependency sizes and keep equal sizes with different precision or
ownership in separate rows.
Physical allocation totals use recorded <code>allocationBytes</code> for exact sizes. Without that size,
the largest logical member of a known shared allocation supplies a lower bound, independent of
resource order. Unknown ownership or allocation identity makes the total's precision unspecified.
Website lower-bound labels show exact byte counts (<code>≥1040 B</code>) so rounding never overstates a bound.
Text exports mark legacy imported resources as unknown ownership and label their size precision
unknown; explicitly logical imported resources retain their known ownership and size.
An omitted <code>graph.resources</code> inventory means unavailable counts and sizes. An explicitly empty
array establishes exact zero. Website summaries retain inventory presence and label unavailable
totals rather than presenting placeholder zeros as observations.</p>
<h2 id="axes-key-spaces-and-relations">Axes, key spaces and relations</h2>
<p>Axes describe navigation dimensions, including lane, workgroup, row, and iteration. An axis can
name a coarser <code>parent</code> and a <code>keySpace</code>. Relations map one key space to another, with explicit
cardinality. Function relations describe known arithmetic mappings. Buffer relations identify
stored mappings. A mapping that was not captured is <code>unknown</code>; consumers must never guess it.
A node's <code>datum</code> binds its invocations to a key space and an optional relation.</p>
<p>Line and polygon geometry can declare <code>featureKeySpace</code>: the domain of feature rows in the offsets
capture. This is separate from the
coordinate capture's <code>keySpace</code> (vertex rows); for example, a vessel track belongs to <code>track</code>, while
its positions belong to <code>fix</code>. Feature picking and linked selection are unavailable when this
domain is omitted. When supplied, it must name a declared key space.</p>
<p>For point geometry, <code>countCapture</code> names the captured scalar active count (by capture id or name).
It bounds the active prefix of the coordinate allocation; result figures use it for the headline,
projection and point sampling. The declared point key-space size, or otherwise the source buffer's
<code>logical</code> byte size, bounds the count when known; a capture-window end or resource lower bound does
not. Only the intersection of the active prefix and captured window is drawn. Missing, nonintegral,
sentinel or over-capacity bound counts make the panel unavailable. Point and raster capture windows
retain their absolute entity keys.</p>
<h2 id="refs-decisions-choices-and-workflow">Refs, decisions, choices and workflow</h2>
<p>The <code>refs</code> tables deduplicate formulas and source modules. Nodes reference their ids. Formula
symbols can bind to resources or shader variables. Formulas state whether they are derived or
curated. Source text is optional; its id and hash can remain when text retention is disabled.</p>
<p><code>decisions</code> preserve the chosen implementation and every candidate, including rejected and
unsupported candidates with their reasons. <code>choices</code> describe analyst-selected parameters and
alternatives in analysis-stage order. A <code>workflow</code> lists graph invocations in execution order,
including the state or reason that selected them.</p>
<h2 id="recording-a-command-graph">Recording a command graph</h2>
<p><code>GPUComputationRecorder</code> collects node annotations while the graph is built, and
<code>describeGPUCommandGraph(compiled, {recorder})</code> merges them with the facts the compiled graph
publishes (<code>id</code>, <code>stats</code> and <code>preflight</code>). Pass each node through the recorder, for example with
<code>recorder.addNode(graph, node, annotation)</code>, and use <code>recorder.withSynchronousScope</code> to attach a namespace,
operation or loop to the nodes contributed inside the callback. Scopes nest and their namespaces join.
<code>addNode</code> records annotations and resources after the graph accepts the node. If the graph rejects a
duplicate ID, the accepted node keeps its original annotation.
A native async callback is rejected before invocation. For an ordinary callback, a thenable result is rejected after the callback returns;
its rejection is observed, but already-started work cannot be cancelled. Both synchronous methods
unwind the scope on return or error. Use <code>withAsyncScope</code> for asynchronous authoring and record
through the supplied recorder, including after each <code>await</code> and in nested scopes. It captures a
separate scope stack while sharing nodes, resources and kernel recording with the parent;
concurrent tasks keep independent namespaces even when they interleave or throw.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUComputationRecorder,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  createGPUComputationRecord,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  describeGPUCommandGraph,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUComputationAdapter,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  validateGPUComputationRecord</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/computation-record'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Supplied by this application's build manifest, using its actual resolved graph version/commit.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> capturingBuild</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">dependencyRevision</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> string</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> recorder</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUComputationRecorder</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({sourceText: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">recorder.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">withSynchronousScope</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({namespace: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'solve'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, op: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'relax'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, () </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  // Contribute the real computation's nodes here, with recorder.addNode(graph, node).</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> compiled</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">compileAsync</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> description</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> describeGPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(compiled, {recorder});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> record</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> createGPUComputationRecord</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'relaxation'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  adapter: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUComputationAdapter</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'portable'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  domains: [</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graphs: [description],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  datasetVersion: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'example-v1'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters: {relaxation: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  implementationRevision: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'relaxation-v2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  dependencyRevision: capturingBuild.dependencyRevision,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  seed: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">42</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> report</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> validateGPUComputationRecord</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(record);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">compiled.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">destroy</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span></code></pre>
<p>For asynchronous graph authoring, prepare application nodes inside the callback and add them
through its scoped recorder before compiling the graph. Await all tasks before compilation:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandNode} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUComputationRecorder} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/computation-record'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Each call prepares a node with its own unique graph ID.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> prepareNode</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">namespace</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> string</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Promise</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUCommandNode</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> recorder</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUComputationRecorder</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> recorder.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">withAsyncScope</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({namespace: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'basin'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">async</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70"> scopedRecorder</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> node</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> prepareNode</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'basin'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  scopedRecorder.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">addNode</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, node); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Recorded in basin even after the await.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> basinTask</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> recorder.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">withAsyncScope</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({namespace: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'basin'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">async</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70"> scopedRecorder</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> node</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> prepareNode</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'basin'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  scopedRecorder.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">addNode</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, node);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> coastTask</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> recorder.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">withAsyncScope</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({namespace: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'coast'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">async</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70"> scopedRecorder</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> node</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> prepareNode</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'coast'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  scopedRecorder.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">addNode</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, node);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">await</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> Promise</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">all</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([basinTask, coastTask]); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Independent basin and coast namespaces.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> compiled</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">compileAsync</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">compiled.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">destroy</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span></code></pre>
<p>The record saves <code>datasetVersion</code>, <code>seed</code> (including zero), parameters, choices, and implementation
and dependency revisions. To replay it, resolve the saved dataset version and the saved implementation
and dependency revisions, rebuild the graph with the recorded parameters, choices and seed, then
submit it as a new execution. Attach the new observations with the new execution ID and
<code>gpu-replay</code> provenance when they recover the earlier run's state; retain the original record as
the provenance source. Legacy records may omit dataset and seed. The saved identity inputs can
be passed to <code>getGPUComputationRunId(record)</code> to reproduce a generated run ID; they do not recover
an application-supplied custom run ID. Record construction snapshots plain graph, workflow and
other metadata, so later edits to the caller's descriptors do not rewrite this execution.</p>
<p>The following application-level replay uses application-supplied resolvers.
<code>resolveImplementation</code> selects the saved computation ID and exact implementation and dependency
revisions. Its builder applies the recorded parameters, choices and seed, including zero, and
reports the implementation variant it actually used for the new record's adapter metadata.
It prepares any snapshot taps before compilation, returns readbacks from that new graph, and
owns its imported buffers. <code>destroy()</code> releases those buffers after the compiled graph is destroyed.
Missing legacy identity fields require application-supplied evidence; this example refuses to guess.
<code>resolveCaptureBuildEvidence</code> looks up the original execution's trusted build manifest or equivalent
archive and throws if that evidence is unavailable. A record's nonempty <code>dependencyRevision</code> alone
does not establish the dependency used: it may be the library's integration-target fallback.
The evidence must verify the actual resolved dependency and agree with the saved revision before
replay. If it disagrees, retain the original record and resolve its provenance before proceeding.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  createGPUComputationRecord, createGPUComputationCaptures,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  describeGPUCommandGraph, getGPUComputationAdapter,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUComputationRecord, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUComputationCapture</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/computation-record'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> savedRecord</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUComputationRecord</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> resolveCaptureBuildEvidence</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">record</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUComputationRecord</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Promise</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;{</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  dependencyRevision</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> string</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> resolveDataset</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">version</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> string</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Promise</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">unknown</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> resolveImplementation</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">computationId</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> string</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">revision</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> string</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  dependencyRevision</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> string</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Promise</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;{</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  build</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">dataset</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> unknown</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">    settings</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Pick</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUComputationRecord</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'parameters'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'choices'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'seed'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>)</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Promise</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;{</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">      graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">      variant</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> string</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">      readSnapshots</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">()</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Promise</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUComputationCapture</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[]>;</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">      destroy</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">()</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    }>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (savedRecord.datasetVersion </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> undefined</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> ||</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> savedRecord.seed </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> undefined</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> ||</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    savedRecord.implementationRevision </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> undefined</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> ||</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> savedRecord.dependencyRevision </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> undefined</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Replay needs the saved dataset, seed, implementation and dependency revisions'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> captureBuild</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> resolveCaptureBuildEvidence</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(savedRecord);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (captureBuild.dependencyRevision </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!==</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> savedRecord.dependencyRevision) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Saved dependencyRevision disagrees with the capturing build evidence'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> dataset</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> resolveDataset</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(savedRecord.datasetVersion);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> implementation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> resolveImplementation</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  savedRecord.id, savedRecord.implementationRevision, captureBuild.dependencyRevision</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> rebuilt</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> implementation.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">build</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, dataset, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters: savedRecord.parameters, choices: savedRecord.choices, seed: savedRecord.seed</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">let</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> compiled</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Awaited</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ReturnType</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'compileAsync'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>> </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">|</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> undefined</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">try</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  compiled </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> rebuilt.graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">compileAsync</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> replayRecord</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> createGPUComputationRecord</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    id: savedRecord.id, adapter: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUComputationAdapter</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, rebuilt.variant),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    domains: savedRecord.domains, graphs: [</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">describeGPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(compiled, {graph: rebuilt.graph})],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    axes: savedRecord.axes, parameters: savedRecord.parameters, choices: savedRecord.choices,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    datasetVersion: savedRecord.datasetVersion, seed: savedRecord.seed,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    implementationRevision: savedRecord.implementationRevision,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    dependencyRevision: savedRecord.dependencyRevision</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Fresh executionId and createdAt; runId is recomputed for the replay's adapter and graph.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> encoder</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> device.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createCommandEncoder</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  compiled.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">encode</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(encoder, {parameters: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">undefined</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  device.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">submit</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(encoder.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">finish</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">());</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> captures</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> createGPUComputationCaptures</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    runId: replayRecord.runId, executionId: replayRecord.executionId,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    replays: (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> rebuilt.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">readSnapshots</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">()).</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">map</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">capture</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =></span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> ({</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">      ...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">capture, provenance: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'gpu-replay'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> as</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    }))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  });</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> replayObservation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    replayOf: {runId: savedRecord.runId, executionId: savedRecord.executionId},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    record: replayRecord, captures</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  };</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  console.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(replayObservation); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Save alongside the original record, never over it.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">finally</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  compiled?.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">destroy</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  rebuilt.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">destroy</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p><code>replayOf</code> is application envelope metadata linking the saved execution to the new observation;
it is not an extra record-schema field. The captures join the new record's identity. They do not
replace the original values or inherit its execution ID, and replay timings describe the new run.</p>
<h3 id="kernel-facts-without-a-recorder-prop">Kernel facts without a recorder prop</h3>
<p>Analysis contributors do not take a recorder. Every kernel they build through
<code>createWGSLKernelNode</code> (directly, or through <code>createFillNode</code>, <code>createPublishNode</code>,
<code>createWGSLDispatchGate</code> users and similar helpers) can still be described: call
<code>recordWGSLKernelNodes(graph)</code> from <code>@luma-contributors/analysis/analysis-core</code>, or
<code>recorder.recordKernels(graph)</code>, right after creating the graph and before adding contributors.
<code>recordKernels</code> returns the original graph with its frame-parameter type for authoring.
<code>recorder.getRecordedGraphDescription(compiled)</code> returns <code>undefined</code> if you have yet to call
<code>recordKernels</code>. After attaching the recorder, pass the exact object returned by the graph's
<code>compile()</code> or <code>compileAsync()</code> method. A compilation from another builder is rejected even when
its graph and node IDs match.
<code>describeGPUCommandGraph(compiled, {graph, sourceText})</code> (or <code>{recorder}</code> after <code>recordKernels</code>)
then gives each such node its operation name as <code>op</code>, a <code>wgsl:&#x3C;hash></code> source with module id
<code>&#x3C;operation>/&#x3C;variant></code>, entry point and <code>bodyHash</code>, its <code>workgroupSize</code>, <code>dispatch</code> (static bound,
<code>indirect</code> when a GPU-written condition supplies it), per-pipeline <code>constants</code>, and its storage and
sampled-texture <code>bindings</code> with access, element type, offset and length. Resources bound by those
kernels get their real <code>transient</code> or <code>imported</code> ownership, and the graph gets the published
transient allocation totals as <code>attrs</code> (<code>physicalTransientBufferCount</code>, <code>reusedTransientBytes</code>, ...).
Defined fields merge in this order: explicit <code>recorder.recordNode</code> annotations, local kernel-factory
facts, then public preflight kernel facts. Matching source refs merge defined fields and retain
available text when recording opted in; only two conflicting retained texts are rejected. Effective
constants resolve within each annotation as <code>annotation.constants ?? annotation.source.constants</code>
before precedence is applied. Packs can add formulas, loops and <code>derivedFrom</code> on top.
Compile with <code>{kernelMetadata: 'layout'}</code> to retain published entry points, workgroup sizes and
<code>declaredBindings</code> (name, type, group and location), or <code>'source'</code> to also make WGSL available.
The default compilation skips public kernel metadata. Public metadata covers the standard and
uniform-backed chunk kernel builders in analysis and upstream scans, including scans nested in
radix sort. A chunk kernel's declared layout includes its uniform binding immediately after the
storage bindings. An unannotated primitive may omit kernel metadata.
Layout-only descriptions keep entry points on nodes even without a source ref. Declared slots do
not identify graph resources, so they never fabricate resource-linked <code>bindings</code>, constants or
ownership; preflight-only resources retain unknown ownership and lower-bound byte extents.
Retaining text in a compiled graph does not opt a record into retaining it: the recorder's
<code>sourceText: true</code> (or the description's explicit <code>sourceText: true</code>) is independently required.
<code>getWGSLKernelNodeRecord(graph, nodeId)</code> returns the raw facts.</p>
<p>Nodes whose WGSL text is identical share one source ref, whose <code>entryPoint</code> and <code>constants</code> are
those of the first such node. Each node keeps its own pipeline specialisation: <code>constants</code> is
always on the node when known, including <code>{}</code> when shader defaults are used, and <code>entryPoint</code> is
on the node when it differs from the shared ref,
so read <code>node.entryPoint ?? source.entryPoint</code> and <code>node.constants</code>.</p>
<p>The custom point-cloud chunk, shared row-chunk and classification collective factories also
register their actual modules, storage bindings and dispatch layouts when recording is enabled.
They retain their runtime parameter bindings and pipeline sharing; recording does not change
the shader or dispatch. Other hand-built kernels need an explicit registration to carry facts.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, createTransientView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {recordWGSLKernelNodes} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCubeLayoutTranspose} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/dataframe-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {describeGPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/computation-record'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'documented-run'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">recordWGSLKernelNodes</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Declaration example: a two-cell, three-period cube; no execution or readback here.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> createTransientView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'values'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">6</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> createTransientView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'transposed'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">6</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> contributor</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCubeLayoutTranspose</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values, output, from: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'cell-major'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, cellCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, periodCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(contributor);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> compiled</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">compileAsync</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> description</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> describeGPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(compiled, {graph, sourceText: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">compiled.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">destroy</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span></code></pre>
<p>Automatic descriptions use facts captured by the selected kernel's successful compilation, so
unused same-ID declarations cannot replace its source, dispatch or bindings. Custom nodes without
compiled records contribute only attributable published metadata; unknown facts remain absent.
The table is keyed weakly by graph and node ID. A graph builder supports one compilation; standalone
node inspection before or after it cannot replace records captured from the selected graph callbacks.
A graph that never calls <code>recordWGSLKernelNodes</code> skips analysis kernel recording. Request public
kernel metadata at compilation to inspect the layouts published by analysis builders and luma.gl primitives.</p>
<p>Dependency edges are inferred in scheduled order from declared resource usage. Buffers are tracked
as whole resources. Textures are tracked by overlapping mip, array-layer and aspect ranges,
including attachment reads. Incomplete texture declarations can yield conservative edges.
Without an operation name, a workload retains its nonzero numeric fields and any supplied
variant. Preflight represents omitted numeric fields as zero, so explicit zero bounds also
appear as unknown in anonymous workloads. If no fields remain, the workload entry is absent.
A command count alone leaves the invocation bound unknown. <code>describeGPUCommandGraphEncoding(stats, props)</code>
describes the realized passes of one encoding. Per-node pass membership is not published by
luma.gl, so it is inferred; when that disagrees with the pass count, each compute node is listed in
its own pass and the graph is marked <code>passGrouping: 'unknown'</code>. Pass ids <code>pass-&#x3C;n></code> number compute
and render passes in one encoded order (copies are separate <code>copy-&#x3C;id></code> nodes), so in a mixed graph
<code>n</code> is not the compute-pass index that <code>getGPUCommandGraphPassIndices</code> returns.</p>
<p><code>createGPUComputationRecord</code> accepts graphs directly or <code>{graph, sources}</code> descriptions. It fills
empty axes, refs, decisions, and choices. Sources with the same id are merged; different retained
text for one id throws. Matching refs merge defined fields while preserving the first ref’s pipeline
metadata; adding text never replaces its entry point or constants. An entry without text does not
erase retained text, and bare graphs retain the metadata supplied through top-level source refs.
Record construction copies the declared <code>backend</code>, <code>variant</code>, <code>vendor</code>, <code>architecture</code>, and
<code>description</code> fields from the adapter and drops extra fields.</p>
<p><code>getGPUComputationRunId</code> returns deterministic <code>run-&#x3C;8 hex></code> comparison/permalink identity from
ordered graph and node ids, those five adapter fields, dataset version, seed, <code>parameters</code>, choice
stage/name/value triples, <code>implementationRevision</code>, and <code>dependencyRevision</code>. Parameter key insertion
order does not matter. Supply all per-frame scalar settings in <code>parameters</code> and identify changed input data with
<code>datasetVersion</code>; buffers are not read or hashed. The default implementation revision is
<code>analysis-2026-11-18-review-1</code>; callers should pass their application/source revision and change it after
correctness fixes. The library default must advance when library fixes invalidate old comparisons.
New captures also record <code>dependencyRevision</code>, defaulting to the concrete integration target
<code>@luma.gl/graph@10.0.0</code> from <code>dev-docs/release-package.md</code>. This is a source-controlled
revision, not a runtime dependency lookup or the accepted peer range. It does not detect a supported
peer upgrade in the capturing application: changing only the resolved graph package does not
automatically change this default or its hash. Supply <code>dependencyRevision</code> for the actual capturing
build until resolved graph revision metadata is available through a public upstream API or build
integration; the integration-target fallback alone does not establish execution provenance.
Use an exact package version or commit for the supplied revision. Both record construction and the standalone ID helper include this revision in the hash;
an explicit <code>runId</code> is preserved. Legacy <code>/1</code> records without the field remain readable. A supplied
revision must be a nonempty string.
These expanded hash inputs change default IDs from earlier records. Pass <code>runId</code> explicitly to
retain an existing permalink when appropriate; the id does not hash every field of the record.</p>
<p>Parameter and choice values accept strings, booleans and finite numbers only. Nested values,
NaN and infinities are rejected before hashing (even with an explicit runId) and when loading a
record. Numeric seeds must also be finite. Construction copies adapter fields, choices (including
alternatives), parameter maps and graph/node identities so editing caller inputs for a later run
cannot change an earlier execution's identity data. S2 lenses retain the full scalar choice map as
parameters, including settings omitted from display templates.
S3 declared guard metadata is supplied as presentation choices before record construction.
Readback observations, including conservation sums and island counts, are stored in graph attributes
and do not mutate identity-bearing choices. Spatial guards read both sources. The public lens
decoder validates identity values at its decoded-envelope boundary, like the core validator.</p>
<p><code>createGPUComputationRecord</code> also assigns a fresh UUID <code>executionId</code> for each call. Repeated
executions with identical comparison inputs have the same <code>runId</code> and different <code>executionId</code>s.
<code>createdAt</code> defaults to the current ISO timestamp. Supply both <code>createdAt</code> and <code>executionId</code>
explicitly for reproducible fixtures; creation time is not the execution join key.</p>
<p><code>validateGPUComputationRecord</code> accepts unknown JSON data and returns <code>{valid, issues}</code> without
throwing. Issues contain a level, field path, and message. It checks references, loop bounds,
resource lifetimes, and required structure. Missing compiled resources, unbound formula symbols,
and mappings attached to unknown relations produce warnings.
An omitted compiled resource inventory produces a warning; when an inventory is supplied, every
node <code>reads</code> and <code>writes</code> reference must name a resource in it. An unlisted resource is an error.</p>
<h2 id="sidecars-and-observer-effects">Sidecars and observer effects</h2>
<p><code>createGPUComputationMetrics({runId, executionId, graph, timing, encoding})</code> converts a timing report to
metrics with <code>timebase: 'ns'</code> for nanosecond fields or <code>'ms'</code> when any node carries
<code>gpuStartTimeMilliseconds</code>, the published form. GPU timestamps are relative to the earliest begin timestamp in
that report. A finite nonnegative <code>gpuTimeMilliseconds</code> is retained as optional node <code>gpuTimeMs</code>,
always in milliseconds regardless of the endpoint timebase. Measured zero is retained; absent or
invalid duration measurements are omitted. A duration alone does not invent begin/end timestamps.
Nodes without timing keep their CPU encode time. Conditional outcomes distinguish executed,
skipped, and GPU-gated indirect work. The helper does not read timestamps from the GPU.</p>
<p><code>submitGPUCommandGraphWithTimings(device, compiled, encodeOptions, {timestamps?})</code> encodes and
submits once. When the device has <code>timestamp-query</code> (and <code>timestamps</code> is not false) it profiles
every pass through the command encoder's public <code>timeProfilingQuerySet</code>; <code>readTimings()</code> then
returns the published timing report for <code>createGPUComputationMetrics</code> and frees the query set.
Without timestamps <code>timestamped</code> is false and <code>readTimings()</code> resolves to <code>undefined</code>, so a record
states no timing rather than zero.</p>
<p>The helper owns the query set through encoder creation, encoding, submission and encoder
disposal. If any of these operations throws, the helper attempts to release the query set before
propagating the error. If the query set remains live, the next timed submission on the same
device retries its release before allocating a replacement. When more than one operation fails,
the <code>AggregateError</code> exposes the first error as <code>cause</code> and lists failures in order in <code>errors</code>.
An encoder disposal error can occur after the device has received the commands. Once the helper
returns, call either <code>readTimings()</code> or <code>destroy()</code> to release the query set.</p>
<p>A metrics sidecar captured on a device with <code>timestamp-query</code> therefore holds device- and
run-specific timings, and a re-capture is not byte-identical. The varying fields are, per node of
<code>nodes</code>, <code>gpuBegin</code> and <code>gpuEnd</code> (relative to the earliest begin of the report, in the sidecar's
<code>timebase</code>, <code>'ms'</code> when the timing report is in milliseconds and <code>'ns'</code> otherwise),
<code>gpuTimeMs</code> (an independent millisecond duration when measured) and <code>cpuEncodeMs</code>, together with
<code>encoding.timestamped</code>, which is <code>true</code> only when the timestamps were written. Compare records by their graph, captures and counters, and treat these fields as
measurements rather than as reproducible content.</p>
<p>The required <code>encoding</code> flags describe observer effects: <code>coalesced</code>, <code>timestamped</code>, <code>taps</code>, and
<code>lensTwin</code>, plus optional retained resource ids. Per-node timestamps disable compute-pass
coalescing. Retention and taps can also change memory use and scheduling. Compare measurements
with these differences visible.</p>
<p><code>createGPUComputationCaptures({runId, executionId, snapshots, stamps, replays})</code> fills omitted arrays
with empty arrays. Captures contain caller-supplied values, component counts, key spaces, and readback or
replay provenance. This helper performs no readback or replay.</p>
<p>The <code>single-ring-polygons</code> capture kind draws single-ring polygons (one closed exterior ring per row,
holes not carried).
The <code>offsetsCapture</code> names the capture containing one starting vertex offset per polygon plus
the final end offset.</p>
<p><code>validateGPUComputationSidecars(record, {metrics, captures})</code> checks schemas, run identity, graph
and resource references, timestamp order, and whole component counts. If a capture omits its graph,
all resource and node references must resolve together to exactly one graph; ambiguous references
require an explicit graph. <code>resolveGPUComputationCaptureGraph(record, capture)</code> returns that graph,
or <code>undefined</code> for missing, ambiguous or contradictory references, without modifying the capture.
Capture IDs must be unique across snapshots, stamps and replays. Capture ID, name and provenance
are required, components must be a positive integer when supplied, and legacy null lanes are rejected.
Timing endpoints must be finite and ordered. Metrics construction omits invalid endpoint pairs and
chooses its origin from accepted pairs, preserving independent measurements and measured-zero durations.
Copy both <code>runId: record.runId</code> and <code>executionId: record.executionId</code> into every sidecar for a new
record. A missing execution id on only one side, or different execution ids, is an error even when
run, graph and node ids match. Legacy <code>/1</code> pairs with both execution ids absent remain accepted
using structural identity only; this cannot establish that they came from the same execution.
The <code>/1</code> schema identifiers remain unchanged for these additive fields and the <code>unknown</code> ownership
value. Old readers must accept the extended ownership union before consuming new descriptions.
Lens scenario harnesses copy both ids into captures and timings. Lens serialization, loading and
pure view contexts, plus website extraction, also reject mismatched execution identity before
displaying results. Scalar settings in spatial scenario choice maps are passed as <code>parameters</code>;
other harnesses include their declared choice values in the deterministic run hash.</p>
<p>For lossless capture persistence, use the public codec rather than <code>JSON.stringify</code> on typed arrays:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  createGPUComputationCaptures,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  serializeGPUComputationCaptures,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  deserializeGPUComputationCaptures,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUComputationRecord</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/computation-record'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> record</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUComputationRecord</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// The execution whose result was read back.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> captures</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> createGPUComputationCaptures</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  runId: record.runId,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  executionId: record.executionId,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  snapshots: [{</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'finite-and-missing'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, name: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'result'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, graph: record.graphs[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">].id,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    elementType: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'f32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, values: Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">NaN</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), provenance: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'gpu-readback'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> saved</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> serializeGPUComputationCaptures</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(captures);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> loaded</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> deserializeGPUComputationCaptures</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(saved);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> loaded.snapshots[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">].values;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (values.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">length</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> !==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Expected exactly two captured values'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">Number.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">isFinite</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(values[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">||</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> values[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Expected finite result 2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">Number.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">isNaN</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(values[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">])) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Expected a missing result (NaN)'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span></code></pre>
<p>The JSON wire format keeps explicit <code>elementType</code>, <code>b64:</code> little-endian 32-bit bytes, and
<code>valueCount</code>. It preserves typed-subarray byte windows, NaN payload bits and signed zero, including
arrays from another JavaScript realm. Loading also accepts older numeric arrays and the established
f32 tokens <code>"NaN"</code>, <code>"Infinity"</code> and <code>"-Infinity"</code>; null lanes and invalid integer lanes are rejected.</p>
<p>Raster geometry can include <code>affine: [a,b,c,d,e,f]</code>, mapping column/row coordinates to
<code>x = a*column + b*row + c</code>, <code>y = d*column + e*row + f</code> in <code>coordinateModel</code>/<code>unit</code> units.
<code>pixelInterpretation: 'area'</code> (default) samples cell centres at <code>(column+0.5,row+0.5)</code>;
<code>'point'</code> samples integer indices. <code>frameId</code> identifies the coordinate frame and <code>crs</code> the CRS
(for example <code>EPSG:3857</code>). Affine placement overrides scalar placement. Older square, axis-aligned
rasters use <code>[cellSize,0,originX,0,rowStep,originY]</code>, with cellSize default 1 and rowStep negative
for default southward rows, positive for northward rows. An omitted origin is
<code>[0,shape[1]*cellSize]</code> for southward rows and <code>[0,0]</code> for northward rows. Thus shape <code>[1,2]</code>,
cellSize 3 and omitted origin have first-cell centre <code>[1.5,4.5]</code>. The helper
<code>getGPUComputationRasterSamplePosition(geometry,column,row)</code> resolves these conventions. Consumers
must compare effective sample placement, frame/CRS identity and interpretation before subtracting
rasters, and must render the affine placement when present.</p>
<p>Kernel bindings have two coordinate systems: <code>elementOffset</code> is the shader-relative element prefix
inside an aligned binding window; optional <code>bindingByteOffset</code> and <code>bindingByteLength</code> describe that
window in graph-resource bytes. Three-u32 views starting at bytes 8 and 264 therefore have window
offsets 0 and 256, lengths 20 and element prefixes 2. Window offsets must be 256-byte aligned,
window lengths positive, and windows must fit known logical resource byte lengths. Historical records
may omit the byte-range fields.</p>
<h3 id="declared-storage-and-explicit-transfers">Declared storage and explicit transfers</h3>
<p>Import <code>GPUComputationByteLedger</code> from <code>@luma-contributors/analysis/computation-record</code>.
Construct it with <code>new GPUComputationByteLedger({allocations, nodes, declaredTransfers})</code>.
Use <code>compiled.preflight.nodes</code> for a compiled luma.gl graph, or supply node declarations with
the same resource shape. For each backing allocation, supply a unique <code>id</code>, <code>byteLength</code>, and
<code>kind</code> of <code>'resident'</code> or <code>'transient'</code> (scratch). Use <code>buffers</code> to name logical aliases and
declare their offsets and lengths within the backing. If <code>buffers</code> is omitted, the allocation id
names a logical buffer spanning its full capacity. Declare every buffer referenced by a node or
transfer. The caller supplies allocation identities and any known scratch reuse.</p>
<p><code>ledger.getAccounting()</code> returns the declared totals before submission. Graph totals count each
supplied backing once, including transfer-only backings. Per-node <code>residentBytes</code> and
<code>transientBytes</code> count each referenced backing once for that node. <code>viewBytes</code> is the union of
the node's declared spans in backing coordinates, summed across its backings. A zero-length view
adds zero view bytes. A strided view contributes its enclosing span, including gaps. Nodes with
omitted resource metadata have no byte entry. Resource kinds are <code>'buffer'</code>, <code>'texture'</code>, and
<code>'external-texture'</code>. Only buffer resources contribute bytes, and each buffer resource requires
an explicit <code>byteLength</code>.</p>
<p>Pass <code>byteAccounting: {ledger, observedTransfers}</code> to <code>createGPUComputationMetrics</code>. A successful
readback of twelve payload bytes at offset eight in the logical buffer named <code>output</code> would add
<code>{direction: 'readback', buffer: 'output', byteOffset: 8, byteLength: 12}</code> to <code>observedTransfers</code>.
Supply one range per operation. Repeated transfers of the same range each contribute their byte
length. Device-to-device copies contribute their declared buffer spans to node storage accounting.
<code>declaredTransfers</code> and <code>observedTransfers</code> report independent upload and readback totals for
planned and caller-reported successful host operations. Omit a list for unavailable evidence or
supply an empty list for a known zero.</p>
<p>Byte counts and offsets are nonnegative safe integers. Logical aliases must fit their backings.
Node and transfer ranges must fit their logical buffers. Repeated transfers can exceed backing
capacity in aggregate. Zero declared storage permits only zero transfer bytes.
<code>validateGPUComputationSidecars</code> checks the reported counts and the node ids against the metrics
sidecar's graph.</p>
<p>The optional <code>byteAccounting</code> field uses the existing metrics schema. <code>toChromeTraceEvents</code> puts
per-node counts in <code>args.byteAccounting</code> on timed events and the full accounting, including untimed
nodes, in <code>metadata.byteAccounting</code> with the metrics sidecar's graph id. With several measurements,
this metadata is an array in input order with <code>null</code> at positions that lack accounting. The
metadata field is omitted when all measurements lack accounting.</p>
<p>The ledger covers supplied buffer declarations and explicit host transfer payloads. The caller
performs any upload or readback. Driver padding, hidden staging allocations, measured device
high-water marks and inferred graph-wide liveness are outside the ledger.</p>
<h2 id="snapshots">Snapshots</h2>
<p><code>GPUSnapshotArena</code> and <code>GPUSnapshotTap</code> capture intermediate values without graph hooks.
<code>new GPUSnapshotArena(device, {id, slots, capacity, maximumByteLength})</code> allocates one
<code>MAP_READ | COPY_DST</code> buffer. Each slot declares <code>name</code>, <code>byteLength</code>, <code>elementType</code>, and optional
<code>components</code>. <code>encodeSnapshot(encoder, sources, label?)</code> copies all slots to frame <code>count</code> and
returns that frame index. Sources are <code>{buffer, byteOffset?}</code> by slot name. Sizes and offsets must be
multiples of four. Missing sources, exhausted capacity, and an exceeded byte budget throw errors
naming the arena. The default byte budget is 64 MiB; decimate map-scale histories.</p>
<p>Allowed slot element types are <code>f32</code>, <code>i32</code> or <code>u32</code>, decoded as Float32Array, Int32Array or
Uint32Array respectively. Unknown element types reject before allocation. The arena copies and
freezes the descriptors and their array at construction: descriptor order and slot properties
are immutable, so later caller edits cannot relabel captured words.
Slot names are arbitrary strings; <code>sources</code>, <code>resources</code> and <code>keySpaces</code> are own-property
dictionaries keyed by those names. An inherited source is treated as missing and rejected;
inherited optional resource/key-space metadata is omitted, including inherited getters and names
such as <code>constructor</code> or <code>toString</code>. Explicit own entries with those names remain supported.</p>
<h3 id="gpusnapshottap"><code>GPUSnapshotTap</code></h3>
<p>A <code>GPUSnapshotTap</code> is an ordinary copy node of the published <code>GPUCommandGraph</code>. Add it right after
the node it observes, because resource hazards follow authoring order. The observed buffers need
<code>Buffer.COPY_SRC</code> usage. At construction, <code>views</code> keys must equal the arena slot names. Each data
view must be packed (<code>byteStride === rowByteLength</code>) with a four-byte-aligned offset, and the
slot's byte length must not exceed <code>view.length * view.rowByteLength</code>. A smaller slot captures a
packed prefix; it never extends into neighbouring storage. Whole-buffer handles start at zero and
must have at least the slot's byte length. The tap snapshots the props and view map at construction;
The tap retains each validated buffer handle and byte offset independently of the caller's view
object; later in-place edits to that object's shape cannot change a copy range. GPU buffer contents
remain live inputs. Direct arena calls still check
copy ranges against their backing buffers. Taps end compute-pass coalescing, so state them in
<code>GPUComputationEncodingFlags.taps</code> and do not present timings of a tapped run as production timings.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUSnapshotArena, GPUSnapshotTap} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/computation-record'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Reuse the 1,024-word view already written by the producer node \`relax\` in this graph.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Its buffer has COPY_SRC usage. Do not import that physical buffer a second time.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> residualView</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> arena</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSnapshotArena</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'residual'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  slots: [{name: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'residual'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, byteLength: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4096</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, elementType: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'f32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  capacity: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">8</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSnapshotTap</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'tap-residual'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, arena, views: {residual: residualView}, afterNode: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'relax'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<p>Submit all retained frames before calling <code>read({graph, resources, keySpaces})</code>. The
first read permanently seals capture, checkpoints, submission marking and discard, even if mapping
fails. Concurrent reads share one in-flight mapping of the populated byte prefix
<code>(0, count * frameByteLength)</code>; successful bytes are cached. A later read can retry after rejection,
including a synchronous mapping error or truncated readback, without reopening reservations.
Empty byte ranges are not mapped (no frames, or zero bytes per frame).
Each read returns independent typed-array copies with <code>gpu-readback</code> provenance and ids <code>&#x3C;arena>-&#x3C;slot>-&#x3C;frame></code>;
mutating one returned capture cannot change the cached bytes or another read's values.
Labels accept <code>iteration</code> (defaults to frame index), <code>afterNode</code>, and <code>label</code> (stored as capture
<code>meaning</code>). Call <code>destroy()</code> after reading; returned values remain valid. <code>createGPUComputationCaptures</code>
turns the read snapshots into the captures sidecar.</p>
<p>An encoder can reserve frames without being submitted, including through <code>GPUSnapshotTap</code> during
graph encoding. Those reservations are not observations. Call <code>arena.checkpoint()</code> before encoding
cancellable work, then <code>arena.discard(checkpoint)</code> to remove only the unsubmitted suffix, including
tap reservations. Earlier submitted frame numbers remain valid. The discarded encoder must never
subsequently be submitted, because its pending copies could overwrite reused frame slots.</p>
<p>Call <code>arena.markSubmitted()</code> immediately before submission to protect the entire contiguous
reserved prefix, including in-flight frames, from discard. Only mark a prefix whose encoders will
all be submitted. A failed submission leaves that prefix protected; it cannot be reused by discard.
When later encoders already have reservations, use <code>arena.markSubmitted(endCheckpoint)</code> to protect
only the earlier contiguous prefix. Take that end checkpoint after encoding the earlier prefix
and before reserving the later frames. Neither submission nor discard can split an encoder's
reservations; submitted or discarded encoders cannot reserve more frames. The arena does not
detect arbitrary device submissions: marking the prefix is the caller's responsibility.
<code>count</code> includes unsubmitted reservations until they are discarded.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUSnapshotArena} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/computation-record'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> arena</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSnapshotArena</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> compiled</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Awaited</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ReturnType</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'compileAsync'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> keepFrame</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> boolean</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Application decision for this encoding.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> checkpoint</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arena.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">checkpoint</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> encoder</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> device.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createCommandEncoder</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">try</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  compiled.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">encode</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(encoder, {parameters: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">undefined</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Taps may reserve several frames.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">catch</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (error) {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  arena.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">discard</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(checkpoint);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  throw</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> error; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// This encoder is permanently abandoned.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (keepFrame) {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  arena.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">markSubmitted</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  device.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">submit</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(encoder.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">finish</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">());</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">else</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  arena.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">discard</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(checkpoint); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Never finish/submit this encoder afterward.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>For example, reserve two encoders but submit only the first prefix initially:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUSnapshotArena} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/computation-record'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> arena</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSnapshotArena</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> compiled</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Awaited</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ReturnType</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'compileAsync'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> earlierEncoder</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> device.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createCommandEncoder</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">compiled.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">encode</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(earlierEncoder, {parameters: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">undefined</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> endCheckpoint</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> arena.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">checkpoint</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> laterEncoder</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> device.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">createCommandEncoder</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">compiled.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">encode</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(laterEncoder, {parameters: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">undefined</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">arena.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">markSubmitted</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(endCheckpoint);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">device.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">submit</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(earlierEncoder.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">finish</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">());</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Abandon laterEncoder permanently; its suffix alone is still discardable.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">arena.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">discard</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(endCheckpoint);</span></span></code></pre>
<p>For example, after submitted frame 0 holds 13, discarding an unsubmitted tap reservation at
frame 1 removes it from the eventual read. A subsequent submitted value 15 reuses frame 1;
the readable history is <code>[13, 15]</code>, with frame 0 unchanged. Use a checkpoint for each arena touched
by the encoder. This supports suffix cancellation, not removing arbitrary frames from its middle.
Destroying the arena also loses unread submitted frames, including those before the cancelled
suffix. Only independent capture copies already returned by an earlier read remain valid.</p>
<h2 id="gputransfermask"><code>GPUTransferMask</code></h2>
<p><code>new GPUTransferMask({id, source, relation, target, mode?})</code> transfers a GPU selection without
readback. Add it with <code>graph.add(mask)</code>.
The two nodes, <code>&#x3C;id>-clear</code> and <code>&#x3C;id>-scatter</code>, clear the target and scatter selected source keys.
All bindings take <code>GraphDataView&#x3C;'uint32'></code>. The views must be packed, and the target must use
storage separate from source and relation.</p>
<ul>
<li><code>{layout: 'index', targets}</code> maps source key <code>i</code> to <code>targets[i]</code> and requires
<code>relation.targets.length === source.length</code>. <code>target.length</code> is the size of the destination key space;
it can differ from the source length. For example, six source flags and six relation target indices
can write a two-word destination mask. <code>0xffffffff</code> means no target; all indices outside the
target mask are ignored.</li>
<li><code>{layout: 'csr', offsets, neighbors}</code> maps source key <code>i</code> to
<code>neighbors[offsets[i]..offsets[i + 1])</code>. Offsets have <code>source.length + 1</code> entries. Use one entry
per source-to-target pair when counting selected keys; duplicate entries count separately.</li>
</ul>
<p>Nonzero source flags are selected. <code>mode: 'any'</code> (the default) writes one to every reached target;
<code>mode: 'count'</code> counts selected incoming relation entries using atomic addition. Both modes use
bounded three-dimensional dispatch. Nodes declare resource hazards and a <code>GPUTransferMask</code> workload
with variant <code>&#x3C;layout>-&#x3C;mode></code>. Pass a <code>recorder</code> to add operator attributes and hashed WGSL source
refs; <code>GPUComputationRecorder({sourceText: true})</code> additionally retains shader text.</p>
<p>Construction accepts only <code>mode: 'any'</code> or <code>'count'</code>; omission (<code>mode === undefined</code>) defaults to
<code>'any'</code>. <code>relation.layout</code> must be <code>'index'</code> or <code>'csr'</code>; there is no default layout, and the matching
relation views are required. Null, empty strings and other unknown values reject before graph authoring,
without allocating GPU work. Selector errors name the prop, accepted values and the received value.
The mode and relation descriptor fields are captured at construction, preserving the GPU view and
buffer identities; later edits to the caller's relation map cannot switch the authored layout.</p>
<h2 id="exports">Exports</h2>
<ul>
<li><code>toChromeTraceEvents(record, metrics, {flows})</code> returns Chrome Trace Event JSON for Perfetto.
It rejects mismatched run/execution ids before joining timings, including missing-vs-present
execution identity; matching legacy pairs remain supported.
Events use microseconds even though <code>displayTimeUnit</code> is <code>ns</code>. Namespace depth selects a thread.
RAW dependencies become flow pairs by default. Counter series use the earliest timestamp of a
matching loop iteration when the series axis is <code>iteration</code> or the loop id. If no such timestamp
exists, the counter event uses timestamp zero. Metadata includes the schema, run id, execution id
when present, adapter, and encoding flags. With several metrics sidecars, adapter and encoding metadata are arrays in
input order, and each sidecar retains its relative time origin.</li>
<li><code>toModelExplorerGraph(record)</code> returns one Model Explorer graph per form, with namespaces,
incoming dependencies, and string attributes.</li>
<li><code>toGraphvizDOT(record, {graph, includeResources})</code> returns monochrome DOT. It selects the last
graph by default. Namespace segments become nested clusters. Optional note nodes show resources.</li>
<li><code>printGPUComputationGraph(graph)</code> and <code>printGPUComputationRecord(record)</code> produce deterministic
text for golden tests and logs. Their text formats are not an API promise.</li>
</ul>
<p>All exporters preserve deterministic ordering and add no measurements or GPU work. Serialize the
Chrome trace object as JSON and load it into Perfetto. Serialize the Model Explorer collection
inside the collection array expected by its JSON loader.</p>
<h2 id="production-cost">Production cost</h2>
<p>Recording is opt-in. Graphs built without a <code>GPUComputationRecorder</code> add no nodes, passes,
allocations, per-node metadata objects, or string building. The pure helpers on this page run only
when the application calls them. Timestamp collection, snapshots and taps remain explicit choices.</p>`};export{e as default};