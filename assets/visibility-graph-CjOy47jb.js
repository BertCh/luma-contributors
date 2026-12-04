var e={slug:`api/gpu-network/visibility-graph`,title:`Visibility graph and network centrality`,html:`<h1 id="visibility-graph-and-network-centrality">Visibility graph and network centrality</h1>
<h2 id="addvisibilitygraphrecipe"><code>addVisibilityGraphRecipe</code></h2>
<p>CSR visibility supports budgeted exact all-source metrics or deterministic sampled estimates via
<code>metricsMode: 'auto' | 'exact'</code>. Auto uses all sources when lane divisibility, binding bytes and the
32,768-command recipe budget fit. Otherwise it chooses the largest feasible sample up to 32 pivots
(or <code>laneCount</code> when larger), respecting whole batches. Explicit pivot counts and exact mode never
silently fall back. Sampled maximum depth
is a lower bound. <code>status.approximation</code>, overflow and convergence are separate statuses; explicit exact
rejects an insufficient budget.</p>
<p>Before adding work, call the side-effect-free preflight through the public network entry:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {addVisibilityGraphRecipe, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUNetworkVisibilityGraphCSRProps}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> csrProps</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNetworkVisibilityGraphCSRProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> plan</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> addVisibilityGraphRecipe.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getExecutionPlan</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, csrProps);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// plan.route: 'exact' | 'sampled'; plan.pivotCount and plan.laneCount</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// plan.bindingBytes: adjacency and network metric scratch bytes per binding</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// plan.estimatedCommandNodeCount: conservative total adjacency + metric command budget</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> result</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addVisibilityGraphRecipe</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, csrProps);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// result.provenance.executionPlan records the same resolved plan.</span></span></code></pre>
<p>Preflight validates adjacency storage as well as network scratch against the supplied device,
without adding nodes, declaring buffers or allocating GPU resources. The CSR-only preflight rejects
other modes and validates every supplied scalar status port before graph mutation. It returns
<code>feasible: true</code> on success and throws an explanatory validation error on refusal.</p>
<p>For a catalog method picker, <code>addVisibilityGraphRecipe.executionPlanner.getExecutionPlan(csrProps, graph)</code>
implements <code>GPUAnalysisExecutionPlanner</code> with a boolean <code>feasible</code>, route constraints and an array of
accuracy implications. This additive adapter uses the same selection logic; the ordinary preflight
retains its descriptive <code>accuracyImplications</code> string. <code>bindingBytes</code> includes the adjacency grid,
query partitions and padded obstacle BVH as well as centrality and integration scratch.</p>
<p><code>pivotSelection: 'systematic'</code> selects viewpoint row
<code>floor(i * positions.length / pivotCount)</code> for pivot row <code>i</code>; <code>'caller'</code> uses the resident
<code>pivotNodes</code> view. Explicit <code>laneCount</code> must divide <code>pivotCount</code>. If no automatic sample fits,
the error identifies the smallest candidate and its failed constraint. Decreasing
<code>maximumIterations</code> may fit more work but can leave the runtime convergence status unset.</p>
<p>Network-specific contracts are <code>GPUNetworkVisibilityGraphCSRProps</code>,
<code>GPUNetworkVisibilityGraphCSROutput</code> and <code>GPUNetworkVisibilityGraphCSRStatus</code>.</p>
<p>Use <code>output</code> for caller-owned CSR destinations, including both adjacency fields such as <code>degree</code>
and network fields such as <code>metrics</code>. The returned fields retain the exact caller view identities.</p>
<p>{/* lens:addVisibilityGraphRecipe */}</p>
<p>The <code>@luma-contributors/analysis/gpu-network</code> recipe composes indexed visibility with
batched pivot centrality in <code>mode: 'csr'</code>. Three collinear observers at unit spacing
and a visibility radius of 1.1 form a path: degree is <code>[1, 2, 1]</code>, betweenness is
<code>[0, 1, 0]</code>, and closeness is <code>[2/3, 1, 2/3]</code>. The wall lies outside their sight lines.
All three observers are pivots, so approximation is zero. Four directed CSR slots
store the two undirected links without overflow.</p>
<p>The spatial <a href="/luma-contributors/docs/api/gpu-spatial-analysis/urban-ecology-lenses">urban-morphology recipe</a>
provides adjacency and degree only in CSR mode; its dense reference mode retains
all-source metrics. Import the network recipe for CSR betweenness, pivot closeness
and reached counts. With fewer pivots, betweenness is scaled by node count divided
by pivot count, closeness follows pivot order, and approximation is one. Capacity,
candidate overflow, invalid input and convergence remain separate status fields.
An invalid viewpoint gets an empty CSR row and the rest of the adjacency is published, while
every centrality and integration metric is NaN as long as <code>status.invalidCount</code> is not zero.
Invalid pivots (out of range or repeated) withhold the whole adjacency.</p>
<p><a href="/luma-contributors/lens/gpu-network.visibility-graph-recipe">View visibility graph recipe (result)</a></p>
<p><a href="/luma-contributors/lens/gpu-network.visibility-graph-recipe">View visibility graph recipe (graph)</a></p>`};export{e as default};