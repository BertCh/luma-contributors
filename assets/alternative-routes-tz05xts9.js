var e={slug:`api/gpu-network/alternative-routes`,title:`Alternative routes`,html:`<h1 id="alternative-routes">Alternative routes</h1>
<p><code>GPUAlternativeRoutes</code> finds up to <code>routeCount</code> shortest simple <strong>edge</strong> paths for each
source/target query. Construction records a GPU command graph; routing, queue control and
output publication stay on the GPU. It does not read results back to choose a CPU fallback.</p>
<p>The search is uniform-cost best-first search over simple path prefixes. A binary min heap
in GPU storage orders prefixes by accumulated float32 cost, then by lexicographic CSR edge
sequence (a proper prefix sorts first). With nonnegative weights a prefix is a lower bound
on every extension, including under float32 rounding. Therefore each destination removed
from the heap is the next requested route, and the search can stop after <code>routeCount</code>
destinations without enumerating all more expensive routes. The heap is per query; queries
run independently. This is not Yen's algorithm and has no polynomial worst-case bound.</p>
<ul>
<li>Directed CSR topology; parallel CSR edges are distinct routes.</li>
<li>No repeated vertices, even through zero-cost cycles or self loops.</li>
<li>Equal-cost routes use CSR edge sequence order, independent of heap insertion order.</li>
<li>Negative, NaN and infinite weights and out-of-range neighbors are impassable on both backends.
GPU also rejects float32-overflowed accumulated sums. No negative-weight guarantee is offered.</li>
<li>Invalid source/target IDs return zero routes with <code>complete = 1</code>. Source equals target
returns exactly the singleton vertex route, with cost zero and no edges.</li>
<li>Path capacity is <code>nodeCount</code> vertices per output route; simple paths always fit. The last
edge slot and all unused slots contain <code>0xffffffff</code>; missing lengths are zero and costs
are infinity. Counts never exceed <code>routeCount</code>.</li>
</ul>
<p>See <a href="/luma-contributors/docs/api/gpu-network/concepts#traversal-phases-limits-and-usable-results">traversal phases, limits and usable results</a>
for phase completion and stopped results.</p>
<p><code>maximumExpansions</code> (default 100,000, range 1–10,000,000) bounds examined CSR slots per query per encoding.
<code>maximumFrontierSize</code> (default 1,024, range 1–65,536) bounds simultaneous pending prefixes per query.
An examination includes rejected invalid/cyclic edges. Popping a destination does not consume
an examination. If either capacity would be exceeded, the search stops immediately and
sets <code>complete = 0</code> while work remains; it never discards a pending path and continues to claim
completeness. Using the last allowed examination alone is not a stop: the next heap pop may be
the destination and needs no examination.
<code>counts[query]</code> bounds the usable prefix under the backend's arithmetic. GPU orders by accumulated
float32 cost and lexicographic CSR edge sequence. CPU orders by float64 cost, then CSR edge
sequence, and rounds costs to float32 only at publication. Thus CPU routes costing 2^24 and
2^24+1 can publish the same 2^24 payload while retaining their internal cost order. A retained CPU
route with two 2.5e38 edges publishes Infinity; use <code>counts</code> and lengths to distinguish it from
padding. Already published routes remain a sorted, certified prefix in the backend's internal order,
but the requested top-k result is incomplete. Empty incomplete output does not imply
unreachability. <code>complete = 1</code> means either k routes were found or the frontier was exhausted,
so fewer than k routes certifies that no additional admissible simple paths exist.</p>
<p>The CPU function and operation honor explicitly supplied <code>maximumExpansions</code> and
<code>maximumFrontierSize</code> with the same stopping and <code>complete</code> semantics. Omitted CPU budgets
remain unbounded; GPU defaults and device shape caps still apply to the GPU contributor.</p>
<p>Limits remain 256 vertices and 32 requested routes. Heap scratch storage requires
<code>4 * queryCount * maximumFrontierSize * (2 + 2 * nodeCount)</code> bytes, plus
<code>4 * queryCount * (4 + 2 * routeCount)</code> metadata bytes. Construction rejects scratch exceeding
the device's <code>maxStorageBufferBindingSize</code>. The search uses seven storage bindings and two
private node-sized arrays; heap swaps copy a full path record, so queue operations cost
<code>O(nodeCount * log(maximumFrontierSize))</code>. These bounds are not throughput claims. Large
frontiers, many cheap dead ends and zero-cost plateaus can still be expensive. Increasing
capacity does not guarantee completion.</p>
<p>Every execution rebuilds queue state from current GPU endpoints and topology/weights, and
clears outputs. Reusing the compiled graph after weight updates preserves no stale routes.
The direct GPU constructor captures <code>routeCount</code>, search budgets, and topology, query, and output
bindings, including inherited fields. The captured GPU views retain their identity for updates
between executions.
Both operation forms capture search budgets at construction. Mutating the caller's props later
cannot raise <code>maximumExpansions</code> or <code>maximumFrontierSize</code>, including when an operation is lowered
again. Each named getter is read once per construction; the CPU descriptor receives those same
captured values. A two-edge chain constructed with one allowed examination remains incomplete with zero
retained routes after such a mutation.</p>
<p>Independent fixtures are generated by
<a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/oracles/alternative-routes.py"><code>alternative-routes.py</code></a>
using NetworkX 3.5 <code>all_simple_edge_paths</code> on a multigraph, followed by complete cost/CSR-edge
sorting. Dyadic fixture costs have exact float32 sums. Node tests audit generated kernels,
private memory and device binding bounds; queued headless correctness tests compare every route vertex,
edge and cost, ties, zero-cost cycles, multiedges, missing-route padding, queue/budget
truncation, same-graph updates and nonfinite/overflowed costs. These tests do not establish
a broad performance envelope.</p>
<h2 id="reading-retained-routes">Reading retained routes</h2>
<p><code>getGPUAlternativeRoutesOutputLayout({queryCount, routeCount, nodeCount})</code> describes the five
padded columns and per-query <code>complete</code> flags. <code>decodeGPUAlternativeRoutes</code> accepts their typed
arrays, <code>Uint8Array</code> byte readbacks or <code>ArrayBuffer</code> values, including byte subviews. It rejects
partial elements or missing words and returns copies without padding. Query <code>count</code> bounds the
readable retained-route prefix. A zero-query batch returns no query rows or flags.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {computeAlternativeRoutesOnCPU, decodeGPUAlternativeRoutes}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> output</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> computeAlternativeRoutesOnCPU</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  topology: {offsets: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), neighbors: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), weights: Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  sources: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">), targets: Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, {routeCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> decoded</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> decodeGPUAlternativeRoutes</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(output, {queryCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, routeCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, nodeCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">console.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(decoded.queries[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// {count: 0, routes: [], complete: true}</span></span></code></pre>
<p>This query's zero routes are certified independently. A retained prefix can instead have
<code>complete: false</code> when its search budget is exhausted. K-shortest uses a separate batch status;
its decoder does not manufacture per-query certificates from that batch flag.</p>`};export{e as default};