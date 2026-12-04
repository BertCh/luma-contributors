var e={slug:`api/gpu-spatial-analysis/operators-weights`,title:`GPU Spatial Analysis: Spatial weights`,html:`<h1 id="spatial-weights">Spatial weights</h1>
<p>A <code>GPUSpatialWeights</code> is the sparse <code>W</code> that spatial statistics are built on, in CSR form: row <code>i</code>
lists the neighbors <code>j</code> of focus row <code>i</code> and the weight <code>w_ij</code> of each. Producers write it on the
GPU, transforms rewrite it, and the statistics below read it, so one statistic works with any
neighborhood definition. Applications can also upload weights built elsewhere.</p>
<p>See <a href="/luma-contributors/docs/api/gpu-spatial-analysis/spatial-weights-audit">helper conventions and audit coverage</a> for grouping, loss,
dispatch, construction snapshots and row-local/space-time algebra semantics.</p>
<p>Every producer guarantees: <code>offsets</code> holds <code>rows + 1</code> non-decreasing entries starting at 0; row <code>i</code>
occupies slots <code>[offsets[i], offsets[i + 1])</code>; neighbor IDs are strictly ascending within a row; a
ordinary self join excludes its own row (<code>w_ii = 0</code>), while explicit self-weight algebra and
uploaded matrices may declare a different diagonal policy; weights are finite and non-negative.
Capacity overflow clamps offsets to <code>neighbors.length</code> and sets an <code>overflow</code> flag on the GPU.</p>
<p>A <code>GPUSpatialWeights</code> is a first-class object, not only buffers. Every producer in this section
(<code>GPUContiguityWeights</code>, <code>GPULatticeWeights</code>, <code>GPUSpatialWeightsTransform</code>,
<code>GPUSpatialWeightsAlgebra</code>, <code>GPUSpatialWeightsTranspose</code>) exposes <code>outputWeights</code>: the caller-owned
views with <code>information</code> (<code>rowCount</code>, <code>transform</code> state <code>'raw' | 'binary' | 'row' | 'double' | 'variance' | 'kernel' | 'symmetric' | 'unknown'</code>, <code>symmetric</code> as <code>true | false | 'unknown'</code> only where
guaranteed, <code>hasSelfWeights</code>, <code>provenance</code> with source, criterion, <code>neighborCount</code>, <code>radius</code> and <code>order</code>) and
<code>status</code> (<code>overflow</code> and, where the producer computes it exactly, <code>requiredCount</code>) attached. Pass
<code>outputWeights</code> to consumers: statistics read <code>information.transform</code> (a <code>'row'</code> W is
re-standardized over the neighbors that remain after masking) and gate on both loss flags.
Uploaded weights may omit <code>information</code>, which reads as <code>'unknown'</code>. <code>validateGPUSpatialWeights</code>
checks on the CPU what it can: view formats and lengths, <code>information.rowCount</code>, the declared
transform and symmetry, and the status formats.</p>
<p><code>describeGPUSpatialWeights</code> retains inherited <code>complete</code>, <code>overflow</code>, <code>candidateOverflow</code>,
<code>iterationLimitReached</code> and <code>converged</code> views when the description omits them or supplies
<code>undefined</code>. Repeating the same evidence view is allowed. The helper rejects replacements and new
loss views whenever the input carries <code>complete</code>, including when the description repeats that
certificate. When supplying a new certificate, include the loss views it accounts for in the same
map. An absent certificate provides no completeness guarantee.</p>
<p>Algebra, transforms and transpose preserve capacity loss and publish <code>outputWeights.status.complete</code>
whenever any input supplies a certificate. The derived certificate is zero if a supplied certificate
is zero or a capacity loss occurred. <code>candidateOverflow</code> reports capacity loss only, including
inherited capacity loss. Supply a separate one-row uint32 <code>output.status.inputIncomplete</code> to read
whether any input certificate was zero on the current submission. Consumers of the derived
weights use <code>outputWeights.status.complete</code>.</p>
<p>The optional <code>spatialContext</code> describes the coordinates and metric used to build the weights;
<code>distances</code> and <code>information.provenance.radius</code> use its length unit. <code>GPUNeighborSearch</code> sets it;
<code>GPUNearestFeatureWeights</code> sets it from the producing join's context passed to the adapter.
Transforms, transpose and algebra propagate the spatial context. Transforms and packed transpose
can forward a single matrix certificate by view identity when it is the only evidence that needs
checking. Algebra checks declared input contexts with <code>assertCompatibleGPUSpatialContexts</code>.
Topology-only producers and uploaded weights may omit the spatial context.</p>
<p>For weighted statistics, a slot is an active neighbor when its weight is
positive, its neighbor ID is below the row count and it is not the row itself. A zero-weight slot is
listed but is not a neighbor. An island is a row with no active slot, whatever slots it lists.</p>
<p><code>GPUSpatialWeightsMinimumSpanningTree</code> uses topology instead: every listed slot is a link,
including reciprocal zero-weight slots. It ignores the weight value and uses attribute
dissimilarity as edge cost. SKATER and REDCAP forest compositions keep that topology-only rule;
zero-weight links must be removed from the CSR if they should not connect forest components.</p>
<p>Uploaded CSR must satisfy the invariants above; consumers do not re-check them (a binary search
over unsorted neighbors silently gives wrong <code>S1</code>, <code>S2</code> and symmetry counts). Run
<code>GPUSpatialWeightsValidation</code> once after upload, read its actual <code>invalidCount</code> before submitting
consumers, and repair violations on the CPU. Sort and resolve duplicate directed pairs according
to their meaning; repair self slots according to the declared diagonal policy, rather than
unconditionally deleting them. See the <a href="#ordered-pysal-upload">ordered PySAL upload</a>.</p>
<p>Capacity grow loop: <code>GPUContiguityWeights</code>, <code>GPULatticeWeights</code> and <code>GPUSpatialWeightsAlgebra</code>
write into one caller-owned <code>output: GPUSpatialWeightsOutput</code>, the CSR views plus
<code>status: {overflow, requiredCount?, candidateOverflow?}</code> (<code>overflow</code> required). Read <code>overflow</code> and
<code>candidateOverflow</code> after submission first. Recover the stage that lost coverage before sizing
final CSR storage: contiguity grows <code>pairCapacity</code> with its <code>getCapacityPlan</code>; higher-order
algebra grows <code>workCapacity</code> when its intermediate frontier overflowed. Algebra has no <code>getCapacityPlan</code>.
When algebra inherits loss from an input, repair and resubmit that upstream operand first;
larger union or other algebra output storage cannot recover omitted operand edges. Both causes
can coexist, so inspect the operands and the intermediate stage. Lattice has no bounded
candidate stage and clears its requested candidate-loss word. Only after the relevant causes
clear may an exact <code>requiredCount</code> size final storage; if final <code>overflow</code> is
nonzero, allocate <code>getGPUSpatialWeightsCapacityPlan({rowCount, capacity, requiredCount: {kind: 'exact', value: requiredCount}}).capacity</code> slots (the required count plus
25 percent headroom, <code>GPU_SPATIAL_WEIGHTS_CAPACITY_HEADROOM</code>) and rebuild. The plan's
<code>estimatedOutputBytes</code> is the bytes of the CSR views at that capacity
(<code>GPU_SPATIAL_WEIGHTS_SLOT_BYTE_LENGTH</code> per slot, plus <code>GPU_SPATIAL_WEIGHTS_DISTANCE_BYTE_LENGTH</code>
with distances, plus the offsets). The contiguity and lattice producers also expose
<code>getCapacityPlan(observation)</code>, which adds their own transient bytes (from the same constants their
<code>getCommandNodes</code> allocates with; the device-dependent gpgpu sort and scan scratch is not included)
and, for contiguity, the intermediate pair stage. Rows past the point of truncation are empty, so
never use weights whose <code>overflow</code> or <code>candidateOverflow</code> is nonzero.</p>
<p>For two triangles sharing an edge, contiguity with <code>pairCapacity: 1</code> and final capacity 2 can
report <code>requiredCount=1, overflow=0, candidateOverflow=1</code>. The complete graph needs two directed
slots. The observed one is only a lower bound: retry the pair stage before accepting or sizing
from it. Submit → inspect candidate loss → retry candidate stage → size from the exact final
requirement → rerun on final overflow.</p>
<p>The generic planner accepts <code>{kind: 'unknown'}</code> or <code>{kind: 'exact' | 'lower-bound' | 'saturated', value}</code> as <code>requiredCount</code>; a numeric value is treated as exact. Its <code>retryStage</code> is <code>'candidates'</code>
for unknown, lower-bound or saturated evidence (final capacity stays unchanged), <code>'final'</code> for
exact evidence exceeding final capacity, and <code>'none'</code> otherwise. For contiguity, pass the readback
to <code>contiguity.getCapacityPlan({requiredCount, candidateOverflow: candidateOverflow !== 0})</code>,
rebuild with <code>pairCapacity: plan.pairs.capacity</code>, and use <code>plan.slots.retryStage</code> to choose the
stage. A missing candidate-loss observation is not a completeness certificate.</p>
<p>Capacity-plan <code>headroom</code> must be finite. Growth headroom saturates at the CSR uint32 limit
<code>0xffffffff</code>; if the exact requirement itself exceeds that limit, the plan returns <code>limited: true</code>
and retains the full <code>estimatedRequiredCount</code>. Split such a matrix into chunks. Nonfinite
fractions are refused; negative finite headroom retains the zero-headroom rule.
With unknown, lower-bound or saturated evidence, <code>limited</code> remains false and capacity stays
unchanged even if the observed lower bound exceeds uint32. Resolve <code>retryStage: 'candidates'</code>
before final sizing. The generic planner takes no device limits: <code>limited: false</code> does not
certify that a GPU allocation or aligned binding fits, candidate coverage, CSR validity or a
complete result. With exact evidence it means only that the final count fits the planner's
uint32 capacity bound. Inspect a producer's candidate-plan <code>limited</code> separately when deciding
whether that stage can grow, then check the actual device binding/allocation limits.</p>
<p><a id="ordered-pysal-upload"></a></p>
<h4 id="ordered-pysal-upload">Ordered PySAL upload</h4>
<p>Keep feature identifiers separate from CSR row indices. Given a PySAL weights object <code>w</code> and
a data frame <code>frame</code> with a <code>value</code> column, align attributes by <code>w.id_order</code> before uploading:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> numpy </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">as</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> np</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">row_ids </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> list</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(w.id_order)</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">assert</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> len</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(row_ids) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> len</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">set</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(row_ids))</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">assert</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> frame.index.is_unique</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">assert</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> len</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(frame) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> len</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(row_ids) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">and</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> set</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(frame.index) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> set</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(row_ids)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">w.transform </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'R'</span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">  # Explicitly choose row-standardized statistical influence.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">values </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> frame.loc[row_ids, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'value'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">].to_numpy(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">dtype</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">np.float32)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">csr </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> w.sparse.tocsr(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">copy</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">True</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">csr.sum_duplicates()  </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D"># Sum only because these entries represent additive influence.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">csr.sort_indices()</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">csr.eliminate_zeros()</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">row_count </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> len</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(row_ids)</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">assert</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> csr.ndim </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 2</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> and</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> csr.shape </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">==</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (row_count, row_count)</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">assert</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> &#x3C;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> row_count </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> 0x</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">ffffffff</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> and</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> csr.nnz </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">&#x3C;=</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> 0x</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">ffffffff</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">assert</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> csr.indptr.size </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">==</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> row_count </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 1</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> and</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> csr.indptr[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">assert</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> csr.indptr[</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">==</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> csr.nnz </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">and</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> np.all(np.diff(csr.indptr) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">>=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">assert</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> np.all(csr.indptr </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">>=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">and</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> np.all(csr.indptr </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">&#x3C;=</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> 0x</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">ffffffff</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">assert</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> np.all(csr.indices </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">>=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">and</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> np.all(csr.indices </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">&#x3C;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> row_count)</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">assert</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> np.all(np.isfinite(csr.data)) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">and</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> np.all(csr.data </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">>=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">source_rows </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> np.repeat(np.arange(row_count), np.diff(csr.indptr))</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">assert</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> np.all(csr.indices </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> source_rows)  </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D"># This upload declares diagonal='forbid'.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">assert</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> values.shape </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">==</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (row_count,) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">and</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> np.all(np.isfinite(values))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">offsets </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> csr.indptr.astype(np.uint32)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">slot_capacity </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> max</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, csr.nnz)  </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D"># GPU CSR views require nonempty physical storage, even for islands.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">neighbors </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> np.zeros(slot_capacity, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">dtype</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">np.uint32)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">weights </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> np.zeros(slot_capacity, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">dtype</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">np.float32)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">neighbors[:csr.nnz] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> csr.indices.astype(np.uint32)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">weights[:csr.nnz] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> csr.data.astype(np.float32)</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">assert</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> np.all(np.isfinite(weights))  </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D"># Catch overflow during the float32 cast.</span></span></code></pre>
<p>Upload <code>offsets</code> as <code>row_count + 1</code> packed uint32 words, <code>neighbors</code> as packed uint32 CSR row
indices, and <code>weights</code> and aligned <code>values</code> as packed float32 words. Declare
<code>information: {rowCount: row_count, transform: 'row', symmetric: 'unknown'}</code> to match <code>'R'</code>;
row normalization need not preserve symmetry. Retain <code>row_ids</code> for joining outputs back to
features. On the four-row chain with row-standardized weights, values <code>[1,2,4,8]</code> give global
Moran I <code>67/230</code>; swapping the middle attributes to <code>[1,4,2,8]</code> gives <code>-101/230</code> despite identical
dimensions and valid CSR. Alignment changes the statistic.
For three islands, offsets remain <code>[0,0,0,0]</code>, with one unused physical neighbor and weight
slot. The terminal offset is still zero; padding adds no edge. All three <code>row_ids</code> are retained
and recoverable as islands. Slot capacity and the live count <code>offsets[row_count]</code> are distinct.</p>
<p><code>w.islands</code> contains feature IDs. For GPU-side discovery, request
<code>GPUSpatialWeightsSummary.output.cardinality</code>, first check all producer loss flags for
completeness, then read cardinality and recover IDs with
<code>[row_ids[row] for row, count in enumerate(cardinality) if count == 0]</code>. An isolate count alone
does not identify the islands.</p>
<p>Duplicate reduction is a domain choice. Offsets <code>[0,2,2]</code>, neighbors <code>[1,1]</code> and road costs <code>[2,3]</code>
give validation flags <code>[4,0]</code> and <code>invalidCount=1</code>. For routing, choose minimum directed cost 2;
for adjacency statistics, use canonical binary influence 1. The statistical CSR is then
offsets <code>[0,1,1]</code>, neighbors <code>[1]</code>, weights <code>[1]</code>, with flags <code>[0,0]</code> and <code>invalidCount=0</code>.
Inverse-cost influence is another explicit policy; travel-cost magnitudes are not implicitly
statistical influence. Resolve duplicates before choosing and applying a statistical transform.</p>
<p>Keep the complete producer port (for example, <code>contiguity.outputWeights</code>) when wiring weights
into a minimum spanning forest, SKATER, REDCAP or Ward. These consumers accept supplied loss
words even when both are zero, read their contents on the GPU on every submission, and suppress
partitions on either loss cause. Forest component labels and region labels become <code>0xffffffff</code>;
forest edge counts and SKATER/REDCAP region counts become zero/unavailable. Forest compact edge status reports
either upstream cause as <code>candidateOverflow</code>, while its <code>overflow</code> describes final edge capacity
only. SKATER cut gains become NaN. Clearing the flags restores ordinary results without rebuilding
the graph. See the <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuspatialweightsminimumspanningtree-gpuskaterregions-and-gpuregionpartitionevaluation">regionalization contract</a>
for the operation and CPU-twin ports.
Forest status is available without compact edges: its packed <code>candidateOverflow</code> word reports
either upstream cause, separately from the attribute <code>invalidCount</code> word. Forest and SKATER lens
captures retain both producer loss flags and refuse a record if either is nonzero. Forest figures
size their edge key spaces and segment captures from the published compact count, including
disconnected graphs, rather than assuming <code>rowCount - 1</code> edges.</p>
<table>
<thead>
<tr>
<th>Producer</th>
<th>Neighborhood</th>
<th>PySAL equivalent</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>GPUNeighborSearch</code></td>
<td>k nearest neighbors or distance band between points</td>
<td><code>KNN</code>, <code>DistanceBand</code>, <code>Kernel</code></td>
</tr>
<tr>
<td><code>GPUContiguityWeights</code></td>
<td>polygons sharing a vertex (queen) or an edge (rook)</td>
<td><code>Queen</code>, <code>Rook</code></td>
</tr>
<tr>
<td><code>GPULatticeWeights</code></td>
<td>regular grid cells</td>
<td><code>lat2W</code></td>
</tr>
<tr>
<td><code>GPUCellWeights</code></td>
<td>shared-edge or H3 grid-disk neighbors within supplied rows</td>
<td><code>Rook</code> at radius 1</td>
</tr>
<tr>
<td><code>GPUSpatialPredicateJoin</code> with <code>weights</code></td>
<td>any predicate join (intersects, within, dwithin, ...)</td>
<td>-</td>
</tr>
<tr>
<td><code>GPUSpatialWeightsAlgebra</code></td>
<td>union, intersection, difference, higher order, self weights, subgraph, block</td>
<td><code>w_union</code>, <code>higher_order</code>, <code>w_subset</code>, <code>block_weights</code></td>
</tr>
</tbody>
</table>
<h3 id="gpucontiguityweights"><code>GPUContiguityWeights</code></h3>
<p>Join Chicago tract polygons that share a vertex (queen) or an edge (rook) into binary neighbour weights.</p>
<p><a href="/luma-contributors/fn/contiguity-weights">View Queen and rook contiguity (result)</a></p>
<p>Polygon contiguity as binary weights. <code>criterion: 'queen'</code> joins features that share at least one
vertex; <code>'rook'</code> joins features that share a ring edge (both endpoints, either direction). Input is
<code>polygons: GPUPolygonGeometryPort</code> (the four-level layout <code>positions</code>, <code>ringOffsets</code>,
<code>polygonOffsets</code>, <code>featureOffsets</code>), with one output row per FEATURE: every ring of every part
counts, holes included, so a multipart feature is the neighbor of anything any of its parts touches,
and parts of one feature are never self neighbors. This is the row space of
<code>GPUZonalStatistics</code> and the points-in-polygons recipe, so points -> counts -> W -> Moran chain on
one feature table without a cast.</p>
<ul>
<li><code>snapTolerance</code> (default 0, exact f32 equality) snaps vertices with
<code>floor((x - origin) / tolerance + 0.5)</code> per axis (from 2^23 steps the float32 quotient is an
integer and is used as it is), where the origin is the first vertex of the data, so the grid
depends on the extent of the data and not on its distance from the coordinate origin. It is the
snap key of <code>GPUCoverageDissolve</code> and <code>GPUCoverageSimplification</code>. This is a grid snap, not a distance test: two vertices closer than the tolerance can
fall in different cells. The extent divided by the tolerance must stay at or below
<code>GPU_CONTIGUITY_WEIGHTS_MAXIMUM_SNAP_CELLS</code> (2^24); pass <code>coordinateExtent</code> to have that checked
at construction.</li>
<li>Exact 64-bit vertex keys, stable radix sorts and run detection; no hashing, so no collisions, and
the output is deterministic and symmetric.</li>
<li>A point shared by <code>m</code> features emits <code>m^2</code> candidate pairs, bounded by <code>pairCapacity</code> (default
<code>GPU_CONTIGUITY_WEIGHTS_PAIR_CAPACITY_FACTOR</code> = four times the neighbor capacity); exceeding it
sets <code>candidateOverflow</code> only. Overflow reports final neighbor-slot loss only. The producer's
outputWeights always exposes both flags, allocating candidate status in the graph if omitted.</li>
<li><code>output.status.requiredCount</code> is exact unless the pair list overflowed (then a lower bound).
<code>getCapacityPlan({requiredCount, candidateOverflow})</code> returns the next <code>slots</code> and <code>pairs</code>
capacities (pairs keep the default ratio and double after a candidate overflow). Pair growth
saturates at <code>0xffffffff</code>; <code>pairs.estimatedRequiredCount</code> retains the uncapped estimate and
<code>pairs.limited</code> reports when that estimate cannot fit. Split the work when limited. The default
pair capacity uses the same cap. <code>outputWeights.information</code> is binary, symmetric, with provenance
<code>{source: 'GPUContiguityWeights', criterion}</code>.</li>
</ul>
<p>Ordinary contiguity writes <code>offsets</code>, <code>neighbors</code>, binary <code>weights</code>, required <code>status.overflow</code>
and optional <code>status.count</code>, <code>status.requiredCount</code> and <code>status.candidateOverflow</code>. It rejects <code>output.distances</code>
because topology supplies no measured distances; attach separately measured distances to the
returned weights afterward when needed. <code>status.count</code> reports retained slots from the terminal
CSR offset, bounded by capacity. <code>requiredCount</code> is the complete requirement only after candidate
loss clears; after candidate loss it can remain a lower bound. Neither count certifies candidate
coverage. Only the retained prefix is readable; tails beyond it are unspecified.</p>
<p><code>computeContiguityWeightsOnCPU</code> and <code>computePolygonContiguityOnCPU</code> return the CSR arrays and
one-word uint32 arrays under <code>status.overflow</code>, <code>status.requiredCount</code> and
<code>status.candidateOverflow</code>. Pass the result directly to a CPU weights consumer to preserve
those diagnostics.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUContiguityWeights} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUContiguityWeights>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">polygons</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">offsets</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">neighbors</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">weights</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs.output;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">positions</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">ringOffsets</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">polygonOffsets</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">featureOffsets</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> polygons;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">overflow</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">requiredCount</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs.output.status;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUContiguityWeights</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  criterion: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'rook'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  polygons: {kind: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'polygons'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, positions, ringOffsets, polygonOffsets, featureOffsets},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {offsets, neighbors, weights, status: {overflow, requiredCount}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<h4 id="how-it-computes">How it computes</h4>
<p>{/* lens:GPUContiguityWeights */}</p>
<p><a href="/luma-contributors/fn/contiguity-weights">View Queen and rook contiguity (datum)</a></p>
<p><a href="/luma-contributors/fn/contiguity-weights">View Queen and rook contiguity (formula)</a></p>
<p><a href="/luma-contributors/fn/contiguity-weights">View Queen and rook contiguity (kernel)</a></p>
<p><a href="/luma-contributors/fn/contiguity-weights">View Queen and rook contiguity (graph)</a></p>
<h3 id="gpufuzzycontiguity"><code>GPUFuzzyContiguity</code></h3>
<p>The final CSR pass reads <code>output.offsets</code> from a separate physical buffer from
<code>output.neighbors</code>, <code>output.weights</code>, <code>output.added</code> and optional <code>output.distances</code>.
Those four writable views can share a buffer when their storage-binding byte ranges,
including alignment prefixes, are disjoint. Construction checks these requirements.
See <a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#fuzzy-contiguity-contract">fuzzy contiguity inputs, outputs and limits</a>.</p>
<h3 id="gpulatticeweights"><code>GPULatticeWeights</code></h3>
<p>Connect the cells of a width by height grid to their rook or queen neighbours as binary CSR weights.</p>
<p><a href="/luma-contributors/fn/lattice-weights">View Lattice weights (result)</a></p>
<p>Weights over a <code>width x height</code> grid with row-major IDs <code>y * width + x</code>. <code>criterion: 'rook'</code> uses
Manhattan distance <code>&#x3C;= radius</code>, <code>'queen'</code> Chebyshev distance <code>&#x3C;= radius</code> (<code>radius</code> defaults to 1, at
most 32). A zero in the optional <code>mask</code> removes the cell as a row and as a neighbor. With <code>cellSize</code>
it also writes Euclidean <code>distances</code>, so kernel transforms apply. <code>output.status.requiredCount</code> is
the unclamped neighbor total, saturated at <code>0xffffffff</code>; <code>getCapacityPlan({requiredCount})</code> plans
the next slots. Individual prefixes also saturate before capacity clamping, so offsets remain
nondecreasing across a uint32 carry.
<code>outputWeights.information</code> is binary and symmetric, with provenance <code>{criterion, order: radius}</code>.</p>
<p><code>cellSize</code> accepts either a numeric <code>[width, height]</code> default or a packed float32 view from
<code>getGPULatticeWeightsParameterValues</code>. Host that view in a <code>GPUParameterBuffer</code> and write new
values between encodings to update distances on the same compiled graph. Width, height,
criterion, radius, capacities and optional views remain compile-time; changing the distance
scale keeps the same neighbors and capacity status.
The distance kernel scales extreme displacement components before squaring to avoid intermediate
underflow and overflow, while retaining the original float32 arithmetic at ordinary scales.</p>
<p>The capacity plan includes 8 bytes for uploaded numeric cell sizes when <code>output.distances</code> is
present. Borrowed parameter views and configurations without distance output add no parameter
scratch; the per-cell count and offset buffers use 8 bytes per cell. Scan scratch is excluded
from this estimate.</p>
<h4 id="how-it-computes-1">How it computes</h4>
<p>{/* lens:GPULatticeWeights */}</p>
<p><a href="/luma-contributors/fn/lattice-weights">View Lattice weights (datum)</a></p>
<p><a href="/luma-contributors/fn/lattice-weights">View Lattice weights (formula)</a></p>
<p><a href="/luma-contributors/fn/lattice-weights">View Lattice weights (kernel)</a></p>
<p><a href="/luma-contributors/fn/lattice-weights">View Lattice weights (graph)</a></p>
<p>{/* parameters: GPULatticeWeights generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpulatticeweights-parameters"><code>GPULatticeWeights</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPULatticeWeights</code>.</p>
<ul>
<li>Packer: <code>getGPULatticeWeightsParameterValues(settings?)</code>, writes <code>GPU_LATTICE_WEIGHTS_PARAMETER_LENGTH</code> (2) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPULatticeWeightsParameterValues</code>:</p>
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
<td><code>cellSize</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td>Positive cell width and height. Defaults to <code>[1, 1]</code>.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpucellweights"><code>GPUCellWeights</code></h3>
<p>Add <code>new GPUCellWeights({cells, radius, output})</code> to a <code>GPUCommandGraph</code>. Pass H3 IDs as one packed
<code>uint32x2</code> view in low-word, high-word order. Each source row stays in its original position,
including islands. The H3 disk can pass through cells outside the input, and only accepted rows
in the input receive edges. Different H3 resolutions form separate sets. Radius 1 gives edge
contiguity. Radius 0 gives one diagonal per accepted row when <code>includeSelf</code> is enabled.</p>
<h4 id="gpucellweights-parameters"><code>GPUCellWeights</code> parameters</h4>
<p>Import <code>GPUCellWeights</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>.</p>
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
<td><code>id</code> (optional)</td>
<td><code>string</code></td>
<td>Node prefix. Defaults to <code>'cell-weights'</code>.</td>
</tr>
<tr>
<td><code>cells</code></td>
<td><code>GraphDataView&#x3C;'uint32x2'></code></td>
<td>Packed H3 IDs in low/high word order.</td>
</tr>
<tr>
<td><code>radius</code> (optional)</td>
<td><code>number</code></td>
<td>Inclusive disk radius in grid steps, an integer from 0 through 8. Defaults to 1.</td>
</tr>
<tr>
<td><code>includeSelf</code> (optional)</td>
<td><code>boolean</code></td>
<td>Adds a single diagonal per accepted row. Defaults to <code>false</code>.</td>
</tr>
<tr>
<td><code>normalization</code> (optional)</td>
<td><code>GPUCellWeightsNormalization</code></td>
<td><code>'binary'</code> (default) assigns weight 1. <code>'row'</code> divides by retained degree, including any diagonal.</td>
</tr>
<tr>
<td><code>duplicatePolicy</code> (optional)</td>
<td><code>GPUCellWeightsDuplicatePolicy</code></td>
<td><code>'exclude'</code> (default) rejects all occurrences of a duplicate. <code>'first'</code> accepts its lowest original row.</td>
</tr>
<tr>
<td><code>output</code></td>
<td><code>GPUCellWeightsOutput</code></td>
<td>Caller-owned offsets, neighbor rows, weights, costs and status.</td>
</tr>
</tbody>
</table>
<p>The graph can replay with rewritten cell IDs in the same input view. Rebuild to change policies,
radius or view layouts. The constructor options need no runtime parameter buffer.</p>
<h4 id="csr-capacity-and-completeness">CSR, capacity and completeness</h4>
<p>Supply <code>cells.length + 1</code> uint32 offsets, equal capacities of 1 through 33,554,432 for the uint32
<code>neighbors</code> and both float32 slot columns (<code>weights</code> and <code>costs</code>), and five one-row uint32 status
views. Each view uses a separate buffer. The positive input row count is limited to
<code>floor(16,777,216 / (3 * radius * (radius + 1) + 1))</code>. The device must support eight storage
bindings per shader stage. The view bindings and H3 disk scratch must fit device limits.</p>
<p>Each row lists ascending original destination indices. The destination ID is available at
<code>cells[neighbors[slot]]</code>. Invalid and policy-rejected rows are empty and cannot receive edges.
Capacity truncation retains the prefix in original source and neighbor order. The terminal
offset equals <code>status.count</code>, so consumers read only that many slots even when a view is larger.
A graph with no edges has a zero terminal offset. <code>requiredCount</code> is the exact pre-truncation
count, <code>overflow</code> signals slot truncation, and <code>invalidCount</code> counts rejected input rows.
<code>complete</code> is one when all input rows were accepted and all required slots fit.</p>
<p>Pass <code>outputWeights</code> to spatial consumers. Nonempty row-standardized rows sum to one within
float32 rounding after any truncation. Check the statistic's diagonal convention when enabling
self links. <code>GPUGlobalSpatialStatistics</code> uses the packed or chunk-root completeness certificate
to suppress inference on incomplete input and can publish <code>output.status.inputIncomplete</code>.</p>
<p><code>networkTopology</code> shares offsets, neighbor rows and status with <code>outputWeights</code>. The distinct
network cost column stores one per edge, so a shortest-path cost counts hops of the constructed
graph even at radius greater than one. With a topology certificate, <code>GPUNetworkReachability</code>
requires <code>output.status.inputIncomplete</code>. <code>GPUNetworkServiceAreas</code> exposes <code>topologyComplete</code>
and can write <code>output.status.inputIncomplete</code>. Both searches report convergence for the retained
CSR. <code>addNetworkStopTourLegPathRecipe</code> exposes <code>leg-reachability.status.complete</code> for certified
topologies and requires complete input and a converged search before extracting either direction.
When passing the CSR to another topology consumer, check <code>status.complete</code> before using the result.</p>
<p>See <a href="https://h3geo.org/docs/api/traversal/">H3 grid traversal</a> and
<a href="https://pysal.org/libpysal/stable/generated/libpysal.weights.Rook.html">libpysal Rook contiguity</a>.</p>
<h4 id="how-it-computes-2">How it computes</h4>
<p>{/* lens:GPUCellWeights */}</p>
<p>Computation lens coverage is pending (RO-CELL-01).</p>
<h3 id="gpuspatialweightstransform"><code>GPUSpatialWeightsTransform</code></h3>
<p>Rewrite CSR weights by row, binary, kernel, symmetric, double or variance standardisation into a new weights graph.</p>
<p><a href="/luma-contributors/fn/spatial-weights-transform">View Weights transforms (result)</a></p>
<p>Rewrites weights in place or into a separate <code>output</code>. Chain several instances, for example a kernel
followed by row standardization. An output in the source buffer must cover the exact same byte
range for transforms that read old weights; distinct subviews are refused for those operations.
A kernel transform reads distances and may write a distinct subview of the old weights buffer.
Use a separate buffer to preserve the source.
Numeric <code>bandwidth</code> uses the length unit of
<code>weights.spatialContext</code>, matching <code>weights.distances</code>. The optional <code>spatialContext</code> declares the
bandwidth's context and is checked against <code>weights.spatialContext</code> with
<code>assertCompatibleGPUSpatialContexts</code> (<code>purpose: 'metric-results'</code> for kernels, so implicit meters
and explicit kilometers conflict) when both are supplied.</p>
<ul>
<li><code>'row'</code>: <code>w_ij / sum_j w_ij</code>. A row whose weights sum to zero (or to a non-finite value) stays all
zero: it has no active neighbor, so it is an island for every statistic (no uniform fallback).
To restore row standardization after masking or <code>'subgraph'</code> removed neighbors, apply <code>'row'</code> again
to the result.</li>
<li><code>'binary'</code>: <code>w_ij > 0 ? 1 : 0</code>, keeping every slot.</li>
<li><code>'kernel'</code>: <code>K(d_ij / h_i)</code> from <code>weights.distances</code>, with <code>kernel</code> one of <code>gaussian</code>
(<code>exp(-z^2 / 2) / sqrt(2 pi)</code>), <code>triangular</code> (<code>max(1 - z, 0)</code>), <code>epanechnikov</code> (<code>3/4 max(1 - z^2, 0)</code>,
PySAL quadratic), <code>bisquare</code> and <code>quartic</code> (equal shape spellings for
<code>15/16 max(1 - z^2, 0)^2</code>) or <code>uniform</code> (<code>1/2</code> for
<code>z &#x3C;= 1</code>). <code>bandwidth</code> is required (no default) and is either a positive number, the same <code>h</code> for
every row (PySAL fixed bandwidth; for distance-band weights pass the band radius), or <code>'adaptive'</code>:
PySAL's adaptive bandwidth, <code>h_i</code> = the distance to the k-th nearest neighbor times
<code>eps = 1.0000001</code> (<code>GPU_SPATIAL_WEIGHTS_ADAPTIVE_BANDWIDTH_EPSILON</code>). On the CSR that is the row's
largest distance, but only for kNN rows, so <code>'adaptive'</code> requires
<code>weights.information.provenance.criterion === 'knn'</code> and throws otherwise. Because of <code>eps</code> the k-th
neighbor keeps a tiny positive weight, as in libpysal (in float32 <code>eps</code> rounds to <code>1 + 2^-23</code>, so
the tail weight is about 1e-7, never exactly 0). Only the stored neighbors take part, so the
Gaussian is truncated at the neighbor set. Ordinary search weights exclude self slots, so
<code>K(0)</code> is not written there: compute it with <code>getGPUSpatialWeightsKernelValue(kernel, 0)</code> and pass it as <code>selfWeight</code>
to <code>GPUHotSpotAnalysis</code> for a kernel Gi*. <code>getGPUSpatialWeightsKernelValue(kernel, z)</code> is the CPU
value of every profile. Negative or non-finite <code>z</code> produces zero in both the GPU transform and
CPU helper, including for the Gaussian and uniform profiles.</li>
<li><code>'double'</code>: <code>w_ij / S0</code>, with <code>S0</code> the sum of all weights, so the weights sum to 1 (PySAL <code>'D'</code>).
<code>doubleSum: 'rows'</code> scales by <code>n / S0</code> instead, so the weights sum to <code>n</code>.
Before computing a scale that would overflow for positive finite <code>S0</code>, the apply pass
combines integer exponents and bounded mantissas for <code>w_ij / S0</code>, then multiplies by <code>n</code>.
This retains representable results even when shader fast math regroups float expressions.</li>
<li><code>'variance'</code>: <code>s_ij = w_ij / sqrt(sum_j w_ij^2)</code>, then <code>w'_ij = s_ij n / sum s</code> over the whole
matrix, with <code>n</code> the row count (PySAL <code>'V'</code>). When the row's squared norm overflows or enters
float32 underflow range, it is computed from weights divided by their row maximum so a
positive rescaling of finite weights preserves the result within float32 rounding.</li>
<li><code>'average-reciprocal'</code>: <code>(w_ij + w_ji) / 2</code>, treating a missing reverse slot as 0. It keeps the sparsity
pattern, so it is only symmetric for symmetric patterns (contiguity, lattice, distance band), and
needs a separate <code>output</code>.
For operands at least <code>2^127</code>, the average halves normal values by decrementing their
integer exponent fields before addition. It never forms an overflowing sum or depends on
an overflowed intermediate to choose the safe path.</li>
</ul>
<p>PySAL's <code>W.symmetrize</code> adds the missing reverse links. To reproduce it, compute
<code>GPUSpatialWeightsTranspose</code>, then take the support union with <code>GPUSpatialWeightsAlgebra</code> using
<code>operation: 'union'</code>, the original weights as <code>left</code> and <code>weightRule: 'left'</code>. This preserves
existing weights and copies the original weight to each new reverse link. A true support-union
transform is not provided. <a href="https://pysal.org/libpysal/stable/generated/libpysal.weights.W.html#libpysal.weights.W.symmetrize">PySAL weights reference</a></p>
<p><code>'double'</code> and <code>'variance'</code> compute a per-row partial, reduce it with <code>GPUReduction</code>, and apply it in
a second pass, in place or into <code>output</code>. A zero or non-finite total gives zero weights. A
non-finite row sum contributes to the <code>'double'</code> total, so its overflow suppresses all rows. The
operation, kernel profile and adaptive-versus-fixed choice are compile-time options. A fixed
<code>bandwidth</code> also accepts a packed float32 view from <code>getGPUSpatialWeightsTransformParameterValues</code>;
write new values through its <code>GPUParameterBuffer</code> between encodings. Numeric bandwidths remain
supported as uploaded defaults. Updating bandwidth changes only existing slots; it does not
rebuild the neighbor set or update a previously supplied numeric provenance radius. The writable
float view can be supplied directly as <code>output</code> or as <code>output.weights</code> with
<code>output.status.inputIncomplete</code>. It must have exactly <code>weights.neighbors.length</code> values. Omit
the view to write in place.</p>
<p><code>outputWeights.information.transform</code> is the operation (<code>'average-reciprocal'</code> gives <code>'symmetric'</code>). <code>symmetric</code>
is kept only where it is guaranteed: <code>'binary'</code>, <code>'double'</code> and <code>'average-reciprocal'</code> keep a <code>true</code>
input flag; <code>'row'</code>, <code>'variance'</code> and every distance kernel give <code>'unknown'</code>
(row standardization makes a symmetric pattern asymmetric unless all row sums are equal).
Numerically symmetric zero-weight input does not guarantee reciprocal stored slots or equal
distances, so a fixed-bandwidth kernel can create asymmetric positive weights.
Transform destinations must not overlap preserved CSR or status words. Ports actually bound
read-only with the destination require separate physical buffers; an unbound port may share a
buffer through disjoint logical views. For example, binary transformation can write at byte 256
while preserving two distance words at byte zero. Exact in-place weight updates remain supported.
Only caller views actually bound by the selected route must fit the device's aligned storage
binding range: offsets and destination on every route, old weights except on kernel, neighbors
on <code>'average-reciprocal'</code>, and distances plus any resident bandwidth on kernel. Every supplied view still
must belong to the graph. Whole <code>double</code> and <code>variance</code> additionally require <code>rowCount</code> float32
partials in one binding; their reduction also uses scalar scratch. Whole row, binary and kernel
do not allocate that whole-row partial array. Check the actual device limits before lowering.</p>
<h4 id="how-it-computes-3">How it computes</h4>
<p>{/* lens:GPUSpatialWeightsTransform */}</p>
<p><a href="/luma-contributors/fn/spatial-weights-transform">View Weights transforms (datum)</a></p>
<p><a href="/luma-contributors/fn/spatial-weights-transform">View Weights transforms (formula)</a></p>
<p><a href="/luma-contributors/fn/spatial-weights-transform">View Weights transforms (kernel)</a></p>
<p><a href="/luma-contributors/fn/spatial-weights-transform">View Weights transforms (graph)</a></p>
<p>{/* parameters: GPUSpatialWeightsTransform generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuspatialweightstransform-parameters"><code>GPUSpatialWeightsTransform</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUSpatialWeightsTransform</code>.</p>
<ul>
<li>Packer: <code>getGPUSpatialWeightsTransformParameterValues(settings)</code>, writes <code>GPU_SPATIAL_WEIGHTS_TRANSFORM_PARAMETER_LENGTH</code> (1) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSpatialWeightsTransformParameterValues</code>:</p>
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
<td><code>bandwidth</code></td>
<td><code>number</code></td>
<td>Positive fixed bandwidth, in the units of the resident neighbor distances.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuspatiallag"><code>GPUSpatialLag</code></h3>
<p>If either supplied <code>weights.status.overflow</code> or <code>weights.status.candidateOverflow</code> is nonzero,
every lag component is NaN; a retained prefix is never presented as a complete weighted sum.
For chunked weights, loss on the outer status or any chunk suppresses the whole result.
Clearing the loss words and submitting complete CSR data restores the lag on the same graph.
Optional caller-owned <code>status: {overflow, candidateOverflow}</code> contains one uint32 word per
requested cause. Each submission overwrites each word with the OR of that cause over the outer
weights and every chunk. <code>overflow</code> describes final-edge loss; <code>candidateOverflow</code> describes
intermediate loss. Either suppresses the entire lag. These words do not certify CSR validity or
diagnose deliberately excluded coordinates and values.
If a weights port supplies <code>status.requiredCount</code>, it must also supply a final
<code>status.overflow</code> word covering the same slots. For example, a one-slot CSR with
<code>requiredCount = 2</code> needs the producer's final overflow word so the lag can suppress the
incomplete result. A chunk's count may be covered by its own final overflow word or by the
outer port's aggregate final overflow word. <code>candidateOverflow</code> reports a separate cause
and cannot cover a required count. Construction also rejects <code>converged</code>,
<code>iterationLimitReached</code>, and <code>unresolvedCount</code> at either scope.
<code>GPUSpatialLag</code> rejects supplied <code>weights.status.complete</code> certificates at outer or chunk scope,
even when failure-polarity flags are also supplied. Its current loss gate is not completeness-aware.
Do not strip a certificate to make construction succeed. Establish complete input with a
completeness-aware upstream stage or on the host before constructing an appropriate lag input;
retain the original diagnostics alongside the result.</p>
<p>Construction captures the props, packed or chunked weights bindings, and output destinations.
The contents of the captured GPU views, including loss words, can change between submissions.</p>
<p>Average neighbouring values through row-standardised weights, turning a tract variable into its spatial lag.</p>
<p><a href="/luma-contributors/fn/spatial-lag">View Spatial lag (result)</a></p>
<p><code>lag_i = sum_j w_ij y_j</code> (PySAL <code>lag_spatial</code>). An optional <code>mask</code> skips masked neighbors and writes
0 for masked rows (square weights only); <code>normalize: true</code> divides by the included weight sum, which
gives the row-standardized lag without a transformed copy of the weights. Rows are summed by a
load-balanced (merge-path) CSR loop, so a hub row with 1e5 neighbors spreads over many workgroups
instead of one thread. The association depends only on the offsets, so the result is bitwise
reproducible; it matches a sequential sum within f32 rounding. A weights matrix with a self term (<code>GPUSpatialWeightsAlgebra</code>
<code>'selfWeight'</code>) includes it in the sum.</p>
<p>Weights need not be square. The value row count is <code>values.length / columnCount</code>: the rows of
<code>weights</code> are targets and the neighbor IDs index those value rows; neighbors at or above it are
skipped. <code>columnCount</code> (default 1) lags several columns in one pass: <code>values</code> is row-major,
<code>output</code> is <code>rows * columnCount</code>, and <code>normalize</code> shares one weight sum per row. This is how the area
shares of <code>GPUArealInterpolation</code> transfer values between zone systems. <code>values</code> may be <code>float32</code> or
<code>uint32</code> (counts, exact below 2^24; one conversion node is added).</p>
<p>Empty rows and rows whose included weights sum to zero produce zero in every normalized
column. Out-of-range neighbors contribute to neither the weighted sum nor its normalization
denominator. Normalization uses the ordinary float32 reduction and division when the sums stay
in range. If a sum overflows or tiny products leave a sum below the normal range, the reduction
can retry with power-of-two scaling. Scaling is selected per weight sum and per value column so
finite sums after cancellation retain their small contributions. With chunked weights, masks and
neighbor IDs stay global across chunk boundaries. Slots beyond each CSR's terminal offset are
unused.</p>
<p>For an affine change of values <code>y' = a*y + b</code>, the raw lag becomes
<code>a*lag + b*sum(included weights)</code>. The normalized lag becomes <code>a*lag + b</code> on rows with a
positive included weight sum; zero-sum rows stay zero, subject to float32 rounding.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUContiguityWeights, GPUSpatialWeightsTransform, GPUSpatialLag} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUContiguityWeights>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">polygons</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">output</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">weights</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSpatialLag>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'values'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> lag</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSpatialLag>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> contiguity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUContiguityWeights</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({criterion: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'queen'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, polygons, output: weights});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(contiguity);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> transform</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialWeightsTransform</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({operation: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'row'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, weights: contiguity.outputWeights});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(transform);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialLag</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({weights: transform.outputWeights, values, output: lag}));</span></span></code></pre>
<p>An in-place transform shares storage and publishes a new description of those bytes. Pass
<code>transform.outputWeights</code> onward; the original handle still describes binary weights. Mask-aware
statistics use <code>information.transform: 'row'</code> to re-standardize surviving neighbors. For the
undirected chain <code>0—1—2—3</code>, values <code>[1,2,4,8]</code> and mask <code>[1,1,1,0]</code>, the old binary description
over row-standardized bytes gives global Moran I <code>+1/35</code>; the transformed description gives
<code>−1/28</code>. Included deviations are <code>[-4,-1,5]/3</code>; their squares sum to <code>14/3</code>. The old description
has <code>S0=5/2</code>, weighted cross-product <code>1/9</code>; re-standardizing gives <code>S0=3</code>, cross-product <code>−1/6</code>.
<code>GPUSpatialLag</code> itself uses its explicit <code>normalize</code> option to normalize included weights.</p>
<h4 id="how-it-computes-4">How it computes</h4>
<p>{/* lens:GPUSpatialLag */}</p>
<p><a href="/luma-contributors/fn/spatial-lag">View Spatial lag (datum)</a></p>
<p><a href="/luma-contributors/fn/spatial-lag">View Spatial lag (formula)</a></p>
<p><a href="/luma-contributors/fn/spatial-lag">View Spatial lag (kernel)</a></p>
<p><a href="/luma-contributors/fn/spatial-lag">View Spatial lag (graph)</a></p>
<h3 id="gpuneighborsearch"><code>GPUNeighborSearch</code></h3>
<p>Find the k nearest tract centroids by great-circle distance and write them as CSR neighbour weights.</p>
<p><a href="/luma-contributors/fn/neighbor-search">View Nearest neighbors and distance bands (result)</a></p>
<p>Maximum: <code>gridSize[0] * gridSize[1]</code> is at most <code>getGPUGridIndexMaximumCellCount(device)</code> (2^25 - 1 on a default device), checked when the contributor is added to a graph.</p>
<p><code>GPUNeighborSearch</code> finds exact k nearest neighbors (<code>mode: 'knn'</code>, <code>neighborCount</code> up to <code>GPU_NEIGHBOR_SEARCH_MAXIMUM_K</code>, 256) or every point
within a distance band (<code>mode: 'radius'</code>) between planar points, or between longitude/latitude points
with great-circle distances (see below). A self join never lists a row as its
own neighbor; pass <code>queryPositions</code> for a cross join. It writes a <code>GPUSpatialWeights</code> CSR:
<code>offsets</code> (<code>queryRows + 1</code>), <code>neighbors</code> (the slot capacity), <code>weights</code>, and optional <code>distances</code>.</p>
<ul>
<li>Rows list neighbor IDs in strictly ascending order with distances and weights aligned, so
consumers can binary-search <code>w_ji</code>.</li>
<li>kNN keeps the <code>k</code> smallest <code>(d^2, id)</code> pairs, so ties go to the lowest ID. An optional
<code>maximumDistance</code> bounds the search. Fewer valid targets give a shorter row.</li>
<li>Weights: <code>binary</code>, <code>inverse-distance</code> (<code>max(d, distanceFloor)^-power</code>, default floor <code>1e-6</code>,
the same default as <code>GPUNearestFeatureWeights</code>; two rows at the same position then weigh
<code>1e6^power</code> to each other and, with <code>rowStandardize</code>, take nearly all of each other's row, so pass
a floor on the scale of the data when positions repeat), or <code>kernel</code> (gaussian,
triangular, epanechnikov, bisquare, uniform). The bandwidth is <code>searchRadius</code> in radius mode and the
row's k-th neighbor distance times 1.0000001 in kNN mode, which is libpysal <code>Kernel(fixed=False)</code>
with the self slot removed (a row with fewer than <code>k</code> neighbors uses its farthest listed
neighbor). <code>rowStandardize</code> divides each row by its sum. Non-finite weights are written as 0.
Rows never hold a self slot: the kernel's self weight <code>K(0)</code> is the consumer's <code>selfWeight</code>
(<code>getGPUSpatialWeightsKernelValue(kernel, 0)</code>). A zero-weight slot (for example a triangular
kernel at <code>d = radius</code>, or coincident points under inverse distance with <code>distanceFloor: 0</code>) is not a
neighbor: consumers skip slots whose weight is not positive.</li>
<li>Capacity: offsets are clamped to <code>neighbors.length</code>, so readers always see consistent, possibly
truncated rows. <code>output.status.overflow</code> is set on the GPU, and <code>output.status.requiredCount</code> and
<code>output.neighborCounts</code> stay unclamped. The total <code>requiredCount</code> saturates at <code>0xffffffff</code>;
offsets remain monotonic after a uint32 carry, preserving the output prefix and setting overflow.</li>
</ul>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUNeighborSearch, getGPUNeighborSearchParameterValues, getGPUNeighborSearchWeightTransform, GPU_NEIGHBOR_SEARCH_PARAMETER_LENGTH} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUNeighborSearch>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">positions</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">offsets</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">neighbors</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">weights</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">distances</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs.output;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">overflow</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs.output.status;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> bounds</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> readonly</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> searchParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {mode: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'knn'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> as</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, bounds, rowStandardize: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'knn'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">GPU_NEIGHBOR_SEARCH_PARAMETER_LENGTH</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  values: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUNeighborSearchParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(searchParameters)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUNeighborSearch</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  mode: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'knn'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, neighborCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, gridSize: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">256</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">256</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], positions,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters: parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {offsets, neighbors, weights, distances, status: {overflow}},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  weightTransform: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUNeighborSearchWeightTransform</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(searchParameters)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<p>Use <code>getGPUNeighborSearchParameterValues({mode: 'radius', bounds, searchRadius: 1.1})</code>
for a distance band: <code>searchRadius</code> must remain positive and finite when packed as float32.
For planar searches, a finite positive distance limit must also have a finite float32 square;
larger limits are rejected rather than producing an empty radius result or an unbounded kNN query.
Rescale the planar coordinates and distance together for such extreme magnitudes.
For kNN, <code>{mode: 'knn', bounds, maximumDistance: 1.1}</code> applies an optional cutoff; omit it for
an unbounded search. Both distance props use the spatial context's length unit.</p>
<p>Neighbor weighting uses <code>weightType: 'binary' | 'inverse-distance' | 'kernel'</code> (default <code>'binary'</code>).
<code>getGPUNeighborSearchWeightTransform</code> describes the weights as <code>'raw'</code> for <code>'inverse-distance'</code>,
or <code>'row'</code> when row standardization is enabled.
<code>GPUNearestFeatureWeights</code> supports only <code>'binary'</code> and <code>'inverse-distance'</code>; it rejects <code>'kernel'</code>.
Kernel weights accept both <code>'quartic'</code> and <code>'bisquare'</code> for code 3 and the same
<code>15/16 * (1 - z²)²</code> weighting, without changing bandwidth or normalization.</p>
<p><strong>Spatial context.</strong> <code>spatialContext</code> (compile-time) defaults to native planar coordinates. Planar
contexts require metric <code>'native'</code>; local frames with <code>units: 'meters'</code> are accepted. This operator
measures distance, so <code>local-lambert-equal-area</code> frames throw. The resolved context is attached to
<code>outputWeights.spatialContext</code>. For
longitude/latitude pass <code>{coordinateSpace: 'longitude-latitude', metric: 'great-circle', units?: 'meters' | 'kilometers', sphereRadius?}</code> (<code>sphereRadius</code> in the context's length unit, default the mean Earth radius).
Positions are <code>[longitude, latitude]</code> degrees, <code>bounds</code> are <code>[minLongitude, minLatitude, maxLongitude, maxLatitude]</code> degrees (longitude span at most 360, for example the world), and
<code>searchRadius</code>, <code>maximumDistance</code>, <code>distanceFloor</code> and the output <code>distances</code> are great-circle distances in <code>units</code>
(meters by default). Any other space or metric throws at construction (project to a planar frame
first). Distances are f32 central angles on a sphere. The lattice stays in degrees: radius mode
visits every cell that can hold a target in the cap (latitude span <code>radius / R</code>, longitude span the
exact cap extent <code>asin(sin(a) / cos(latitude))</code>, the whole circle when the cap reaches a pole, and
bands wrap across +-180), and kNN stops only when a conservative spherical lower bound of the
distance to every unvisited cell exceeds the k-th distance, so results never depend on <code>gridSize</code>.
The bound is deliberately loose near the poles, which only costs speed. Points with latitude beyond
+-90 are invalid. Whole longitude turns do not change query distances or neighbor ordering:
distance evaluation reduces each stored float32 longitude exactly modulo 360 using integer
significand arithmetic, including very large finite values. Candidate lookup shifts that canonical
angle by whole turns toward the lattice midpoint; the shift does not affect distance evaluation.</p>
<p><strong>Planar precision.</strong> Planar f32 coordinates keep about seven digits: UTM northings (~4e6 m) and
Web Mercator (~1e7) quantize to 0.5 to 1 m and make band edges and ties noisy. Project to a local
frame with <code>createGPULocalFrame</code> (or subtract an origin) before upload; the node cannot recover
digits lost in its inputs.</p>
<p>Pass optional <code>spatialContext</code> to <code>getGPUNeighborSearchParameterValues(settings)</code> to warn on short <code>searchRadius</code> or <code>maximumDistance</code> values; see <a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#precision-of-longitudelatitude-positions">Precision of longitude/latitude positions</a>.</p>
<p><strong>Row standardization.</strong> The optional compile-time <code>rowStandardize</code> prop is the single source of truth
when given: the weights kernel uses it as a constant and ignores the per-frame <code>rowStandardize</code>
parameter. Consumers re-standardize rows over the neighbors left after masking only when
<code>info.transform</code> is <code>'row'</code>, so set it for any row-standardized band. <code>rowStandardize: true</code> with a
<code>weightTransform</code> other than <code>'row'</code>, or <code>false</code> with <code>'row'</code>, throws. When it is omitted, the per-frame
field and the <code>weightTransform</code> declaration apply as before.</p>
<p><strong>Output.</strong> <code>outputWeights</code> is <code>output</code> with <code>information</code> and <code>status</code> attached, for consumers:
<code>rowCount</code>, <code>transform</code> (<code>'row'</code> when the compile-time <code>rowStandardize</code> prop is true, otherwise the
optional compile-time <code>weightTransform</code>, else <code>'unknown'</code>, because weight kind and row standardization
are per-frame parameters; derive it from the same parameters with
<code>getGPUNeighborSearchWeightTransform</code>), <code>symmetric</code> (true only for a planar radius self join
without <code>queryMask</code> and a declared non-row transform; otherwise <code>'unknown'</code>), <code>provenance</code>
(<code>criterion</code> <code>'knn'</code> or <code>'distance-band'</code>, with <code>neighborCount</code> for kNN) and <code>status</code> (<code>overflow</code>, <code>requiredCount</code>,
<code>invalidCount</code>, and optional <code>candidateOverflow</code>). A requested candidateOverflow is overwritten
with 0 on every submission, since neighbor search has no bounded intermediate candidate list.
The inherited <code>count</code>, <code>uncertainCount</code>, <code>iterationCount</code>, <code>converged</code>,
<code>iterationLimitReached</code> and <code>approximation</code> status views are refused: this exact,
non-iterative search does not publish them. Use <code>offsets[queryRows]</code> for the clamped
written count and <code>requiredCount</code> for the unclamped total.
kNN output has criterion <code>'knn'</code>, which <code>bandwidth: 'adaptive'</code>
kernel transforms require. PySAL's <code>min_threshold_distance</code> (the smallest band that leaves no
island) is the maximum of the returned <code>distances</code> of a <code>k = 1</code> kNN run.</p>
<p><strong>Dropped rows.</strong> Targets and self-join rows count only when their mask is nonzero, their coordinates are finite, and
they lie inside the per-frame <code>bounds</code>; the others silently become isolates and never a neighbor. A
cross-join query (<code>queryPositions</code>) needs only a nonzero <code>queryMask</code> and finite coordinates: a query outside <code>bounds</code>
returns exactly the brute-force neighbors, so <code>bounds</code> need only cover the targets. Great-circle queries also require latitude within ±90 degrees;
longitude wrapping includes targets across the seam, even with regional bounds. A planar query far outside <code>bounds</code> (beyond a side or corner by many lattice
widths) cannot stop its kNN ring walk early and visits every lattice cell in one invocation: with 200,000 targets in
a 512 x 512 lattice, k = 8 and 2,000 queries the dispatch took about 7.5 ms with the queries inside and about 25 ms
with them 1e6 beyond a side or corner, same results. When every squared distance of a query overflows float32
(offsets beyond about 1.8e19), all targets tie at infinity and kNN returns the lowest target IDs, as the scan does,
on the grid and on the BVH; the written distances of those rows are infinite.
Pass the optional <code>output.status.invalidCount</code> (one uint32) to learn how many masked rows were dropped for a
non-finite coordinate or for lying outside <code>bounds</code> (target rows, plus the query rows of a cross
join). A self join applies <code>mask</code> to the query rows too. Bounds,
radius, the weight function and row standardization are per-frame parameters, so changing them
never rebuilds the graph. Targets are bucketed with <code>GPUGridIndex</code>, whose <code>boundsBuffer</code> carries the
per-frame lattice (cells at least <code>radius</code> wide) without recompiling. kNN
searches expanding cell rings with a private sorted top-k list and stops once the k-th distance is
strictly inside the visited box, with a slack for f32 rounding. Radius mode counts, scans, emits, and
insertion-sorts each row by ID. No float atomics are used, so outputs are bitwise reproducible.</p>
<p><strong>Search structure.</strong> The optional compile-time <code>searchStructure</code> (<code>'auto'</code> by default, <code>'grid'</code> or
<code>'bvh'</code>) only changes speed: all three give the same IDs, offsets, distances and weights (bitwise),
except which neighbors the one row cut by an exceeded capacity keeps. A grid cell that holds most of
the points (clustered data) makes every query in it scan that cell, so <code>'bvh'</code> instead walks a
Hilbert-packed point BVH in near-first depth-first order with the same <code>(d^2, id)</code> top-k
list and radius limit, then shares the grid path's count, scan, emit and sort-by-ID stages. Invalid
targets (mask, non-finite, outside the per-frame bounds) get empty boxes, so per-frame inputs still
never recompile. <code>'auto'</code> now uses exactly the grid graph, without allocating or building a BVH or
computing an occupancy gate. All four measured 200k-point cases (clustered/uniform, kNN/radius)
favored the grid; occupancy alone did not predict traversal cost. <code>'bvh'</code> remains opt-in.
<code>GPUNeighborSearch.getExecutionPlan(shape, device.limits)</code> exposes this actual route and numeric
grid/list admission without allocating buffers. <code>GPUNeighborSearch.limits</code> and
<code>GPU_NEIGHBOR_SEARCH_ROUTES</code> use the catalog route descriptor, including planner identity and
byte expressions. Grid offsets require <code>(columns * rows * timeBucketCount + 1) * 4</code> bytes,
even for forced BVH under the retained grid admission rule; each kNN ID/distance list needs
<code>queryRowCount * neighborCount * 4</code> bytes. Each must fit <code>maxStorageBufferBindingSize</code> (128 MiB by default).
<code>neighborCount</code> is required in kNN mode and at most 256; temporal buckets are at most 65,536.
The plan also checks the selected route's point records and scratch before declaration:
grid target/query records use three uint32 words per row (four with times); BVH leaves round up
to at least two and a power of two, with <code>2 * leafCapacity - 1</code> nodes and five uint32 words per
packed node. It includes node bounds/children/leaf IDs, query positions/counts, optional invalid
flags and internal distance scratch when the shape supplies <code>distanceCapacity</code>. Scratch must fit
both <code>maxStorageBufferBindingSize</code> and <code>maxBufferSize</code>. <code>timeBucketCount</code> without <code>hasTimes</code>
is rejected just as it is at construction. Set <code>hasQueryPositions</code>, <code>hasQueryMask</code> and
<code>includeInvalidCount</code> to describe the graph's optional routes and diagnostics.
The plan reports these numeric constraints; graph ownership, actual view binding ranges,
resource usage and output aliases still require declaration checks.
The BVH path is planar
only: <code>'bvh'</code> with a longitude-latitude <code>spatialContext</code> throws, and great-circle search always uses
the grid. The new prop is compile-time and not part of the per-frame parameter
packer, so the Parameters section below is unchanged.</p>
<h4 id="space-time-search">Space-time search</h4>
<p>Pass <code>times</code> (one relative <code>float32</code> per target, with a <code>float32-relative</code> <code>temporalContext</code>) to
search a space-time cylinder: a target is a neighbor only when it also satisfies
<code>|t_target - t_query| &#x3C;= timeRadius</code>, and kNN means the <code>k</code> nearest targets inside the window. A
cross join also needs <code>queryTimes</code>. The parameter view grows to
<code>GPU_NEIGHBOR_SEARCH_TEMPORAL_PARAMETER_LENGTH</code> (15) words holding <code>timeRadius</code> and <code>timeBounds</code>,
packed by the same <code>getGPUNeighborSearchParameterValues</code>. A target or self-join row whose time is non-finite or
outside <code>timeBounds</code> is invalid like a row outside <code>bounds</code>, and <code>invalidCount</code> counts it; a cross-join query
needs only a finite time.</p>
<p><code>timeBucketCount</code> (compile-time, default 1, at most <code>GPU_NEIGHBOR_SEARCH_MAXIMUM_TIME_BUCKETS</code>) also
indexes the targets by time, so a window much shorter than <code>timeBounds</code> skips most of them. It
never changes a result. On 100,000 clustered points with a window of 5% of the time span, 8 buckets
took 29.7 ms against 40.4 ms for one (radius) and 13.1 ms against 25.2 ms (kNN, <code>k = 16</code>); 64
buckets gave no further gain. A kNN query whose window holds fewer than <code>k</code> targets finishes every
ring, so set <code>maximumDistance</code> when windows may be sparse. <code>searchStructure: 'bvh'</code> does not take times.</p>
<h4 id="how-it-computes-5">How it computes</h4>
<p>{/* lens:GPUNeighborSearch */}</p>
<p><a href="/luma-contributors/fn/neighbor-search">View Nearest neighbors and distance bands (datum)</a></p>
<p><a href="/luma-contributors/fn/neighbor-search">View Nearest neighbors and distance bands (formula)</a></p>
<p><a href="/luma-contributors/fn/neighbor-search">View Nearest neighbors and distance bands (kernel)</a></p>
<p><a href="/luma-contributors/fn/neighbor-search">View Nearest neighbors and distance bands (graph)</a></p>
<p>{/* parameters: GPUNeighborSearch generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuneighborsearch-parameters"><code>GPUNeighborSearch</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUNeighborSearch</code>.</p>
<ul>
<li>Packer: <code>getGPUNeighborSearchParameterValues(settings)</code>, writes <code>GPU_NEIGHBOR_SEARCH_PARAMETER_LENGTH</code> (12; without <code>timeRadius</code>) or <code>GPU_NEIGHBOR_SEARCH_TEMPORAL_PARAMETER_LENGTH</code> (15; with <code>timeRadius</code> and <code>timeBounds</code>) <code>float32</code> values.</li>
<li>Packer: <code>getGPUNeighborSearchParameterValues(settings)</code>, writes <code>GPU_NEIGHBOR_SEARCH_PARAMETER_LENGTH</code> (12; without <code>timeRadius</code>) or <code>GPU_NEIGHBOR_SEARCH_TEMPORAL_PARAMETER_LENGTH</code> (15; with <code>timeRadius</code> and <code>timeBounds</code>) <code>float32</code> values.</li>
<li>Packer: <code>getGPUNeighborSearchParameterValues(settings)</code>, writes <code>GPU_NEIGHBOR_SEARCH_PARAMETER_LENGTH</code> (12; without <code>timeRadius</code>) or <code>GPU_NEIGHBOR_SEARCH_TEMPORAL_PARAMETER_LENGTH</code> (15; with <code>timeRadius</code> and <code>timeBounds</code>) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUNeighborSearchParameterValues(settings)</code> for <code>GPUNeighborSearchSettings &#x26; { mode: "radius"; searchRadius: number; maximumDistance?: undefined; }</code>:</p>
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
<td><code>spatialContext</code> (optional)</td>
<td><code>GPUSpatialContext</code></td>
<td>Spatial context of the positions; when it is longitude/latitude, a distance under 10 float32 quanta (about 17 m) logs a warning (see Precision of longitude/latitude positions). Does not change the packed values.</td>
</tr>
<tr>
<td><code>bounds</code></td>
<td><code>readonly [number, number, number, number]</code></td>
<td><code>[minX, minY, maxX, maxY]</code> extent of the search lattice. Targets and self-join rows outside it (or with non-finite coordinates) are excluded: they become isolates and never a neighbor, so it must cover every target of interest (count the dropped rows with <code>invalidCount</code>). The queries of a cross join are not clipped by it: a query outside the bounds still finds its exact neighbors (great-circle latitude must be within +-90). For a great-circle search these are degrees <code>[minLongitude, minLatitude, maxLongitude, maxLatitude]</code> with a longitude span of at most 360 (<code>[-180, -90, 180, 90]</code> for the world).</td>
</tr>
<tr>
<td><code>searchRadius</code></td>
<td><code>number</code></td>
<td>Distance band in spatial-context length units; finite positive float32 in radius mode.</td>
</tr>
<tr>
<td><code>maximumDistance</code> (optional)</td>
<td><code>never</code></td>
<td>Forbidden for this settings branch.</td>
</tr>
<tr>
<td><code>weightType</code> (optional)</td>
<td><code>'binary' | 'inverse-distance' | 'kernel'</code></td>
<td>Weight rule, defaults to <code>'binary'</code>.</td>
</tr>
<tr>
<td><code>power</code> (optional)</td>
<td><code>number</code></td>
<td>Inverse-distance exponent. Defaults to 1.</td>
</tr>
<tr>
<td><code>distanceFloor</code> (optional)</td>
<td><code>number</code></td>
<td>Inverse distance uses <code>max(d, distanceFloor)</code>, in the length unit of the distances. Defaults to <code>1e-6</code>, the default of <code>GPUNearestFeatureWeights</code> too, so coincident points (<code>d = 0</code>) get the finite weight <code>distanceFloor^-power</code> (<code>1e6</code> at power 1). An explicit 0 removes the floor: coincident points then get weight 0, because their weight is not finite, and a zero-weight slot is not a neighbor. Under the default, a coincident neighbor outweighs every ordinary neighbor by many orders of magnitude and takes nearly all of a row-standardized row; pass a floor on the scale of the data when positions repeat (see the class documentation).</td>
</tr>
<tr>
<td><code>kernel</code> (optional)</td>
<td><code>'gaussian' | 'bisquare' | 'triangular' | 'epanechnikov' | 'quartic' | 'uniform'</code></td>
<td>Kernel profile for <code>weightType: 'kernel'</code>. Defaults to <code>'triangular'</code>.</td>
</tr>
<tr>
<td><code>rowStandardize</code> (optional)</td>
<td><code>boolean</code></td>
<td>Divides each row's weights by their sum (zero-sum rows stay zero). Defaults to false.</td>
</tr>
<tr>
<td><code>timeRadius</code> (optional)</td>
<td><code>number</code></td>
<td>Time window of a space-time search, in the <code>temporalContext</code> unit: a neighbor satisfies <code>|t_target - t_query| &#x3C;= timeRadius</code>. Non-positive or non-finite makes every row empty. Required with <code>times</code>, and selects the <code>GPU_NEIGHBOR_SEARCH_TEMPORAL_PARAMETER_LENGTH</code>-word layout.</td>
</tr>
<tr>
<td><code>timeBounds</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td><code>[minimumTime, maximumTime]</code> covered by the index. Rows outside it are invalid, like rows outside <code>bounds</code>. Required with <code>timeRadius</code>.</td>
</tr>
<tr>
<td><code>mode</code></td>
<td><code>'radius'</code></td>
<td>Validates a required finite search radius for the radius-search contributor.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPUNeighborSearchParameterValues(settings)</code> for <code>GPUNeighborSearchSettings &#x26; { mode: "knn"; searchRadius?: undefined; maximumDistance?: number | undefined; }</code>:</p>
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
<td><code>spatialContext</code> (optional)</td>
<td><code>GPUSpatialContext</code></td>
<td>Spatial context of the positions; when it is longitude/latitude, a distance under 10 float32 quanta (about 17 m) logs a warning (see Precision of longitude/latitude positions). Does not change the packed values.</td>
</tr>
<tr>
<td><code>bounds</code></td>
<td><code>readonly [number, number, number, number]</code></td>
<td><code>[minX, minY, maxX, maxY]</code> extent of the search lattice. Targets and self-join rows outside it (or with non-finite coordinates) are excluded: they become isolates and never a neighbor, so it must cover every target of interest (count the dropped rows with <code>invalidCount</code>). The queries of a cross join are not clipped by it: a query outside the bounds still finds its exact neighbors (great-circle latitude must be within +-90). For a great-circle search these are degrees <code>[minLongitude, minLatitude, maxLongitude, maxLatitude]</code> with a longitude span of at most 360 (<code>[-180, -90, 180, 90]</code> for the world).</td>
</tr>
<tr>
<td><code>searchRadius</code> (optional)</td>
<td><code>never</code></td>
<td>Forbidden for this settings branch.</td>
</tr>
<tr>
<td><code>maximumDistance</code> (optional)</td>
<td><code>number</code></td>
<td>Optional kNN distance cutoff in spatial-context length units; omitted means unbounded.</td>
</tr>
<tr>
<td><code>weightType</code> (optional)</td>
<td><code>'binary' | 'inverse-distance' | 'kernel'</code></td>
<td>Weight rule, defaults to <code>'binary'</code>.</td>
</tr>
<tr>
<td><code>power</code> (optional)</td>
<td><code>number</code></td>
<td>Inverse-distance exponent. Defaults to 1.</td>
</tr>
<tr>
<td><code>distanceFloor</code> (optional)</td>
<td><code>number</code></td>
<td>Inverse distance uses <code>max(d, distanceFloor)</code>, in the length unit of the distances. Defaults to <code>1e-6</code>, the default of <code>GPUNearestFeatureWeights</code> too, so coincident points (<code>d = 0</code>) get the finite weight <code>distanceFloor^-power</code> (<code>1e6</code> at power 1). An explicit 0 removes the floor: coincident points then get weight 0, because their weight is not finite, and a zero-weight slot is not a neighbor. Under the default, a coincident neighbor outweighs every ordinary neighbor by many orders of magnitude and takes nearly all of a row-standardized row; pass a floor on the scale of the data when positions repeat (see the class documentation).</td>
</tr>
<tr>
<td><code>kernel</code> (optional)</td>
<td><code>'gaussian' | 'bisquare' | 'triangular' | 'epanechnikov' | 'quartic' | 'uniform'</code></td>
<td>Kernel profile for <code>weightType: 'kernel'</code>. Defaults to <code>'triangular'</code>.</td>
</tr>
<tr>
<td><code>rowStandardize</code> (optional)</td>
<td><code>boolean</code></td>
<td>Divides each row's weights by their sum (zero-sum rows stay zero). Defaults to false.</td>
</tr>
<tr>
<td><code>timeRadius</code> (optional)</td>
<td><code>number</code></td>
<td>Time window of a space-time search, in the <code>temporalContext</code> unit: a neighbor satisfies <code>|t_target - t_query| &#x3C;= timeRadius</code>. Non-positive or non-finite makes every row empty. Required with <code>times</code>, and selects the <code>GPU_NEIGHBOR_SEARCH_TEMPORAL_PARAMETER_LENGTH</code>-word layout.</td>
</tr>
<tr>
<td><code>timeBounds</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td><code>[minimumTime, maximumTime]</code> covered by the index. Rows outside it are invalid, like rows outside <code>bounds</code>. Required with <code>timeRadius</code>.</td>
</tr>
<tr>
<td><code>mode</code></td>
<td><code>'knn'</code></td>
<td>Validates an optional distance cutoff for the nearest-neighbor contributor.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPUNeighborSearchParameterValues(settings)</code> for <code>GPUNeighborSearchSettings &#x26; { mode?: undefined; }</code>:</p>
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
<td><code>spatialContext</code> (optional)</td>
<td><code>GPUSpatialContext</code></td>
<td>Spatial context of the positions; when it is longitude/latitude, a distance under 10 float32 quanta (about 17 m) logs a warning (see Precision of longitude/latitude positions). Does not change the packed values.</td>
</tr>
<tr>
<td><code>bounds</code></td>
<td><code>readonly [number, number, number, number]</code></td>
<td><code>[minX, minY, maxX, maxY]</code> extent of the search lattice. Targets and self-join rows outside it (or with non-finite coordinates) are excluded: they become isolates and never a neighbor, so it must cover every target of interest (count the dropped rows with <code>invalidCount</code>). The queries of a cross join are not clipped by it: a query outside the bounds still finds its exact neighbors (great-circle latitude must be within +-90). For a great-circle search these are degrees <code>[minLongitude, minLatitude, maxLongitude, maxLatitude]</code> with a longitude span of at most 360 (<code>[-180, -90, 180, 90]</code> for the world).</td>
</tr>
<tr>
<td><code>searchRadius</code> (optional)</td>
<td><code>number</code></td>
<td>Distance band in spatial-context length units; finite positive float32 in radius mode.</td>
</tr>
<tr>
<td><code>maximumDistance</code> (optional)</td>
<td><code>number</code></td>
<td>Optional kNN distance cutoff in spatial-context length units; omitted means unbounded.</td>
</tr>
<tr>
<td><code>weightType</code> (optional)</td>
<td><code>'binary' | 'inverse-distance' | 'kernel'</code></td>
<td>Weight rule, defaults to <code>'binary'</code>.</td>
</tr>
<tr>
<td><code>power</code> (optional)</td>
<td><code>number</code></td>
<td>Inverse-distance exponent. Defaults to 1.</td>
</tr>
<tr>
<td><code>distanceFloor</code> (optional)</td>
<td><code>number</code></td>
<td>Inverse distance uses <code>max(d, distanceFloor)</code>, in the length unit of the distances. Defaults to <code>1e-6</code>, the default of <code>GPUNearestFeatureWeights</code> too, so coincident points (<code>d = 0</code>) get the finite weight <code>distanceFloor^-power</code> (<code>1e6</code> at power 1). An explicit 0 removes the floor: coincident points then get weight 0, because their weight is not finite, and a zero-weight slot is not a neighbor. Under the default, a coincident neighbor outweighs every ordinary neighbor by many orders of magnitude and takes nearly all of a row-standardized row; pass a floor on the scale of the data when positions repeat (see the class documentation).</td>
</tr>
<tr>
<td><code>kernel</code> (optional)</td>
<td><code>'gaussian' | 'bisquare' | 'triangular' | 'epanechnikov' | 'quartic' | 'uniform'</code></td>
<td>Kernel profile for <code>weightType: 'kernel'</code>. Defaults to <code>'triangular'</code>.</td>
</tr>
<tr>
<td><code>rowStandardize</code> (optional)</td>
<td><code>boolean</code></td>
<td>Divides each row's weights by their sum (zero-sum rows stay zero). Defaults to false.</td>
</tr>
<tr>
<td><code>timeRadius</code> (optional)</td>
<td><code>number</code></td>
<td>Time window of a space-time search, in the <code>temporalContext</code> unit: a neighbor satisfies <code>|t_target - t_query| &#x3C;= timeRadius</code>. Non-positive or non-finite makes every row empty. Required with <code>times</code>, and selects the <code>GPU_NEIGHBOR_SEARCH_TEMPORAL_PARAMETER_LENGTH</code>-word layout.</td>
</tr>
<tr>
<td><code>timeBounds</code> (optional)</td>
<td><code>readonly [number, number]</code></td>
<td><code>[minimumTime, maximumTime]</code> covered by the index. Rows outside it are invalid, like rows outside <code>bounds</code>. Required with <code>timeRadius</code>.</td>
</tr>
<tr>
<td><code>mode</code> (optional)</td>
<td><code>never</code></td>
<td>Forbidden for this settings branch.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuspatialweightsalgebra"><code>GPUSpatialWeightsAlgebra</code></h3>
<p>Combine or expand CSR weights by union, intersection, higher order, self weights, subgraph or block into a new graph.</p>
<p><a href="/luma-contributors/fn/spatial-weights-algebra">View Weights algebra (result)</a></p>
<p>Builds a new <code>GPUSpatialWeights</code> from existing ones with a capacity-bounded <code>output</code> (rows + 1
offsets; it must not alias an input). <code>operation</code> is one of:</p>
<ul>
<li><code>'union'</code>, <code>'intersection'</code>, <code>'difference'</code>, <code>'symmetric-difference'</code> with <code>left</code> and <code>right</code> (same
row count) and an optional <code>weightRule</code>: <code>'left'</code> (default), <code>'right'</code>, <code>'sum'</code>, <code>'min'</code>, <code>'max'</code>,
<code>'product'</code> or <code>'binary'</code>. The rule applies where both operands list a link, and one-sided links keep
their weight. <code>'binary'</code> gives 1 everywhere, which reproduces libpysal 4.15 <code>Graph</code> set operations.
Distances come from <code>left</code> where it lists the link, else from <code>right</code>.</li>
<li><code>'higherOrder'</code> with <code>weights</code>, <code>order</code> (1 to 32), <code>cumulative</code> (default false) and <code>workCapacity</code>
(intermediate capacity, default the output capacity). Writes the neighbors exactly <code>order</code> steps away
by shortest path, excluding the diagonal, with weight 1; <code>cumulative</code> matches <code>lower_order=True</code>.
Cost grows with the squared frontier degree per row, so it suits sparse contiguity and kNN weights.</li>
<li><code>'selfWeight'</code> with <code>weights</code> and <code>selfWeight</code> (a nonnegative number that remains finite when
rounded to float32, or one packed <code>float32</code> view with one element per row).
Inserts or replaces <code>w_ii</code> with distance 0. It relaxes the <code>w_ii = 0</code> invariant. <code>GPUSpatialLag</code>,
<code>GPUSpatialWeightsTransform</code>, <code>GPUSpatialWeightsAlgebra</code> and <code>GPUSpatialWeightsSummary</code> accept it;
<code>GPUGlobalSpatialStatistics</code>, the permutation tests and the local autocorrelation kernels ignore the
self slot.</li>
<li><code>'subgraph'</code> with <code>weights</code> and a per-row <code>mask</code>. Rows keep their IDs: masked rows become empty and
slots that point at masked rows are dropped.</li>
<li><code>'block'</code> with <code>groupIds</code> and <code>groupCount</code>. Row <code>i</code> lists every other row of the same group with
weight 1; IDs at or above <code>groupCount</code> have no group. The output holds the sum of squared group
sizes minus the row count.</li>
</ul>
<p><code>output.status.overflow</code> (one <code>uint32</code>, required) is 1 when the capacity was too small, and the
optional <code>output.status.requiredCount</code> holds the slots needed (published as
<code>outputWeights.status.requiredCount</code>; omitted there for <code>'higherOrder'</code> with
<code>order > 1</code>, where intermediate loss makes the complete requirement unknown, so raise
<code>workCapacity</code> instead). On overflow the output is still a valid CSR: the leading rows are complete,
one row is a prefix and the rest are empty. Output rows are sorted and unique with finite
non-negative weights. Prefixes and the total saturate at <code>0xffffffff</code> before capacity clamping,
so uint32 carries cannot make offsets run backward. <code>outputWeights.information</code> carries the transform state (<code>'binary'</code> for
<code>weightRule: 'binary'</code>, <code>'higherOrder'</code> and <code>'block'</code>; an unscaled <code>'raw'</code> or <code>'binary'</code> input
stays so; a row-standardized input becomes <code>'unknown'</code> because slots changed) and <code>symmetric: true</code>
only when it follows from symmetric operands.</p>
<p>Whole and chunked binary set operations preserve possible diagonal slots in
<code>information.hasSelfWeights</code>: union and symmetric difference retain possible diagonal slots from
either operand. Intersection publishes <code>false</code> whenever either operand explicitly excludes its
diagonal, including when the other operand is unknown. Difference uses the left operand, since
every retained slot comes from the left.
Chunked algebra applies these rules to each matching row chunk using local declarations with
matrix defaults. The matrix excludes self slots only when every output chunk excludes them;
a single excluded chunk does not establish a whole-matrix guarantee.</p>
<p>Algebra carries operand <code>overflow != 0</code> and <code>candidateOverflow != 0</code> into
<code>outputWeights.status.candidateOverflow</code>, regardless of whether the retained input fits the new
destination. An operand's <code>complete == 0</code> clears the derived <code>complete</code> certificate and sets
<code>output.status.inputIncomplete</code> when requested. The direct packed and chunked contributors reject operand <code>iterationLimitReached</code>
and <code>converged</code> views at construction. The chunked contributor checks each operand's root and
chunks. The named GPU and CPU operation forms accept only <code>overflow</code> and <code>candidateOverflow</code>
in operand status. Higher-order work scratch loss also sets
candidateOverflow; overflow is only destination slot loss. Increasing destination capacity
cannot repair inherited loss. The named operation and CPU twin require a candidate output name
when operand loss ports or higher-order intermediate work are supplied. Named contiguity operations
always require both output loss names; their candidate scratch is bounded. Correlogram incompleteOrders includes either upstream cause
as well as loss introduced by that order, and incomplete orders suppress global Moran inference.
The CPU twin honors an explicit higher-order workCapacity at every intermediate frontier and
visited union. When omitted, its frontiers are unbounded. <code>computeSpatialWeightsAlgebraOnCPU</code>
returns the CSR arrays with one-word uint32 <code>status.overflow</code>, <code>status.requiredCount</code>,
<code>status.candidateOverflow</code> and <code>status.inputIncomplete</code>. It also returns <code>status.complete</code>
when any used operand supplies a certificate. After candidate loss, <code>requiredCount</code>
in the raw algebra destination counts retained work. Correlogram <code>intermediates.orderWeights</code>
uses the algebra's described output and omits <code>requiredCount</code> for orders above one, preserving
<code>candidateOverflow</code> through row standardization.
This retained-work count is not a bound on the complete result. An
exact-order search can forget a direct neighbor and rediscover it at a later order, so the
retained count can exceed the exact answer. Clear the loss by increasing <code>workCapacity</code> before
using the count to describe the complete graph.</p>
<p>Algebra, contiguity and neighbor-search constructors snapshot their declared props and nested
port/status maps once, including inherited getters. Their GPU buffer contents remain per-frame
inputs. Rebuild the contributor to change a view, status destination, operation or capacity.
Both named contiguity backends validate scalar options before output-port requirements and report
the same scalar error even when a candidate destination is missing.
Both forms also require distinct named output values: reusing a name for final and candidate loss
is rejected before either diagnostic can be overwritten.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUSpatialWeightsAlgebra} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Extract</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSpatialWeightsAlgebra>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], {</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">left</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> unknown</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">right</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> unknown</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">left</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">contiguity</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">right</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">knn</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">offsets</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">neighbors</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">weights</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs.output;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">overflow</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">requiredCount</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs.output.status;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialWeightsAlgebra</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  operation: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'union'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, left: contiguity, right: knn, weightRule: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'binary'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {offsets, neighbors, weights, status: {overflow, requiredCount}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<h4 id="how-it-computes-6">How it computes</h4>
<p>{/* lens:GPUSpatialWeightsAlgebra */}</p>
<p><a href="/luma-contributors/fn/spatial-weights-algebra">View Weights algebra (datum)</a></p>
<p><a href="/luma-contributors/fn/spatial-weights-algebra">View Weights algebra (kernel)</a></p>
<p><a href="/luma-contributors/fn/spatial-weights-algebra">View Weights algebra (graph)</a></p>
<h3 id="gpuspatialweightssummary"><code>GPUSpatialWeightsSummary</code></h3>
<p>Summarise CSR weights into S0, S1, S2, slot counts, asymmetry, isolates and degree range.</p>
<p><a href="/luma-contributors/fn/spatial-weights-summary">View Weights summary (result)</a></p>
<p>Summary statistics of a weights matrix, written into <code>output: {statistics, counts, cardinality?}</code>.
<code>statistics</code> (<code>float32</code>, at least 3) receives <code>S0</code>,
<code>S1 = 1/2 sum (w_ij + w_ji)^2</code> and <code>S2 = sum_i (row_i + col_i)^2</code>, as in libpysal. <code>counts</code> (<code>uint32</code>,
at least 6, see <code>GPU_SPATIAL_WEIGHTS_SUMMARY_LAYOUT</code>) receives the used slots, the asymmetric slots,
the isolates, the minimum and maximum cardinality and the empty rows. The optional <code>cardinality</code> is the
per-row active neighbor count. <code>symmetryTolerance</code> accepts a numeric default (0 for exact comparison)
or a packed one-float view from <code>getGPUSpatialWeightsSummaryParameterValues</code> hosted in a
<code>GPUParameterBuffer</code>. Updating that buffer changes the reverse-weight comparison on the same compiled
graph, for both whole and chunked weights. View shapes and chunk layout stay compile-time. Sums
run in a fixed order. Isolates are rows with no active slot, the one island definition of every
statistic (libpysal <code>islands</code> for a W built without zero-weight entries); <code>emptyRows</code> counts rows with
no slot at all. Cardinality counts active slots, so a zero-weight slot is not a neighbor: this deviates
from libpysal <code>cardinalities</code>, which counts every listed neighbor, and agrees with it for a W built
without zero-weight entries (pinned against libpysal in the specs). The used slots count stays the
listed total. Connected components are not computed. A pair of unequal weights counts as two
asymmetric slots, where libpysal <code>asymmetry()</code> returns pairs.</p>
<p>Any nonzero <code>weights.status.overflow</code> or <code>candidateOverflow</code> (at matrix or chunk level) suppresses
the incomplete summary: the three statistics become NaN, the six counts and optional per-row
cardinalities become zero. Entries beyond the published statistics/counts layouts stay untouched.
Clearing all loss flags restores the results on the next encoding of the same compiled graph.</p>
<h4 id="how-it-computes-7">How it computes</h4>
<p>{/* lens:GPUSpatialWeightsSummary */}</p>
<p><a href="/luma-contributors/fn/spatial-weights-summary">View Weights summary (datum)</a></p>
<p><a href="/luma-contributors/fn/spatial-weights-summary">View Weights summary (formula)</a></p>
<p><a href="/luma-contributors/fn/spatial-weights-summary">View Weights summary (kernel)</a></p>
<p><a href="/luma-contributors/fn/spatial-weights-summary">View Weights summary (graph)</a></p>
<p>{/* parameters: GPUSpatialWeightsSummary generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuspatialweightssummary-parameters"><code>GPUSpatialWeightsSummary</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUSpatialWeightsSummary</code>.</p>
<ul>
<li>Packer: <code>getGPUSpatialWeightsSummaryParameterValues(settings?)</code>, writes <code>GPU_SPATIAL_WEIGHTS_SUMMARY_PARAMETER_LENGTH</code> (1) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUSpatialWeightsSummaryParameterValues</code>:</p>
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
<td>Non-negative absolute tolerance for counting unequal reverse weights. Defaults to 0.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpuspatialweightstranspose"><code>GPUSpatialWeightsTranspose</code></h3>
<p>Reverse every link of CSR weights, turning outgoing weights into incoming ones.</p>
<p><a href="/luma-contributors/fn/spatial-weights-transpose">View Weights transpose (result)</a></p>
<p>The CSR transpose <code>W'</code> of any <code>GPUSpatialWeights</code>, square or rectangular (libpysal <code>Graph</code> with focal and
neighbor swapped). <code>columnCount</code> (default: the row count) sets the number of rows of the result for
cross weights whose neighbor IDs index target rows; slots with a neighbor ID at or above it are dropped,
and columns that nothing reaches give empty rows. <code>output</code> is a caller-owned CSR with <code>columnCount + 1</code>
offsets and at least the input capacity in <code>neighbors</code> and <code>weights</code> (and <code>distances</code> when the input has
them); slots past <code>offsets[columnCount]</code> are zeroed. Slots are keyed by column, stable-sorted, counted, scanned and gathered, so every output
row is ascending and the result is bitwise reproducible with no atomics. The optional
<code>output.asymmetricSlots</code>
(one <code>uint32</code>, square weights only, with <code>symmetryTolerance</code>, default 0) counts the positions <code>(i, j)</code> of
the union of both patterns whose weights differ or that are present in one only, so a one-way link counts
twice and 0 means <code>W = W'</code>. Reference: libpysal 4.15 (no deviations; the check is exact by default).</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUSpatialWeightsTranspose} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSpatialWeightsTranspose>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialWeightsTranspose</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(inputs));</span></span></code></pre>
<p><code>symmetryTolerance</code> accepts a numeric default or a packed one-float view from
<code>getGPUSpatialWeightsTransposeParameterValues</code> hosted in a <code>GPUParameterBuffer</code>. Updating that
buffer changes the symmetry comparison on the same compiled graph. Equality at the tolerance is
symmetric; a missing reverse slot always differs, including when the present slot's weight is zero.
CSR values, distances and tolerance are per-frame; view shapes, column count and optional outputs
stay compile-time. The tolerance is unused when <code>asymmetricSlots</code> is omitted.</p>
<p><code>outputWeights</code> carries the input loss flags (a truncated <code>W</code> gives a truncated <code>W'</code>) and the
input <code>symmetric</code> flag for square output. Packed transpose omits input <code>count</code> and <code>requiredCount</code>:
dropping columns can change those cardinalities. Read the terminal output offset for the retained
count. Packed transpose accepts <code>output.status.inputIncomplete</code>. Use chunked output for
destination capacity diagnostics. Requested distances require source
distances on every input chunk. Writable output fields must have disjoint logical bytes, with
disjoint aligned ranges for fields bound together. A <code>'row'</code> or <code>'variance'</code> state becomes <code>'unknown'</code>;
<code>'double'</code> also becomes <code>'unknown'</code> unless the output is square and the input declares
<code>symmetric: true</code>: the handle declares no source column bound, so out-of-range neighbors can
remove normalized mass even when <code>columnCount</code> equals the row count.</p>
<h4 id="how-it-computes-8">How it computes</h4>
<p>{/* lens:GPUSpatialWeightsTranspose */}</p>
<p><a href="/luma-contributors/fn/spatial-weights-transpose">View Weights transpose (datum)</a></p>
<p><a href="/luma-contributors/fn/spatial-weights-transpose">View Weights transpose (kernel)</a></p>
<p><a href="/luma-contributors/fn/spatial-weights-transpose">View Weights transpose (graph)</a></p>
<p>{/* parameters: GPUSpatialWeightsTranspose generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpuspatialweightstranspose-parameters"><code>GPUSpatialWeightsTranspose</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUSpatialWeightsTranspose</code>.</p>
<ul>
<li>Packer: <code>getGPUSpatialWeightsTransposeParameterValues(settings?)</code>, writes <code>GPU_SPATIAL_WEIGHTS_TRANSPOSE_PARAMETER_LENGTH</code> (1) <code>float32</code> values.</li>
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
<p>{/* /parameters */}</p>
<h3 id="gpuspatialweightsvalidation"><code>GPUSpatialWeightsValidation</code></h3>
<p>Flag rows of uploaded CSR weights whose offsets, neighbour order, range, diagonal or weights break the invariants.</p>
<p><a href="/luma-contributors/fn/spatial-weights-validation">View Weights validation (result)</a></p>
<p>Checks the <code>GPUSpatialWeights</code> invariants of weights that were built elsewhere and uploaded, on the GPU:
<code>offsets[0] = 0</code>, <code>targetRowCount + 1</code> offsets in non-decreasing order with
<code>offsets[targetRowCount] &#x3C;= neighbors.length</code>, every neighbor ID below <code>columnCount</code>, strictly
ascending neighbor IDs within each row (sorted and unique), the declared diagonal policy, and
finite non-negative weights. <code>columnCount</code> is the source-row count and defaults to the target-row
count for square matrices. For cross weights pass the source bound explicitly: it is
<code>values.length / lagColumnCount</code> for a lag with <code>lagColumnCount</code> value columns; the validator's
<code>columnCount</code> counts source rows, not value columns.</p>
<p><code>diagonal: 'forbid'</code> (default) rejects every self slot; <code>'allow'</code> accepts self slots;
<code>'require-unit'</code> requires one exactly unit-weight diagonal per target row and requires
<code>columnCount >= targetRowCount</code>. Missing or nonunit required diagonals set bit 8. Do not remove
unit diagonals required by a HAC consumer. Two-row identity CSR <code>[0,1,2]</code>, <code>[0,1]</code>, <code>[1,1]</code> with
<code>diagonal: 'require-unit'</code> gives flags <code>[0,0]</code>. A rectangular two-target/three-source CSR
<code>[0,1,2]</code>, <code>[2,0]</code>, <code>[1,1]</code> with <code>columnCount: 3</code> and default forbidden diagonal also gives
<code>[0,0]</code>; under the default square bound its neighbor 2 is invalid.</p>
<p><code>output.status.invalidCount</code> (one <code>uint32</code>) receives the number of rows with at least one
violation; the optional <code>output.flags</code> (one <code>uint32</code> per row) receives the bitmask of
<code>GPU_SPATIAL_WEIGHTS_VIOLATION</code> (<code>offsets</code> 1, <code>neighborRange</code> 2, <code>order</code> 4, <code>self</code> 8, <code>weight</code> 16). Run it
once after upload and before using the weights; there is no GPU sort or dedupe, so fix a failing CSR on the
CPU. Submit validation and read the actual output buffer before submitting consumers; an attached
<code>invalidCount</code> is host-readback metadata, not an automatic GPU loss gate. A zero count certifies
the declared CSR policy, independently of producer capacity-loss flags.
<code>outputWeights</code> is the checked weights with <code>status.invalidCount</code> attached, preserving supplied
subtype fields such as <code>neighborCounts</code> by identity through both public <code>props.weights</code> and
<code>outputWeights</code>, including fields on chunk weights and inherited getters. A separate fixed-field
snapshot supplies the CSR bindings. Output maps are captured at construction, including a single
read of a status getter. <code>invalidCount</code> must be a one-word view;
use a one-word slice of a larger allocation rather than a multiword destination.</p>
<p>The GPU and CPU operation forms require a positive <code>rowCount</code> equal to <code>offsets.length - 1</code>,
including when the optional flags output is omitted. Invalid CSR contents are reported as
violation bits and counts; a disagreement in this declared shape is refused.
Both named backends capture weights, output and status maps once, so all input names and output
destinations belong to the same construction-time configuration.
Later changes to the caller's props object do not change the operation; input CSR contents
remain per-frame data.
Graph names must be distinct across all ports; in particular <code>flags</code> and <code>invalidCount</code> cannot
share a destination name. Both named constructors reject such collisions before building outputs.
Declared ports may be exposed by inherited or non-enumerable getters. Named validation,
chunk transforms and transpose status inheritance capture these fields by name; enumeration
alone does not decide whether a declared port or loss flag exists.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUSpatialWeightsValidation} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUSpatialWeightsValidation>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUSpatialWeightsValidation</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(inputs));</span></span></code></pre>
<p>Keep a separate consumer graph so its submission can follow the host check. The application
provides <code>submitValidation</code>, which submits and completes the graph above, and retains the
backing <code>Buffer</code> and byte offset of that graph's <code>invalidCount</code> view:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Buffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> invalidCountBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Buffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> invalidCountByteOffset</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> submitValidation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> () </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Promise</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> submitConsumers</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> () </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Promise</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">async</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> requireValidCSR</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">buffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Buffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">byteOffset</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Promise</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">> {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> bytes</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> await</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> buffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">readAsync</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(byteOffset, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> invalidCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(bytes.buffer, bytes.byteOffset, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (invalidCount </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`CSR validation found \${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">invalidCount</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">} invalid rows\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">await</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> submitValidation</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">await</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> requireValidCSR</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(invalidCountBuffer, invalidCountByteOffset);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">await</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> submitConsumers</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">();</span></span></code></pre>
<h4 id="how-it-computes-9">How it computes</h4>
<p>{/* lens:GPUSpatialWeightsValidation */}</p>
<p><a href="/luma-contributors/fn/spatial-weights-validation">View Weights validation (datum)</a></p>
<p><a href="/luma-contributors/fn/spatial-weights-validation">View Weights validation (kernel)</a></p>
<p><a href="/luma-contributors/fn/spatial-weights-validation">View Weights validation (graph)</a></p>
<h3 id="gpuchunkedspatialweightsvalidation"><code>GPUChunkedSpatialWeightsValidation</code></h3>
<p>Validate chunked CSR weights with one rows dispatch per chunk.</p>
<p>Runs <code>GPUSpatialWeightsValidation</code> over a <code>GPUChunkedSpatialWeights</code> whose chunks are consecutive
target-row ranges, each with its own CSR buffers. Chunk <code>c</code> checks its own offsets and capacity,
neighbor IDs against <code>columnCount</code> (the total target-row count by default), and the declared
<code>diagonal</code> policy using global target rows. <code>output.flags</code> and <code>output.status.invalidCount</code> follow
the whole-CSR contract in global row order. Dispatch count is linear in the chunk count and
results do not depend on the chunking. Read the aggregate invalid count before consumers.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUChunkedSpatialWeightsValidation} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUChunkedSpatialWeightsValidation>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUChunkedSpatialWeightsValidation</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(inputs));</span></span></code></pre>
<h4 id="how-it-computes-10">How it computes</h4>
<p>{/* lens:GPUChunkedSpatialWeightsValidation */}</p>
<h3 id="gpuchunkedspatialweightstranspose"><code>GPUChunkedSpatialWeightsTranspose</code></h3>
<p>Reverse every link of chunked CSR weights into packed or chunked CSR.</p>
<p>A larger transpose destination cannot recover omitted source neighbors. When any child supplies
capacity or completeness evidence, packed <code>candidateOverflow</code> combines root and child
nonzero <code>overflow</code> and <code>candidateOverflow</code> flags. Packed output forwards other matrix-level
input status except <code>count</code> and <code>requiredCount</code>. Both output layouts publish <code>complete</code> when
any root or chunk certificate is supplied. The certificate accounts for all input certificates
and capacity flags, including destination truncation for chunked output.
An input <code>requiredCount</code> needs its producer's final overflow flag, either at the same scope or
at the root when it covers that chunk. Verify completeness before omitting <code>converged</code>,
<code>iterationLimitReached</code> or <code>unresolvedCount</code> and passing the CSR.
Read <code>offsets[columnCount]</code> for the retained slot count. Packed output writes CSR offsets,
neighbors, weights, optional measured distances, optional <code>asymmetricSlots</code> and optional
<code>output.status.inputIncomplete</code>. Use independently chunked output when destination capacity
diagnostics are needed. Requested distances require measured
distances on every input chunk. Writable destinations must have disjoint logical bytes and,
when bound together, disjoint aligned binding ranges. The packed neighbor/weight/distance
bindings and <code>columnCount + 1</code> offsets must each fit the device limit; chunked input alone does
not remove that packed-output limit.</p>
<p>The <a href="/luma-contributors/docs/api/gpu-spatial-analysis/chunked-spatial-weights-transpose">chunked transpose guide</a>
details output layouts, capacity status and binding limits.</p>
<p>The packed-output form below remains supported. For independently partitioned output chunks,
use the caller-owned <code>output.chunks</code> layout in that guide, including a status port per chunk.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUChunkedSpatialWeightsTranspose} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUChunkedSpatialWeightsTranspose>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUChunkedSpatialWeightsTranspose</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(inputs));</span></span></code></pre>
<p>The per-frame <code>symmetryTolerance</code> view uses <code>getGPUSpatialWeightsTransposeParameterValues</code> in
both output forms. See the guide for compilation-time shapes and output-metadata semantics.</p>
<h4 id="how-it-computes-11">How it computes</h4>
<p>{/* lens:GPUChunkedSpatialWeightsTranspose */}</p>
<h3 id="gpuchunkedspatialweightstransform"><code>GPUChunkedSpatialWeightsTransform</code></h3>
<p>Standardise, kernel-weight or average reciprocal weights in chunked CSR matrices.</p>
<p>Takes the operations of <code>GPUSpatialWeightsTransform</code>. <code>row</code>, <code>binary</code> and <code>kernel</code> are row-local and run once per chunk. <code>double</code> and <code>variance</code> write per-row partials into one global array, take one fixed-order sum and apply per chunk. <code>average-reciprocal</code> transposes the chunks into one whole scratch CSR and looks the reverse weight up there, so the summed chunk capacity must fit one binding. Results equal the whole transform at any chunking, up to float32 association of the partial sums. Optional <code>output</code> entries give a destination per chunk. Reciprocal averaging requires a separate destination per chunk. Other operations write in place when a destination is omitted.
Kernel profiles include both <code>bisquare</code> and <code>quartic</code>, with the same
<code>15/16 max(1-z²,0)²</code> normalization as the whole transform.
Row, binary and kernel require fitting chunk bindings and chunk-local scratch; they allocate
no whole-matrix row partial array. Double and variance allocate <code>rowCount</code> float32 partials in
one binding, plus scalar reduction scratch. <code>average-reciprocal</code> allocates rowCount + 1 uint32 scratch
offsets plus summed chunk-capacity uint32 neighbors and float32 weights, each in one binding.
These route-specific scratch limits apply in addition to every actually bound caller view's
aligned range. An unused neighbor binding does not impose a device range limit on row, binary,
kernel, double or variance, though its graph identity is still checked.
A fixed <code>bandwidth</code> parameter view is shared by every chunk and uses
<code>getGPUSpatialWeightsTransformParameterValues</code>, exactly as for the whole-CSR transform.
Matrix-level provenance and spatial context are inherited by plain CSR chunks; child row counts
remain local. Adaptive kernels therefore accept outer-only kNN provenance.
Published chunks retain their resolved local provenance and the actual transform state, so
chunk-only kNN declarations also survive a binary transform before an adaptive kernel.</p>
<p>A chunk information or provenance field that is present but undefined does not erase the matrix
value; a defined chunk field takes precedence.
Supply the destination array directly as <code>output</code> or as <code>output.weights</code> with
<code>output.status.inputIncomplete</code>. The matrix's published certificate includes certificates and
capacity flags from the root and every chunk. Chunk layout and destination-array entries are
captured once at construction. Replacing a caller
array entry later does not redirect row-local, global-normalization or symmetrization writes;
<code>outputWeights</code> names the views actually written. Their GPU contents remain per-frame data.
Symmetrization accepts local loss-status ports on complete chunks. Its private transpose reads
only CSR views; the transformed public description retains all original loss flags so downstream
statistics still suppress incomplete neighborhoods.
Chunked variance normalization rescales a row when its squared norm overflows or underflows,
matching the whole transform. Double normalization retains nonfinite partial sums through the
global reduction so a nonfinite total produces zero weights in every chunk.
Each destination uses a separate buffer or the exact source byte range, as in the whole transform;
distinct source/destination subviews are refused for operations that read old weights. Kernels
may share the unused old-weights buffer. Chunks dispatched separately may occupy disjoint logical
ranges of one buffer, including in-place row normalization; overlapping source/destination ranges
across chunks are refused when they would clobber a later read.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUChunkedSpatialWeightsTransform} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUChunkedSpatialWeightsTransform>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">weights</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">chunked</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUChunkedSpatialWeightsTransform</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({operation: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'row'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, weights: chunked}));</span></span></code></pre>
<h4 id="how-it-computes-12">How it computes</h4>
<p>{/* lens:GPUChunkedSpatialWeightsTransform */}</p>
<h3 id="gpuchunkedspatialweightsalgebra"><code>GPUChunkedSpatialWeightsAlgebra</code></h3>
<p>Combine chunked CSR weights with row-local set algebra.</p>
<p>Supports <code>union</code>, <code>intersection</code>, <code>difference</code>, <code>symmetric-difference</code>, <code>selfWeight</code> and <code>subgraph</code> of <code>GPUSpatialWeightsAlgebra</code>. One count, scan and emit pipeline runs per chunk and writes the matching chunk of a <code>GPUChunkedSpatialWeightsOutput</code>, so output rows do not depend on the chunking, there is no repacking, and overflow is reported per chunk. Binary operands and the output must be chunked identically. <code>higherOrder</code> and <code>block</code> are not chunked; use <code>GPUSpatialWeightsAlgebra</code>.</p>
<p><code>selfWeight</code> takes a nonnegative number that remains finite when rounded to float32 or one
packed <code>float32</code> view spanning all rows in global row order.</p>
<p>Requested distance outputs require distances on each corresponding input chunk. Binary operations
always require left distances; union and symmetric difference also require right distances.
Packed and chunked transpose outputs require distances on every input chunk when distances are
requested. Construction refuses a missing measurement; omit that output when distances are unavailable.
Declared spatial contexts on either operand or its chunks must have compatible metric results (metric, effective length unit, radius and ellipsoid), and the resolved context is validated. The resolved
context is carried on the matrix and output chunks, including when only the right operand declares it.
Resolution accumulates explicit declarations: an omitted outer unit cannot hide a conflict between
two chunk units, and compatible chunk units remain explicit on the returned matrix.</p>
<p>The producer's outputWeights adds aggregate matrix overflow for destination truncation across output
chunks and <code>candidateOverflow</code> for inherited or intermediate capacity loss. If any root or
chunk supplies a certificate, the derived matrix publishes <code>complete</code>. The optional caller-owned
<code>output.status.inputIncomplete</code> reports a failed operand certificate. Writable output
ranges, including diagnostics, must be disjoint across chunks. Its chunks omit local loss fields so it can feed statistics directly; callers
retain per-chunk diagnostics in their original output allocation. Aggregate words are overwritten
on every submission, including recovery. Lattice and fuzzy-contiguity producers, which have no
bounded intermediate stage, overwrite a requested candidateOverflow with zero each submission.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUChunkedSpatialWeightsAlgebra} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Extract</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUChunkedSpatialWeightsAlgebra>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], {</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">left</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> unknown</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">right</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> unknown</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">left</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">right</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">output</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUChunkedSpatialWeightsAlgebra</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({operation: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'union'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, left, right, output}));</span></span></code></pre>
<h4 id="how-it-computes-13">How it computes</h4>
<p>{/* lens:GPUChunkedSpatialWeightsAlgebra */}</p>
<p>The <code>subgraph</code> example applies one packed <code>uint32</code> mask in global row order to five rows stored as
two CSR chunks of two and three rows, with five input slots in each chunk. An edge survives when
both endpoint mask entries are nonzero. Surviving links keep their input weights and global
neighbor IDs. Each output chunk preserves its input row range, starts its offsets at zero, and has
its own slot capacity. Each chunk's buffer views must fit their storage bindings. The example captures
the required slot count and overflow for each CSR, along with aggregate chunked capacity diagnostics.</p>
<p>Row 1 is masked and row 2 has no input neighbors. Both remain empty rows. The stored zero weight on
the link from row 0 to row 4 occupies a slot. The single-CSR comparison has expected offsets
<code>[0, 2, 2, 2, 4, 5]</code>. The corresponding chunk offsets are <code>[0, 2, 2]</code> and <code>[0, 0, 2, 3]</code>.</p>
<p><a href="/luma-contributors/lens/gpu-spatial-analysis.chunked-spatial-weights-algebra">View chunked spatial weights algebra (result)</a></p>
<p><a href="/luma-contributors/lens/gpu-spatial-analysis.chunked-spatial-weights-algebra">View chunked spatial weights algebra (datum)</a></p>
<p><a href="/luma-contributors/lens/gpu-spatial-analysis.chunked-spatial-weights-algebra">View chunked spatial weights algebra (formula)</a></p>
<p><a href="/luma-contributors/lens/gpu-spatial-analysis.chunked-spatial-weights-algebra">View chunked spatial weights algebra (kernel)</a></p>
<p><a href="/luma-contributors/lens/gpu-spatial-analysis.chunked-spatial-weights-algebra">View chunked spatial weights algebra (graph)</a></p>
<p><a href="/luma-contributors/lens/gpu-spatial-analysis.chunked-spatial-weights-algebra">View chunked spatial weights algebra (table)</a></p>
<h3 id="gpumapcoloring"><code>GPUMapColoring</code></h3>
<p>Assign each tract a colour index so that no two neighbouring tracts share one.</p>
<p><a href="/luma-contributors/fn/map-coloring">View Map coloring (result)</a></p>
<p>Consumes an adjacency pattern only, so it takes no <code>spatialContext</code>. Weights may carry their own
context; no compatibility check is needed because coloring uses only adjacency.</p>
<p>Greedy parallel graph coloring (Jones-Plassmann, largest degree first by default) over a
symmetric <code>GPUSpatialWeights</code> such as contiguity, for choropleth maps where neighbors need distinct
colors (QGIS topological coloring). <code>output.colors</code> holds one <code>uint32</code> per row,
<code>GPU_MAP_COLORING_UNCOLORED</code> for rows left unfinished. Optional outputs are <code>colorCount</code>, <code>conflictCount</code>
(pairs sharing a color; zero certifies a proper coloring only with symmetric adjacency and
completed coloring) and <code>status: {converged, iterationCount}</code>. The per-frame
<code>parameters</code> view (<code>getGPUMapColoringParameterValues({seed})</code>, <code>GPU_MAP_COLORING_PARAMETER_LENGTH</code> <code>uint32</code>
words) selects the priorities without recompiling, and <code>maximumIterations</code> (default 64, at most 1024)
bounds the rounds. The compile-time <code>priority</code> prop selects the row order:
<code>'largest-degree-first'</code> (default; Welsh-Powell order, degree is the CSR row length, ties broken by the seeded
hash and then the lowest ID) or <code>'random'</code> (seeded hash, then lowest ID). The result equals sequential greedy
coloring in that order, a proper and seed-deterministic coloring that uses at most the maximum degree plus one
colors, not the minimum number. Largest-degree-first typically saves a color on planar maps (6 versus 6 to 7
on Delaunay graphs, matching networkx <code>largest_first</code>) at about the same number of rounds. Different seeds
give different valid colorings.</p>
<p>The CPU operation honors an explicit <code>maximumIterations</code> with ascending-row sweeps: a row waits
while any higher-priority neighbor remains uncolored. It stops when every row is colored or the
budget is exhausted; <code>converged</code>, <code>iterationCount</code>, color count and uncolored sentinels describe
that partial result. GPU scheduling can complete different rows within a round, so a budgeted
CPU result need not match a GPU partial coloring or round count. Without an explicit budget the
CPU keeps its complete, single priority-ordered greedy sweep. Uncolored sentinel pairs never count
as conflicts.
Read <code>converged</code> together with <code>conflictCount</code>: a partial coloring can have zero conflicts while
some rows remain <code>GPU_MAP_COLORING_UNCOLORED</code>. An isolated row completes in one round with color 0,
<code>colorCount = 1</code>, <code>conflictCount = 0</code> and <code>converged = 1</code>; all supplied status words are rewritten
on each submission. On asymmetric inputs the conflict diagnostic counts an equal-color CSR entry
only when <code>neighbor > row</code>; a descending entry such as <code>1 -> 0</code> is not counted. Zero conflicts
therefore do not certify an asymmetric coloring as proper. Proper coloring requires a symmetric
pattern. Self slots affect degree priority and never count as conflicts.
If whole-matrix or any chunk's <code>overflow</code> or <code>candidateOverflow</code> is nonzero, every color becomes
<code>GPU_MAP_COLORING_UNCOLORED</code>; <code>colorCount</code>, <code>conflictCount</code> and <code>converged</code> become zero.
<code>iterationCount</code> retains the rounds actually run. These outputs are restored by their ordinary
writers on the next complete frame. Independently written scalar outputs may occupy disjoint
logical words of one buffer, including when a weights loss port is supplied.
The contributor captures nested view descriptors, and both operation forms capture scalar
configuration and nested input/output names once at construction. Later mutation of the caller's
budget or status-name map cannot change CPU execution
or GPU lowering; per-frame parameter-buffer contents remain mutable. GPU operation budgets are
validated against the contributor's 1024-round limit; the CPU operation permits larger budgets.
Both operation forms accept optional <code>weights.status: {overflow, candidateOverflow}</code> names.
They retain those scalar inputs and apply the same per-frame suppression and recovery contract,
including preserving <code>iterationCount</code> on incomplete inputs.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">void</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Device} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> device</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Device</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUContiguityWeights, GPUMapColoring, getGPUMapColoringParameterValues} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUMapColoring>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> adjacency</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUContiguityWeights>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">colors</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">conflictCount</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs.output;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">converged</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs.output.status </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">??</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(device, {id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'coloring'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, format: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, length: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> contiguity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUContiguityWeights</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">adjacency, criterion: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'rook'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(contiguity);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUMapColoring</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({weights: contiguity.outputWeights, parameters: parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph), output: {colors, conflictCount, status: {converged}}}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUMapColoringParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({seed: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<h4 id="how-it-computes-14">How it computes</h4>
<p>{/* lens:GPUMapColoring */}</p>
<p><a href="/luma-contributors/fn/map-coloring">View Map coloring (datum)</a></p>
<p><a href="/luma-contributors/fn/map-coloring">View Map coloring (kernel)</a></p>
<p><a href="/luma-contributors/fn/map-coloring">View Map coloring (graph)</a></p>
<p>{/* parameters: GPUMapColoring generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpumapcoloring-parameters"><code>GPUMapColoring</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUMapColoring</code>.</p>
<ul>
<li>Packer: <code>getGPUMapColoringParameterValues(settings?)</code>, writes <code>GPU_MAP_COLORING_PARAMETER_LENGTH</code> (1) <code>uint32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUMapColoringParameterValues</code>:</p>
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
<td><code>seed</code> (optional)</td>
<td><code>number</code></td>
<td>Seed of the hashed priorities, a uint32. Default 0. Different seeds give different valid colorings (with <code>'largest-degree-first'</code> the seed only orders rows of equal degree).</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>`};export{e as default};