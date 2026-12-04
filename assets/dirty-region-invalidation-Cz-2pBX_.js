var e={slug:`api/analysis-core/dirty-region-invalidation`,title:`Dirty-region invalidation`,html:`<h1 id="dirty-region-invalidation">Dirty-region invalidation</h1>
<h2 id="gpudirtyregioninvalidation"><code>GPUDirtyRegionInvalidation</code></h2>
<p>Add <code>GPUDirtyRegionInvalidation</code> from <code>@luma-contributors/analysis/analysis-core</code> to a
caller-owned command graph with <code>graph.add(producer)</code>. It refreshes an ordered chain of local
raster stages after an edit to one common pixel grid. Stage order, per-stage radii, WGSL and view
layouts are fixed when you construct the contributor. View contents can change on every replay.</p>
<h3 id="inputs-and-persistent-caches">Inputs and persistent caches</h3>
<p>Set <code>width</code> and <code>height</code> to the grid dimensions and declare a <code>radius</code> per stage. The integer
radius bounds influence along either axis in pixels. A pointwise stage uses radius zero. Supply
WGSL defining <code>fn recomputeDirtyCell(column: u32, row: u32, cellIndex: u32)</code>. The shader can use
<code>RASTER_WIDTH</code>, <code>RASTER_HEIGHT</code> and each binding's element offset, named <code>&#x3C;name>Offset</code>.
Use the raster's native row order and handle affine-aware calculations, validity, nodata and
raster edges in the stage. A wrapped or global dependency requires a radius that covers the
distant influence. A published <code>GPURasterHaloStage.requiredHalo</code> can supply a conservative
scalar radius where its footprint applies.</p>
<p>Each <code>kind: 'raster'</code> binding contains exactly <code>width * height</code> packed scalar rows. Use a
read-only <code>kind: 'auxiliary'</code> binding for a nonempty parameter or lookup view. Each writable
binding must be an imported persistent raster cache. A stage can read external inputs and
earlier caches. Keep a single graph handle for each writable physical allocation. The
per-cell function must deterministically overwrite that cell in every writable cache from
its inputs. It can read clean halo cells. Barriers, reads from later caches and dependencies
on neighbors written in the same pass fall outside this contract.</p>
<h3 id="replay">Replay</h3>
<p>Before the first encoding, pack <code>[0, 0, width, height]</code> into the five-word <code>uint32</code> parameter
buffer to seed all caches. Keep those imports between submissions. For later edits, pass a
half-open <code>[minimumColumn, minimumRow, maximumColumn, maximumRow]</code> covering every changed cell
since the caches were current. When only a stage parameter changes, pass the full raster and
the zero-based <code>firstStage</code> whose inputs changed. Reseed the chain if its caches are replaced.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUDirtyRegionInvalidation,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUDirtyRegionInvalidationParameterValues,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUDirtyRegionInvalidationProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Buffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> props</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUDirtyRegionInvalidationProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> parameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Buffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// backing storage for props.parameters at byte offset zero</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUDirtyRegionInvalidation</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(props));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">parameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUDirtyRegionInvalidationParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, props.width, props.height]));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Encode and submit the seed pass. For later encodings, write the edited bounds:</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// parameters.write(getGPUDirtyRegionInvalidationParameterValues([6, 7, 10, 11]));</span></span></code></pre>
<h3 id="plan-outputs-and-limits">Plan outputs and limits</h3>
<p>The GPU clips the edit to the raster, dilates the exact rectangle once per stage, and clips again.
Each selected 8×8 tile runs one indirect workgroup. Partial edge tiles skip out-of-grid lanes.
Tile rounding stays local to dispatch. Subsequent stages use the exact rectangle. A selected tile
may recompute unchanged cells. Deterministic, complete per-cell writes produce the same cached
values as full recomputation when the edit and radii cover every actual dependency.</p>
<table>
<thead>
<tr>
<th>Caller-owned output</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>output.stages[i].pixelBounds</code></td>
<td>Four half-open <code>uint32</code> edges, or four zeros for an empty region.</td>
</tr>
<tr>
<td><code>output.stages[i].tileMask</code></td>
<td>One <code>uint32</code> flag per tile in row-major order, with <code>ceil(width / 8) * ceil(height / 8)</code> rows.</td>
</tr>
<tr>
<td><code>output.stages[i].status.count</code></td>
<td>Exact tile count for stage <code>i</code>.</td>
</tr>
<tr>
<td><code>output.status.complete</code></td>
<td>One for a well-formed edit plan, including a valid empty edit.</td>
</tr>
<tr>
<td><code>output.status.invalidCount</code></td>
<td>One for reversed raw bounds or a <code>firstStage</code> outside the chain. Otherwise zero.</td>
</tr>
</tbody>
</table>
<p>Status fields are one-word <code>uint32</code> views. Empty or wholly out-of-raster edits and malformed
edits clear the bounds, masks and counts and preserve the caches. Cover any edits skipped by
a malformed plan in the next valid submission. Completion certifies the plan. Cache freshness
depends on the caller's edit and stage contracts.</p>
<p>The contributor supports up to 33,554,432 cells and 1–64 stages. A stage can bind up to seven
caller buffers plus the internal bounds binding, subject to the graph device's binding limits.
Its radius can range from zero to the larger raster dimension.</p>
<p>The focal mean, unit-grid Sobel slope and threshold fixture uses clamped edges and finite input
magnitudes up to <code>1e17</code> to keep the raw Sobel norm within float32 range. The GPU spec compares
its incremental caches word for word with full dispatch of the same kernels. Its separate
comparison with published full-grid operators accounts for rounding near the threshold.</p>
<p>{/* lens:GPUDirtyRegionInvalidation */}</p>
<p>Computation lens coverage is pending a pack operator, formula, edit-and-replay scenario,
directives and a captured record.</p>
<p>{/* parameters: GPUDirtyRegionInvalidation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpudirtyregioninvalidation-parameters"><code>GPUDirtyRegionInvalidation</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/analysis-core</code>: <code>GPUDirtyRegionInvalidation</code>.</p>
<ul>
<li>Packer: <code>getGPUDirtyRegionInvalidationParameterValues(pixelBounds, firstStage?)</code>, writes the <code>uint32</code> parameter view.
<ul>
<li><code>pixelBounds</code> (<code>GPURasterPixelBounds</code>)</li>
<li><code>firstStage</code> (<code>number</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>`};export{e as default};