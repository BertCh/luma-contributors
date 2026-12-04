var e={slug:`api/gpu-terrain/expansion-lenses`,title:`Terrain hydrology recordings`,html:`<h1 id="terrain-hydrology-recordings">Terrain hydrology recordings</h1>
<p><a id="expansion-computation-lenses"></a></p>
<p>Import from <code>@luma-contributors/analysis/gpu-terrain</code>.</p>
<p>These executable examples use an explicit synthetic 3 × 3 grid. Each graph runs the named public contributor and records real GPU inputs and outputs. The graph rung exposes procedural stages and completeness evidence.</p>
<h2 id="recordings-by-task">Recordings by task</h2>
<p>Start from the <a href="/luma-contributors/docs/api/gpu-terrain/operators#gputerrainflow">terrain hydrology contracts</a>,
<a href="/luma-contributors/docs/api/gpu-terrain/height-above-drainage">HAND and fractional drainage</a>, or
<a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing">terrain processing</a>. For related operations see
<a href="/luma-contributors/docs/api/gpu-raster/expansion#morphology-and-surface-preparation">raster morphology</a>,
<a href="/luma-contributors/docs/api/gpu-raster/expansion#costs-and-travel">cost surfaces</a>, and
<a href="/luma-contributors/docs/api/gpu-raster/expansion#geometry-and-coverage">geometry and coverage</a>.
Historical capability IDs and class fragments below remain stable.</p>
<h2 id="gputerrainflowdistance">GPUTerrainFlowDistance</h2>
<p><a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing">Inputs, outputs and limits</a>.</p>
<p>{/* lens:GPUTerrainFlowDistance */}</p>
<p>Follow each D8 receiver and sum affine transition lengths until a stream or terminal cell; cycles and truncated paths stay unresolved.</p>
<p><a href="/luma-contributors/fn/terrain-flow-distance">View Downstream flow distance (graph)</a></p>
<h2 id="gputerrainstreamnetwork">GPUTerrainStreamNetwork</h2>
<p><a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing">Inputs, outputs and limits</a>.</p>
<p>{/* lens:GPUTerrainStreamNetwork */}</p>
<p>Trace valid stream reaches between headwaters, confluences and outlets, retaining original raster identities and affine cell-center vertices.</p>
<p><a href="/luma-contributors/fn/terrain-stream-network">View Stream network reaches (graph)</a></p>`};export{e as default};