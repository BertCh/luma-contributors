var e={slug:`api/gpu-network/point-process`,title:`Network point processes`,html:`<h1 id="network-point-processes">Network point processes</h1>
<p>Import from <code>@luma-contributors/analysis/gpu-network</code>.</p>
<p><code>GPUNetworkKernelDensity</code> estimates network intensity from supplied shortest-path distances and edge-length quadrature. <code>GPUNetworkInhomogeneousK</code> computes a distinct intensity-reweighted K statistic with optional Ang shell correction. See <a href="/luma-contributors/docs/api/gpu-spatial-analysis/point-process">the point-process contracts</a> for formulas, bounds, and status semantics.</p>
<p>These executable scenarios use a three-node chain with two endpoint events. Each result is a GPU readback. The intensity values and shortest-path tables are explicit inputs.</p>
<h2 id="gpunetworkkerneldensity"><code>GPUNetworkKernelDensity</code></h2>
<p>Provide one <code>uint32</code> word per query in <code>output.validity</code>. The contributor writes 1 for a
usable intensity and 0 when invalid data, an unsupported event, or incomplete matrix evidence
prevents the estimate. Request the one-row <code>uint32</code> destination <code>output.status.invalidCount</code>
to count zero-validity rows on the GPU. Omit <code>output.status</code> when neither diagnostic is requested.</p>
<p>Each <code>excludedEventIds</code> word below <code>eventCount</code> excludes that event from the query's intensity.
The sentinel <code>0xffffffff</code> includes all events, as does omitting the view. Any other word sets
that query's intensity to NaN and validity to 0, contributing one to <code>output.status.invalidCount</code>
when requested. Exclusion words affect only the query intensity and its validity. Kernel mass
uses the supplied quadrature, and the matrix certificate covers distance support.</p>
<p>A <code>GPUNetworkCostMatrix</code> stopped at <code>maximumIterations</code>, or built with a <code>costLimit</code> below
<code>bandwidth</code>, leaves <code>+Infinity</code> inside the kernel support, which reads as disconnected. Pass the
matrix <code>status.converged</code> as <code>costsComplete</code> and its <code>costLimit</code> view as <code>costLimit</code>.
Without a certificate destination, failed supplied evidence writes NaN to intensity and mass
and sets every query's <code>output.validity</code> to 0. Request the one-row <code>uint32</code> destination
<code>output.status.complete</code> to retain incumbent intensity and mass. The certificate is 1 only when
the matrix is complete and <code>bandwidth</code>
does not exceed its supplied horizon. Inspect that certificate before consuming incumbents as
complete estimates. A NaN horizon fails the comparison; an omitted horizon makes the caller
responsible for supplying distances over the entire kernel support.</p>
<p>{/* lens:GPUNetworkKernelDensity */}</p>
<p><a href="/luma-contributors/fn/network-kernel-density">View Network kernel density (result)</a></p>
<p><a href="/luma-contributors/fn/network-kernel-density">View Network kernel density (graph)</a></p>
<h2 id="gpunetworkinhomogeneousk"><code>GPUNetworkInhomogeneousK</code></h2>
<p>This is the intensity-reweighted network K statistic, with arc-length distance inputs,
per-radius invalidity bits and explicit pair work limits. See
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/point-process#inhomogeneous-network-k">Inputs, outputs and limits</a>.
It accepts at most 1,024 events and 256 radii. The separate homogeneous <code>GPUNetworkKFunction</code>
accepts at most 92,682 events (<code>GPU_NETWORK_K_FUNCTION_MAXIMUM_EVENT_COUNT</code>) so the possible
unordered-pair count fits uint32, and 2–1,024 bands. These are construction caps, not throughput
claims. Density estimates and the two K statistics have distinct normalization contracts.</p>
<p>{/* lens:GPUNetworkInhomogeneousK */}</p>
<p><a href="/luma-contributors/fn/network-inhomogeneous-k">View Inhomogeneous network K (result)</a></p>
<p><a href="/luma-contributors/fn/network-inhomogeneous-k">View Inhomogeneous network K (graph)</a></p>`};export{e as default};