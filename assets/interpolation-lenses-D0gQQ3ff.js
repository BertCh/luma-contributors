var e={slug:`api/gpu-spatial-analysis/interpolation-lenses`,title:`Executable interpolation lenses`,html:`<h1 id="executable-interpolation-lenses">Executable interpolation lenses</h1>
<p>These examples use six explicitly synthetic planar sites with response <code>2 + 0.5x - 0.25y</code> and four interior query sites. Every result is produced by the GPU contributor and captured with its graph, input views, settings and status outputs. The <a href="/luma-contributors/docs/api/gpu-spatial-analysis/interpolation-expansion">interpolation contracts</a> describe model assumptions, bounds and numerical failure policies.</p>
<h2 id="local-universal-kriging">Local universal kriging</h2>
<p>{/* lens:GPULocalKriging */}</p>
<p><a href="/luma-contributors/fn/local-kriging">View Local kriging (result)</a></p>
<p><a href="/luma-contributors/fn/local-kriging">View Local kriging (graph)</a></p>
<p>The sample observation rows contain response, measurement-error variance <code>0.1</code>, variable index and validity. The result includes the latent point variance and numerical conditioning evidence.</p>
<h2 id="local-thin-plate-interpolation">Local thin-plate interpolation</h2>
<p>{/* lens:GPULocalRBF */}</p>
<p><a href="/luma-contributors/fn/local-rbf">View Local radial basis functions (result)</a></p>
<p><a href="/luma-contributors/fn/local-rbf">View Local radial basis functions (graph)</a></p>
<p>The graph retains six neighbors per query and captures prediction, pivot ratio, retained count and status. These are point predictions with explicitly permitted extrapolation in the general API; this dataset uses interior queries.</p>
<h2 id="sibson-natural-neighbors">Sibson natural neighbors</h2>
<p>{/* lens:GPUNaturalNeighbor */}</p>
<p><a href="/luma-contributors/fn/natural-neighbor">View Natural neighbor (result)</a></p>
<p><a href="/luma-contributors/fn/natural-neighbor">View Natural neighbor (graph)</a></p>
<p>The example captures all 24 query/sample weights together with cell area, contributing count and status. Inspect weight partition and affine precision; outside-hull invalidity is covered by the API's numerical tests.</p>
<h2 id="conditional-gaussian-simulation">Conditional Gaussian simulation</h2>
<p>{/* lens:GPUConditionalGaussianSimulation */}</p>
<p><a href="/luma-contributors/fn/conditional-gaussian-simulation">View Conditional Gaussian simulation (result)</a></p>
<p><a href="/luma-contributors/fn/conditional-gaussian-simulation">View Conditional Gaussian simulation (graph)</a></p>
<p>The result view shows the first realization. Captures also include all 64 realization values, four conditional mean/variance pairs and each replicate's factorization status. The seeded field is stochastic; its individual realization need not reproduce the affine data trend.</p>`};export{e as default};