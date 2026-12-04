var e={slug:`api/gpu-raster/raster-diffusion`,title:`Raster diffusion`,html:`<h1 id="raster-diffusion">Raster diffusion</h1>
<h2 id="gpurasterdiffusion"><code>GPURasterDiffusion</code></h2>
<p>Import <code>GPURasterDiffusion</code> from <code>@luma-contributors/analysis/raster-analysis</code> and attach it with
<code>graph.add(new GPURasterDiffusion(props))</code>. Supply a row-major planar raster with axis-aligned
square cells and uniform ground distances. The caller initializes an imported, nontransient
<code>float32</code> state band with identity calibration and allocates a distinct, source-sized
<code>output.alternate</code> view. After every submission, the latest state is in <code>state.storage.values</code>
regardless of swap parity. The alternate is scratch. A state cell with NaN or zero validity
retains its value and closes every incident face.</p>
<h3 id="diffusion-and-boundary-conditions">Diffusion and boundary conditions</h3>
<p>The default <code>method: 'explicit'</code> uses forward time and centered space (FTCS), exchanging flux
across four faces per cell. The optional <code>diffusivity</code> band supplies calibrated nonnegative cell
coefficients. A shared face uses their harmonic mean. A zero coefficient closes the face. With
no band, the solver uses <code>uniformDiffusivity</code>. The optional <code>source</code> band supplies a signed field
change per unit time, integrated once per step.</p>
<p>The default <code>boundary: 'neumann'</code> gives exterior faces zero flux. With <code>'dirichlet'</code>, valid cells
on the outermost rows and columns are pinned to <code>dirichletValue</code> from the first update and ignore
their source rates.</p>
<p><code>method: 'implicit-jacobi'</code> holds the old state fixed on the backward-Euler right-hand side and
compares the infinity norm of the diagonally scaled residual with <code>solverTolerance</code>. The
default budget is 64 updates per step. A zero budget checks the initial guess. If the budget is
exhausted, the graph commits the latest iterate and proceeds to the next step.</p>
<p>The first residual check uses the initial guess, even when updates are available. The residual
sum recovers local float32 addition errors so that a small term can survive cancellation.
If an open face has a positive weight that rounds to zero after diagonal scaling, that cell
contributes to <code>invalidCount</code>. The solve clears convergence and completeness and retains the
last completed time step. The optional <code>iterationLimitReached</code> view reports exhaustion in
any committed step.</p>
<p>For a cell-centered cosine mode <code>(k, l)</code> on a constant-diffusivity Neumann grid of width <code>W</code>,
height <code>H</code> and spacing <code>h</code>, the discrete negative-Laplacian eigenvalue is
<code>λ = 4 (sin²(π k / (2 W)) + sin²(π l / (2 H))) / h²</code>. Each backward-Euler step divides
the mode amplitude by <code>1 + timeStep * diffusivity * λ</code>.</p>
<h3 id="per-submission-parameters">Per-submission parameters</h3>
<p>Pack these six <code>float32</code> values in order with <code>getGPURasterDiffusionParameterValues</code>. Write the
packed values to a <code>GPUParameterBuffer</code> before submission.</p>
<table>
<thead>
<tr>
<th>Setting</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>timeStep</code></td>
<td>Positive time increment per step.</td>
</tr>
<tr>
<td><code>uniformDiffusivity</code></td>
<td>Scalar diffusivity when no band is supplied. Defaults to zero.</td>
</tr>
<tr>
<td><code>dirichletValue</code></td>
<td>Fixed value for active outer cells in Dirichlet mode. Defaults to zero.</td>
</tr>
<tr>
<td><code>solverTolerance</code></td>
<td>Absolute tolerance for the scaled backward-Euler residual. Defaults to <code>1e-6</code>.</td>
</tr>
<tr>
<td><code>massTolerance</code></td>
<td>Relative tolerance for optional Neumann mass diagnostics. Defaults to <code>1e-5</code>.</td>
</tr>
<tr>
<td>Spacing derived from <code>grid.affine</code></td>
<td>Effective square cell spacing.</td>
</tr>
</tbody>
</table>
<p>Pass the submission's raster metadata as <code>grid</code> in the packer options with the same compiled
dimensions. Omission selects the spacing from the construction affine.
Band contents, validity and packed parameters can change on replay. The grid, band layouts,
method, boundary, construction bounds and step budgets are fixed. Time and cell area must be
positive normal <code>float32</code> values. The maximum diffusivity must be zero or a positive normal
<code>float32</code>. The GPU rejects an effective spacing below the construction grid spacing.</p>
<p><code>maximumTimeStep * maximumDiffusivity / cellSize²</code> at the construction spacing must be at most
0.25 for explicit FTCS or 65,536 for implicit Jacobi. One graph contribution supports 1–1,024
steps and 0–512 implicit updates per step, within a 32,768 estimated command-node budget. Packed
face indexing allows up to 1,073,741,823 cells. Device limits bind first because face weights
need 16 bytes per cell in a single storage binding.</p>
<p>The graph checks <code>maxStorageBuffersPerShaderStage</code> before reserving scratch. Implicit Jacobi
requires eight storage-buffer bindings per shader stage. Explicit FTCS requires seven, or
eight when the state has a validity view and both optional bands are present.</p>
<p>The optional <code>diffusivity</code> and <code>source</code> texture views can come from the ESM or CommonJS entry
of <code>@luma.gl/graph/gpu-core</code>. They must match the raster extent and band format, have sampled
usage and belong to the graph receiving the contributor.</p>
<h3 id="status-and-mass-balance">Status and mass balance</h3>
<p>Every status view holds one <code>uint32</code>. Out-of-envelope parameters, invalid active inputs or
arithmetic overflow set <code>invalidCount</code> and leave the last completed time step in <code>state</code>.
A positive face weight that rounds to zero is invalid and clears completeness before any
evolution.</p>
<table>
<thead>
<tr>
<th>Status view</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>converged</code>, <code>complete</code> (optional)</td>
<td>One when every step completed and every implicit solve met tolerance.</td>
</tr>
<tr>
<td><code>iterationCount</code> (optional)</td>
<td>Counts committed explicit steps or accepted Jacobi updates of committed steps.</td>
</tr>
<tr>
<td><code>iterationLimitReached</code>, <code>approximation</code> (optional)</td>
<td>One when any committed implicit step exhausted its update budget.</td>
</tr>
<tr>
<td><code>invalidCount</code> (optional)</td>
<td>Counts rejected cells or flags an invalid parameter record.</td>
</tr>
<tr>
<td><code>massConserved</code> (optional, Neumann only)</td>
<td>One when a conservative mass error bound meets the tolerance.</td>
</tr>
</tbody>
</table>
<p>The optional Neumann <code>output.massBalance</code> contains four <code>float32</code> values for mass before,
mass after, integrated source mass and <code>after - before - sourceMass</code>. Each mass is scaled by
the effective cell area. The solver uses deterministic 96-bit fixed-point sums of stored
cellwise changes and integrated forcing to compute the balance error. The mass flag compares
a conservative error bound against <code>massTolerance * max(1, abs(before), abs(after), abs(sourceMass))</code>.
Quantization uncertainty can clear the flag even when the reported balance rounds to zero.
An invalid run or unrepresentable mass diagnostic writes NaN to the record and clears the flag.
Check convergence and mass balance independently for bounded implicit solves.</p>
<p>{/* lens:GPURasterDiffusion */}</p>
<p>{/* parameters: GPURasterDiffusion generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterdiffusion-parameters"><code>GPURasterDiffusion</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterDiffusion</code>.</p>
<ul>
<li>Packer: <code>getGPURasterDiffusionParameterValues(options)</code>, writes <code>GPU_RASTER_DIFFUSION_PARAMETER_LENGTH</code> (6) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterDiffusionParameterValues</code>:</p>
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
<td><code>timeStep</code></td>
<td><code>number</code></td>
<td>Per-step time increment, in the time units of the diffusivity and source rate.</td>
</tr>
<tr>
<td><code>uniformDiffusivity</code> (optional)</td>
<td><code>number</code></td>
<td>Scalar diffusivity when no band is supplied. Defaults to zero; ignored with a band.</td>
</tr>
<tr>
<td><code>dirichletValue</code> (optional)</td>
<td><code>number</code></td>
<td>Value imposed on valid outermost raster cells for Dirichlet boundaries. Defaults to zero.</td>
</tr>
<tr>
<td><code>solverTolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Absolute infinity-norm tolerance on the diagonally scaled backward-Euler residual. Defaults to 1e-6.</td>
</tr>
<tr>
<td><code>massTolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Neumann relative mass tolerance, with a unit floor on the reference mass. Defaults to 1e-5.</td>
</tr>
<tr>
<td><code>grid</code> (optional)</td>
<td><code>GPURasterMetadata</code></td>
<td>Raster metadata for this submission. Omission uses the construction grid's affine.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>`};export{e as default};