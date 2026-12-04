var e={slug:`api/analysis-core/ensemble-kalman-filter`,title:`Ensemble Kalman filter`,html:`<h1 id="ensemble-kalman-filter">Ensemble Kalman filter</h1>
<h2 id="gpuensemblekalmanfilter"><code>GPUEnsembleKalmanFilter</code></h2>
<p>Add <code>new GPUEnsembleKalmanFilter(props)</code> to a GPU command graph to update a scalar ensemble
on a unit-spaced, nonperiodic rectangular grid. The forecast driver supplies the ensemble and
measurements for each assimilation cycle. Each point observation samples one grid cell. Repeated
cell indices are supported, with independent errors for each measurement.</p>
<table>
<thead>
<tr>
<th>Port</th>
<th>Layout</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>background</code></td>
<td>Exactly <code>width * height * memberCount</code> packed <code>float32</code> values, in row-major cell order with consecutive members per cell.</td>
</tr>
<tr>
<td><code>observations.cellRows</code></td>
<td>One packed <code>uint32</code> grid cell index per observation.</td>
</tr>
<tr>
<td><code>observations.values</code></td>
<td>One packed <code>float32x2</code> pair <code>[measurement, error variance]</code> per observation. The variance must be positive and finite.</td>
</tr>
<tr>
<td><code>observations.mask</code></td>
<td>Optional packed <code>uint32</code>, one word per observation. Zero skips the observation.</td>
</tr>
<tr>
<td><code>perturbations</code></td>
<td>Stochastic mode only. Packed <code>float32</code> independent standard normals, one per observation and member, in observation-major order.</td>
</tr>
<tr>
<td><code>parameters</code></td>
<td>Two packed <code>float32</code> words <code>[inflation, localizationRadius]</code>. Inflation multiplies forecast covariance. The radius is used by LETKF.</td>
</tr>
<tr>
<td><code>output.values</code></td>
<td>Packed <code>float32</code> analysis ensemble in the same layout as the forecast.</td>
</tr>
<tr>
<td><code>output.validity</code></td>
<td>One packed <code>uint32</code> flag per cell. An unresolved cell has flag zero and all its members are NaN.</td>
</tr>
<tr>
<td><code>output.status</code></td>
<td>Seven named one-row <code>uint32</code> views.</td>
</tr>
</tbody>
</table>
<p>Import the caller-owned views into the graph using storage buffers. Writable views use disjoint
aligned ranges and are disjoint from the inputs. Import a physical buffer once when any view of
it is writable. The graph owns scratch and leaves extra capacity in the two main outputs
untouched. Dimensions, method, sweep budget and view layouts are fixed at construction. Buffer
contents can be replaced between submissions. The stochastic method requires perturbations even
when the observation batch is empty. Use a zero-length view in that case. A caller generating
perturbations with <code>GPUCounterRandomStream</code> should use a distinct key per observation, member and
assimilation cycle.</p>
<h3 id="local-ensemble-transform-kalman-filter">Local ensemble transform Kalman filter</h3>
<p>Set <code>method: 'letkf'</code> to solve each cell with observations within the inclusive Euclidean
<code>localizationRadius</code> in grid cells. Radius zero uses observations at that cell. The distance
comparison uses the exact integer squared separation and the floor of the squared encoded
float32 radius. A cell with no selected observations returns the inflated forecast. Inflation
scales centered ensemble members by the square root of the covariance multiplier.</p>
<p>With ensemble size $k$, forecast anomalies $X$, observation anomalies $Y$, inflation $\\rho$,
independent measurement covariance $R$, and innovation $y-\\bar y$, define
$U=\\sqrt{\\rho/(k-1)}X$, $Q=\\sqrt{\\rho/(k-1)}R^{-1/2}Y$, $d=R^{-1/2}(y-\\bar y)$,
and $M=I+Q^TQ$. LETKF adds the mean correction $UM^{-1}Q^Td$ and right-multiplies the
inflated centered members by the symmetric inverse square root $M^{-1/2}$. It recenters the
transformed anomalies before adding the analysis mean.
<a href="https://doi.org/10.1016/j.physd.2006.11.008">Hunt, Kostelich and Szunyogh (2007), equations 20–25 and algorithm steps 5–8</a></p>
<p>One-sided cyclic Jacobi orthogonalizes the columns of $Q$ in the eigenvector basis. The rotated
precision diagonal is the squared column norms plus one. Convergence compares each off-diagonal
magnitude divided by the geometric mean of its two precision diagonal entries against
$10^{-6}$. For $m$ selected observations, one sweep takes $O(k^2(m+k))$ work per cell, following
a scan of the input observations. A storage workspace is reused over groups of up to 256 cells.
At the largest supported member and observation counts the local workspace uses 12.125 MiB.</p>
<h3 id="global-stochastic-ensemble-kalman-filter">Global stochastic ensemble Kalman filter</h3>
<p>Set <code>method: 'stochastic'</code> to use all accepted observations for the whole grid. A streaming QR
factorization reduces the augmented matrix $[I;Q]$. It also rotates each member's right-hand side
$[\\sqrt{k-1}e_i;d+\\epsilon_i]$, where $e_i$ selects member $i$ and $\\epsilon_i$ contains that
member's standard-normal perturbations. Back substitution gives ensemble-space weights. Applying
$U$ and adding the forecast mean gives the analysis. This route uses one global solve and up to
32 KiB of factorization workspace at 64 members.
<a href="https://doi.org/10.1175/1520-0493(1998)126%3C1719:ASITEK%3E2.0.CO;2">Burgers, van Leeuwen and Evensen (1998)</a></p>
<h3 id="status-and-limits">Status and limits</h3>
<table>
<thead>
<tr>
<th>Status view</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>approximation</code></td>
<td>One when any LETKF cell used its last finite iterate at the sweep limit.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>One when all solves converged and no unmasked observation was rejected.</td>
</tr>
<tr>
<td><code>converged</code></td>
<td>One when no cell was unresolved or reached its sweep limit.</td>
</tr>
<tr>
<td><code>invalidCount</code></td>
<td>Number of malformed unmasked observations skipped.</td>
</tr>
<tr>
<td><code>iterationCount</code></td>
<td>Maximum completed Jacobi sweep count across cells. Zero in stochastic mode.</td>
</tr>
<tr>
<td><code>iterationLimitReached</code></td>
<td>One when any LETKF cell reached its sweep limit before convergence.</td>
</tr>
<tr>
<td><code>unresolvedCount</code></td>
<td>Number of cells with unusable inputs or a nonfinite analysis.</td>
</tr>
</tbody>
</table>
<p>LETKF defaults to 16 sweeps per cell and accepts <code>maximumIterations</code> from zero through 32.
With zero sweeps, a coupled local system can publish a finite diagonal approximation. Omit
<code>maximumIterations</code> in stochastic mode. The reference implementation accepts 2–64 members,
0–128 observations and up to 1,048,576 cells, subject to the device's storage binding limit.
At 64 members, a 128 MiB storage binding fits 524,288 cells. The named construction limits are
<code>MAXIMUM_ENSEMBLE_KALMAN_MEMBER_COUNT</code>, <code>MAXIMUM_ENSEMBLE_KALMAN_OBSERVATION_COUNT</code>,
<code>MAXIMUM_ENSEMBLE_KALMAN_CELL_COUNT</code> and <code>MAXIMUM_ENSEMBLE_KALMAN_ITERATIONS</code>.</p>
<p>Nonidentity updates require float32-representable centered differences and intermediate
increments. The forecast mean is represented as an anchor member and a separate displacement
to preserve small innovations. A cell with no selected observations and unit inflation copies
finite forecast members across the full float32 range. Invalid live parameters make cells
unresolved. Fixed input bytes and perturbations replay deterministically on the same adapter.</p>
<p>{/* lens:GPUEnsembleKalmanFilter */}</p>
<p>{/* parameters: GPUEnsembleKalmanFilter generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuensemblekalmanfilter-parameters"><code>GPUEnsembleKalmanFilter</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/analysis-core</code>: <code>GPUEnsembleKalmanFilter</code>.</p>
<ul>
<li>Packer: <code>getGPUEnsembleKalmanFilterParameterValues(parameters?)</code>, writes the <code>float32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUEnsembleKalmanFilterParameterValues</code>:</p>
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
<td><code>inflation</code> (optional)</td>
<td><code>number</code></td>
<td>Prior covariance multiplier. Its square root scales anomalies about the mean. Defaults to 1.</td>
</tr>
<tr>
<td><code>localizationRadius</code> (optional)</td>
<td><code>number</code></td>
<td>Inclusive LETKF cut-off in grid cells. Zero uses only collocated observations. Defaults to 0.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuparticlefilterlocalization"><code>GPUParticleFilterLocalization</code></h2>
<p>Add <code>new GPUParticleFilterLocalization(props)</code> to a GPU command graph for one seeded bootstrap
filter step. Supply 1–4,096 prior poses in packed <code>float32x3</code> rows <code>[x, y, heading]</code> and one packed
<code>float32</code> prior mass per pose. Headings are counterclockwise from positive x in radians. Their
input magnitudes may reach one full turn. Poses, odometry and observations share a planar frame
with the native metric. Local position and length magnitudes are bounded by
<code>MAXIMUM_PARTICLE_LOCALIZATION_LENGTH</code> (2^24 native units).</p>
<p><code>getGPUParticleFilterLocalizationParameterValues</code> packs seven <code>float32</code> words. Forward and
lateral displacement rotate by the prior heading. The GPU adds independent Gaussian motion
increments and wraps the updated heading to <code>[-π, π)</code>. Motion and noise default to zero.
<code>getGPUParticleFilterLocalizationRandomKeyValues</code> packs <code>[seed, scenario, step]</code> into three
<code>uint32</code> words. The counter stream uses draws 0–2 for motion at each row and draw 3 at row zero
for resampling. Advance <code>step</code> between filter steps. Fixed input bytes and key allow replay
on the same adapter.</p>
<h3 id="observation-likelihood">Observation likelihood</h3>
<ul>
<li><code>observation.kind = 'occupancy'</code> takes one packed <code>float32</code> band of raw occupancy probabilities
and its grid affine. The likelihood is <code>1 - P(occupied)</code>. Off-grid, masked, no-data and fully
occupied cells have zero likelihood. Area pixels are half-open in pixel coordinates. Point
pixels use the nearest cell, with ties assigned to the higher index. The affine lookup removes
the high and low origin words before applying the inverse axes. A finite no-data value is
compared in float32. <code>MAXIMUM_PARTICLE_LOCALIZATION_GRID_CELL_COUNT</code> allows up to 16,777,216
cells with one packed storage binding per raster field.</li>
<li><code>observation.kind = 'range'</code> takes one <code>float32x4</code> row
<code>[landmarkX, landmarkY, range, standardDeviation]</code>, packed by
<code>getGPUParticleFilterLocalizationRangeValues</code>. The GPU validates the row once per step. The
Gaussian likelihood uses the residual between the predicted Euclidean range and the observed
range. Coordinate subtraction, norm and residual formation use double-single arithmetic. Two
passes select the smallest residual magnitude by its high and low limbs. Centering factors the
difference of squared residuals before rounding the factors to float32. The standard deviation must be at least
<code>MINIMUM_PARTICLE_LOCALIZATION_RANGE_STANDARD_DEVIATION</code> (2^-16 native units).</li>
</ul>
<h3 id="posterior-and-resampling">Posterior and resampling</h3>
<table>
<thead>
<tr>
<th>Output</th>
<th>Layout and meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>poses</code> and <code>weights</code></td>
<td>Packed <code>float32x3</code> rows and <code>float32</code> masses for the next step.</td>
</tr>
<tr>
<td><code>posteriorWeights</code></td>
<td>Packed normalized <code>float32</code> posterior weights in input row order, before resampling.</td>
</tr>
<tr>
<td><code>ancestorIds</code> and <code>validity</code></td>
<td>Packed <code>uint32</code> source row IDs and populated-row flags.</td>
</tr>
<tr>
<td><code>estimate</code></td>
<td>One <code>float32x3</code> row with posterior weighted x and y and circular mean heading, before resampling. The heading is NaN when the mean direction magnitude is at most <code>1e-6</code>.</td>
</tr>
<tr>
<td><code>effectiveSampleSize</code></td>
<td>One <code>float32</code> row containing <code>1 / sum(weight²)</code> for the posterior, or zero when unsupported.</td>
</tr>
<tr>
<td><code>resampled</code></td>
<td>One <code>uint32</code> flag, set when systematic resampling runs.</td>
</tr>
<tr>
<td><code>status</code></td>
<td>Four one-row <code>uint32</code> views, overwritten each step.</td>
</tr>
</tbody>
</table>
<p>Resampling runs when ESS is strictly below <code>particleCount * resampleThreshold</code>. The threshold
is in <code>[0, 1]</code> and defaults to 0.5. Next-state weights are uniform after resampling. Otherwise
next-state weights match the posterior. Unsupported rows carry NaN poses, zero weights, zero
validity and ancestor <code>0xffffffff</code>. Zero and positive subnormal prior masses are inactive.
Float32 underflow can erase extremely small posterior weights.</p>
<p>Systematic resampling uses one shared uniform offset in <code>[0, 1)</code> and selects the first strictly
greater prefix in a <code>uint32</code> CDF. The peak relative mass maps to
<code>Q = 2^min(24,floor(log2(2^31 / particleCount)))</code>, with a total of at most 2^31. Masses below half
an integer unit can contribute to the posterior and still receive zero CDF mass. For fixed
float masses, the CDF's normalized distribution differs by at most <code>particleCount / Q</code> in L1
distance. ESS decisions, raster lookups and ancestor IDs can vary near numerical boundaries.
Equal likelihoods retain prior odds after centering. The independent float64 spec oracle uses
direct Gaussian log likelihoods, which can round distinct extreme values to the same number.
<a href="https://arxiv.org/abs/cs/0507025">Douc, Cappé and Moulines (2005), §2.4</a></p>
<table>
<thead>
<tr>
<th>Status</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>approximation</code></td>
<td>One when resampling used the quantized CDF.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>One when a usable posterior exists and the step encountered zero malformed inputs.</td>
</tr>
<tr>
<td><code>invalidCount</code></td>
<td>Counts malformed particle rows encountered by executed stages at most once each. A malformed range row adds one rejection.</td>
</tr>
<tr>
<td><code>unresolvedCount</code></td>
<td><code>particleCount</code> when there is no usable posterior. Zero otherwise.</td>
</tr>
</tbody>
</table>
<p>With no posterior, the estimate and poses are NaN, all weights and ESS are zero and <code>resampled</code>
is zero. A posterior can remain usable after a subset of malformed rows is rejected. Examples of
malformed rows include negative prior mass, an invalid positive-mass pose and a sampled
occupancy probability outside <code>[0, 1]</code>. Ordinary zero-likelihood exclusions reduce posterior support.</p>
<p>The caller owns storage views. Use disjoint input and output buffers and disjoint aligned
ranges among writable views. Import a physical buffer once when any of its views is writable.
Extra particle output capacity stays untouched. The particle count, observation route, raster
metadata and layouts are fixed at construction. Update buffer contents between submissions.
Feed <code>output.poses</code> and <code>output.weights</code> directly into a later step with distinct destinations,
using views of exactly <code>particleCount</code> rows for that step's inputs.</p>
<p>{/* lens:GPUParticleFilterLocalization */}</p>
<p>{/* parameters: GPUParticleFilterLocalization generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuparticlefilterlocalization-parameters"><code>GPUParticleFilterLocalization</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/analysis-core</code>: <code>GPUParticleFilterLocalization</code>.</p>
<ul>
<li>Packer: <code>getGPUParticleFilterLocalizationParameterValues({ forward = 0, lateral = 0, headingDelta = 0, forwardStandardDeviation = 0, lateralStandardDeviation = 0, headingStandardDeviation = 0, resampleThreshold = 0.5 }?)</code>, writes the <code>float32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUParticleFilterLocalizationParameterValues({   forward = 0,   lateral = 0,   headingDelta = 0,   forwardStandardDeviation = 0,   lateralStandardDeviation = 0,   headingStandardDeviation = 0,   resampleThreshold = 0.5 }?)</code>:</p>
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
<td><code>forward</code> (optional)</td>
<td><code>number</code></td>
<td>Body-frame odometry in the old heading's coordinate frame. Defaults to zero.</td>
</tr>
<tr>
<td><code>lateral</code> (optional)</td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>headingDelta</code> (optional)</td>
<td><code>number</code></td>
<td>Heading increment in radians, counterclockwise. Defaults to zero.</td>
</tr>
<tr>
<td><code>forwardStandardDeviation</code> (optional)</td>
<td><code>number</code></td>
<td>Independent Gaussian standard deviations in body-frame units or heading radians.</td>
</tr>
<tr>
<td><code>lateralStandardDeviation</code> (optional)</td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>headingStandardDeviation</code> (optional)</td>
<td><code>number</code></td>
<td>-</td>
</tr>
<tr>
<td><code>resampleThreshold</code> (optional)</td>
<td><code>number</code></td>
<td>Resample when ESS is strictly below this fraction of particleCount. Defaults to 0.5.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>`};export{e as default};