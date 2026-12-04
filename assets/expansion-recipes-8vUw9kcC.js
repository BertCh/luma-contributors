var e={slug:`api/gpu-spatial-analysis/expansion-recipes`,title:`Geospatial workflow recipes`,html:`<h1 id="geospatial-workflow-recipes">Geospatial workflow recipes</h1>
<p>Choose by task in the <a href="/luma-contributors/docs/api/gpu-spatial-analysis/recipes">recipe index</a>. Every section below is a <strong>GPU graph recipe</strong>,
not a submission or a CPU fallback. Related task guides cover <a href="/luma-contributors/docs/api/gpu-spatial-analysis/home-ranges-and-recursions">home ranges and recursions</a>
(<strong>GPU contributors and GPU/CPU operations</strong>), <a href="/luma-contributors/docs/api/gpu-spatial-analysis/landscape-ecology">landscapes</a> and
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/urban-morphology">urban morphology</a> (<strong>GPU graph recipes</strong>). Historical headings, capability
IDs and lens recording associations remain unchanged.</p>
<p>All recipes exported from the spatial and network recipes entry points use the
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/recipes">shared preparation and retry contract</a>: validation and expansion failures leave the
caller graph unchanged, including when a raster wrapper composes another recipe.</p>
<p>These recipes add nodes to a caller-owned <code>GPUCommandGraph</code>. They never submit work, read back a
result, fit a model on the CPU, or silently change coordinate systems. Import spatial, raster and
terrain workflows from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>; import network scenarios and the track-quality/map-matching composite from
<code>@luma-contributors/analysis/gpu-network</code>.</p>
<p>Every result exposes <code>outputs</code>, <code>intermediates</code>, <code>contributors</code> and <code>status.stages</code>. Inspect the
stage status as well as the numerical output: a partial routing result or an incomplete geometry
is not a completed analysis. Graph-owned transient outputs can feed another contributor or renderer.
Use a caller-owned output override where exposed, or an explicit graph copy to a caller-owned
readback buffer. Destroy the compiled graph after its last submission has completed.</p>
<p>Catalog kinds describe each recipe's actual ports. Local variability consumes CSR spatial weights,
values and parameters and returns per-row attributes; it has no raster input or network output.
Zonal distribution returns attributes and summaries from values with zones or a point/polygon join;
its raster adapter accepts a surface. Exposure returns zone summaries, regional raster change also
returns a difference surface, and interpolation produces a surface plus sample diagnostics from
point observations. Drainage is a surface-to-network workflow. Cell-flow topology takes H3 cells
and an OD pair table and returns cell/edge attributes, topology and boundary geometry. Surface
preparation returns the repaired surface, provenance attributes and an unresolved count.</p>
<p><code>addRateClusterMapRecipe</code> returns the row-standardized contiguity weights description and carries
the producer's loss words through local Moran and permutation inference. If one of two equal-weight
neighbors has a missing rate, the surviving neighbor is restandardized from weight 0.5 to 1.
The returned weights retain that same description for subsequent consumers.
Rate-cluster settings updates capture each declared setting once for the analytic parameter buffer,
permutation parameter buffer and inference metadata, including inherited getters.</p>
<p><code>addSpaceTimeHotSpotsRecipe</code> captures initial settings and each <code>setSettings</code> update once,
including inherited and non-enumerable declared settings. Packed GPU parameters and inference
metadata use that same capture. A rejected update changes neither the buffer nor the metadata.</p>
<p><code>addStopValueCubeRecipe</code> treats a weights <code>requiredCount</code> greater than the retained terminal CSR
offset, allocation capacity or supplied live <code>count</code> as final loss. Its <code>overflow</code> word becomes one
and the cell-major counts are suppressed to zero. A later submission whose requirement fits can
clear that loss and restore counts; candidate loss remains a separate cause.</p>
<h2 id="zonal-distributions">Zonal distributions</h2>
<p><code>addZonalDistributionRecipe</code> accepts calibrated float32 values and either dense zone IDs or point
and polygon inputs for <code>GPUPointInPolygonJoin</code>. It returns dense zone IDs, assigned row counts,
finite-value counts, medians, modes, unique counts and optional quantiles. Empty zones remain in the
output, with zero counts and NaN order statistics. Modes break ties toward the lowest value;
quantiles use linear interpolation. Probabilities are supplied in a live float32 view.</p>
<p>The point path assigns each observation to the join's single deterministic owning feature. Supply
explicitly expanded zone/value rows when one observation should count in multiple overlapping zones.
Source feature IDs are retained in the input; output zone IDs are feature row indices.
The point branch accepts <code>source.join.prepared</code> when that <code>GPUSpatialJoinPrepared</code> has already been
added to the caller graph. Preparation mirrors its geometry and storage for validation; the
committed join retains the original handle. An undeclared handle is rejected before any recipe
nodes or resources are registered.</p>
<p><code>addRasterZonalDistributionRecipe</code> additionally accepts <code>grid</code>, <code>input</code>, <code>zones</code> and <code>zoneCount</code>.
It resolves native-format nodata and validity before applying scale/offset. These are unweighted
whole-cell quantiles. Fractional coverage does not turn them into weighted quantiles.
Every assigned cell contributes to <code>rowCounts</code>, including cells whose calibrated value is missing.
Only finite calibrated values contribute to <code>validCounts</code> and the distribution statistics: zone IDs
<code>[0, 0]</code> with values <code>[4, NaN]</code> yield row count <code>2</code>, valid count <code>1</code> and median <code>4</code>.
Caller outputs must not alias the original raster band, its validity storage, zone IDs or
probabilities, even though the nested distribution reads a calibrated intermediate. Distinct
outputs also require separate buffers; disjoint offset views of one buffer still alias.
Only declared zonal fields are forwarded to the nested recipe; auxiliary metadata such as <code>preview</code>
is ignored. A genuinely foreign raster input still fails graph ownership validation. The ordered
<code>contributors</code> list includes calibration before the zonal statistics stage (and both calibration
stages before exposure statistics in <code>addExposureByZoneRecipe</code>).</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPURasterBufferBand, GPURasterMetadata} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-raster'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {addRasterZonalDistributionRecipe} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Caller-imported, aligned whole-cell views, all owned by graph.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterMetadata</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> elevationBand</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterBufferBand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> zoneIds</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> administrativeAreaCount</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> number</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> quantileProbabilities</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> medianOutput</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> quantileOutput</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> distributions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addRasterZonalDistributionRecipe</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  grid,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  input: elevationBand,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  zones: zoneIds,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  zoneCount: administrativeAreaCount,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  probabilities: quantileProbabilities, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// e.g. [0.1, 0.5, 0.9]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {medians: medianOutput, quantiles: quantileOutput}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// distributions.status.stages retains grouping overflow and, for point sources, join status.</span></span></code></pre>
<h2 id="network-disruption">Network disruption</h2>
<p>Kepler curated publication requires exactly one <code>baseline-routing</code> and <code>scenario-routing</code>
<code>converged=1</code> certificate and one <code>baseline-accessibility</code> and <code>scenario-accessibility</code>
<code>complete=1</code> certificate before publishing network comparisons; any additional supplied
certificate loss also blocks publication.</p>
<p><code>addNetworkDisruptionRecipe</code> accepts a cost-matrix <code>search</code>, explicit <code>rowCount</code>, opportunity
weights, accessibility parameters, and an optional edge mask or replacement edge costs. Zero mask
words close edges. The adapter retains the original CSR slots, including parallel edges, so IDs
remain stable. Targets, when supplied, define the opportunity-weight column order.</p>
<p>Set <code>search.topology</code> for an exact-size CSR or <code>search.nodedTopology</code> for a noding result. Both the baseline and scenario retain the noded live count and source evidence. The scenario substitutes closed or replacement weights in the same CSR edge slots.</p>
<p>Outputs include baseline/scenario matrices, cumulative accessibility, accessibility differences,
finite pair-cost differences and a pairwise newly-unreachable mask. Cost differences are NaN when
both costs cannot be compared. Newly-unreachable flags are set only after both searches converge.
With a finite search cost cutoff, “unreachable” means outside that routing horizon; it does not
establish global disconnection. Always retain the two routing convergence words.</p>
<p>To avoid rerunning the baseline, retain and import its caller-owned costs and convergence. For a
noded search, also retain that build's <code>baseline.status.sourceComplete</code>; current scenario noding
cannot certify the retained build. Pass <code>{costs, status: {converged, sourceComplete}}</code> for that route.
<code>baseline.costLimit</code> supplied as a view is the retained build horizon; <code>null</code> declares an unbounded
baseline. Omitting it reuses <code>search.costLimit</code> and promises the identical search configuration.
Keep the effective horizon fixed with those costs: a larger live scenario request cannot extend
old coverage. Retain starts, targets, topology/weights and build configuration for invalidation.
Import the original caller-owned buffers into the new graph; do not reuse another graph's transient
views.</p>
<p>Accessibility is cumulative opportunity weight within the supplied threshold. Routing convergence
alone does not certify it: the effective routing horizon must also reach the scoring threshold.
<code>status.baselineAccessibilityComplete</code> and <code>status.scenarioAccessibilityComplete</code> are separate
one-word certificates for the two scores. A score whose certificate is zero is an incumbent total,
not a certified threshold score. <code>accessibilityDifferences</code> is NaN unless both certificates are one
and both scores are finite. For one unit opportunity at baseline cost 1 and scenario cost 2,
threshold 2 and search cutoff 1, both searches can converge, but both score certificates are zero:
both scorers see the same insufficient horizon, even though the baseline happened to reach its
opportunity. The difference is NaN. With an unbounded completed search, both scores are 1 and the difference is 0.
The result exposes these individual words next to <code>status.stages</code> and as the
<code>baseline-accessibility</code> and <code>scenario-accessibility</code> stages' <code>status.complete</code>. The joint
<code>accessibility</code> stage publishes their conjunction as a one-word <code>status.complete</code> (also
<code>status.accessibilityComplete</code>), rewritten on every submission. Look it up with
<code>status.stages.find(stage => stage.stage === 'accessibility')?.status.complete</code> and require a
successfully read nonzero word before publishing joint scores. Retain both individual words to
diagnose the cause. The two routing stage entries alone cannot certify a score.</p>
<p>Keep pair evidence separate. Routing completeness combines convergence and, for noded inputs, that
build's source certificate. <code>costDifferences</code> requires both routing certificates and finite pair
costs. <code>newlyUnreachable</code> uses the common smaller baseline/scenario horizon: the baseline trip must
be finite and within it; the scenario trip may be infinite or finite above it. For baseline cost 3
and scenario cost 7 with common horizon 4, the finite difference is 4 and the newly-unreachable
flag is 1. An unchanged cost-7 trip with horizons 9 and 4 is outside the comparison domain and is
not newly unreachable. These pairwise results do not alone certify accessibility.</p>
<h2 id="interpolation-diagnostics">Interpolation diagnostics</h2>
<p><code>addInterpolationDiagnosticsRecipe</code> takes the existing <code>GPUKriging</code> inputs, including an explicitly
supplied variogram and neighborhood. It returns the prediction raster and variance, leave-one-out
sample predictions/variances, residuals, standardized residuals, bias, MAE, RMSE and finite counts.
Masked samples and unusable predictions are excluded. A standardized residual needs a finite,
strictly positive variance and a finite quotient; zero-variance duplicates remain undefined.</p>
<p>Summary counts and error metrics use row contributions and published parallel reductions. Residuals
are divided by their maximum absolute value and finite count before summing or squaring, so means
and RMSE remain finite even for maximum finite float32 residuals. Normalization uses the shared
scaled quotient (bounded mantissas and integer exponents) to avoid an underflowing reciprocal of a
near-maximum residual scale. All-invalid validation sets return zero valid counts and NaN metrics;
all-zero residuals return zero metrics. Reduction rounding can differ from the former streaming
means (absolute tolerance <code>1e-6</code> plus <code>2e-6</code> times the maximum residual
magnitude). Work remains O(sampleCount), with hierarchical reductions instead of a serial sample
scan. The <code>kriging</code> stage reports <code>status.invalidCount</code> for unsupported cells and
<code>status.unresolvedCount</code> for cells whose solve or variance failed the numerical checks. The
<code>validation-summary</code> stage reports <code>status.invalidCount</code> for validation rows. No variogram fitting,
automatic model selection or residual significance is implied.</p>
<h2 id="facility-scenario-evaluation">Facility scenario evaluation</h2>
<p>Independent output buffers must be physically distinct, including when different graph handles
import one buffer. In particular, <code>nearestCosts</code> cannot alias <code>accessibility</code>; correcting the outputs
allows a retry with the same recipe ID before any caller nodes or resources have been added.</p>
<p><code>addFacilityScenarioRecipe</code> reads demand, supply, a live facility mask, network-accessibility
parameters, and exactly one cost input. Use <code>matrix: costMatrix.result</code> for a <code>GPUNetworkCostMatrix</code>
with facilities in rows, demand locations in columns, <code>direction: 'target-to-start'</code>, and a
<code>converged</code> view. The recipe also reads any <code>sourceComplete</code> and <code>costLimit</code> evidence. Use raw
<code>costs</code> only when the caller can certify that the demand-to-facility costs are complete for the
scoring threshold. Both paths use facility-major order, <code>facility * demandCount + demand</code>.</p>
<p>Outputs include gravity accessibility, nearest facility and cost per demand row, <code>coveredDemand</code>,
<code>uncoveredDemand</code>, and <code>invalidDemandCount</code>. Matrix input also publishes <code>complete</code> and
<code>unknownDemand</code>. <code>complete</code> certifies accessibility and coverage totals when routing converged,
any supplied source completeness certifies the matrix, and the routing horizon covers the scoring
threshold. <code>unknownDemand</code> sums valid demand whose coverage cannot be determined. For example, if
all open facilities are unreached and the scoring threshold exceeds the routing horizon, demand
remains unknown. With every facility closed, all valid demand is confirmed uncovered even if the
routing certificate is zero. Nearest costs are then <code>+Infinity</code> and facility IDs are <code>0xffffffff</code>.</p>
<p>Equal nearest costs choose the lowest facility row. Nonfinite or negative demand is omitted and
counted. Demand totals use float32 tree sums with acceptance tolerance <code>1e-6 + 2e-6 * abs(total)</code>
against a float64 sum.</p>
<p>Run the recipe once per scenario with a distinct ID and the same matrix/demand to compare results.
Masks and scoring parameters can change independently of routing. Use the bounded allocation
contributor to select facilities or impose capacities. Nearest-cost outputs can feed the zonal
distribution recipe for travel-cost quantiles, with unreachable demand counted separately.</p>
<h2 id="retaining-raster-and-drainage-terminals">Retaining raster and drainage terminals</h2>
<p>Kepler drainage publication uses <code>unresolvedCount</code> for downstream-distance and stream-network.
Missing unresolved evidence stays missing.</p>
<p>The following terminals default to graph-owned transient views. These workflows currently require
explicit copies for retained/readback results; supplying an undeclared destination property does
not create a writer. Add copies for each required leaf <strong>before compiling</strong>, into caller-owned
buffers imported in the same graph, with matching formats and logical lengths. Submit and await
the compiled graph, then read the destination buffers. Keep the graph alive through its final
submission; copy/capture the status words from the same submission as the numbers. Readbacks after
destroying a transient allocation cannot retain its result.</p>
<table>
<thead>
<tr>
<th>Workflow</th>
<th>Actual <code>result.outputs</code> terminals to retain</th>
</tr>
</thead>
<tbody>
<tr>
<td>Exposure by zone</td>
<td><code>totalPopulation</code>, <code>observedPopulation</code>, <code>exposedPopulation</code>, <code>coverage</code>, <code>exposedShare</code> (float32, one row per zone); <code>thresholdInvalidCount</code> (one uint32 word)</td>
</tr>
<tr>
<td>Regional raster change</td>
<td><code>difference</code> (float32, one row per cell); <code>validCounts</code> (uint32 per zone), <code>meanChanges</code>, <code>changedArea</code>, <code>validArea</code>, <code>totalArea</code>, <code>coverage</code> (float32 per zone); <code>thresholdInvalidCount</code> (one uint32 word)</td>
</tr>
<tr>
<td>Drainage network</td>
<td><code>flowDirections</code>, <code>streams</code>, <code>streamOrder</code>, <code>catchments</code> (uint32 per cell), <code>accumulation</code> (float32 per cell); <code>distance.distance</code> (float32), <code>distance.validity</code> and <code>distance.terminalCells</code> (uint32 per cell); every required leaf of <code>network</code> and <code>summary</code>, plus the stage evidence below</td>
</tr>
</tbody>
</table>
<p>Drainage <code>network</code> contains <code>sourceCells</code>, <code>targetCells</code>, <code>vertexOffsets</code>, <code>positions</code>, <code>lengths</code>,
<code>reachCount</code>, <code>vertexCount</code>, <code>unresolvedCount</code>, and <code>status.overflow</code>; only the compact prefixes
bounded by the live counts are meaningful. <code>summary</code> contains <code>catchmentIds</code>, <code>cellCounts</code>,
<code>meanDownstreamDistance</code>, <code>count</code>, and <code>overflow</code>. Retain these nested leaves individually, not the
JavaScript map. Capacity tails beyond compact counts are unspecified. Flow convergence words are
also available in <code>intermediates.flowStatus</code>. See each workflow below for numerical units.</p>
<h2 id="exposure-by-administrative-area">Exposure by administrative area</h2>
<p>Kepler zonal exposure withholds statistics for certificate loss or capacity overflow. Summary
<code>overflow</code> and <code>candidateOverflow</code> report their named flags; <code>complete</code> describes the result,
and <code>recipe-incomplete</code> reports failed certificates separately from <code>recipe-overflow</code>. Omitted
optional certificates remain supported.</p>
<p><code>addExposureByZoneRecipe</code> accepts aligned hazard/population buffer bands, a common grid, whole-cell
zone IDs and a live one-row threshold. Values at or above the threshold are exposed. For
<code>weightMeaning: 'count'</code>, population is an extensive cell count. For <code>'density'</code>, <code>cellAreas</code> is
required and must use the area units of the density denominator.</p>
<p>Outputs are total known population, population with a known hazard, exposed population, observed
population coverage and exposed share <strong>among observed population</strong>. Missing hazards do not become
safe observations. Zero denominators produce NaN shares. Raw nodata, masks and calibration are
resolved independently for each band. A nonfinite threshold sets <code>thresholdInvalidCount</code> and
returns NaN exposed totals and shares while preserving observed population coverage. Grid
alignment and polygon-to-cell ownership are explicit upstream operations; this recipe does not
infer fractional boundary membership.</p>
<p>Pass the rasterizer's live loss word with its zone raster. For caller-imported views on the same
graph (the rasterizer writes both <code>zoneIds</code> and <code>zoneRasterizerOverflow</code> before this recipe):</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {addExposureByZoneRecipe} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Omit</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Parameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> addExposureByZoneRecipe>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'zones'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'producerOverflow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> zoneIds</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> zoneRasterizerOverflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> exposure</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addExposureByZoneRecipe</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  ...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">inputs, zones: zoneIds, producerOverflow: zoneRasterizerOverflow</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> exposureStages</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> exposure.status.stages;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Retain total-population, observed-population and exposed-population stage loss with outputs.</span></span></code></pre>
<p>Retain <code>candidateOverflow</code> on the <code>total-population</code>, <code>observed-population</code> and <code>exposed-population</code>
stages as well as their final <code>overflow</code>. Their candidate word aliases the zonal contributor's
<code>incomplete</code> output: nonzero means the supplied zone raster lost support and the summaries are
suppressed as NaN. Such results are unavailable, not valid zeros. On a complete submission,
empty-zone population totals and exposed totals are valid zeros; zero-denominator shares remain
NaN. A later complete frame can recover within existing storage; increasing rasterizer capacity
requires rebuilding that producer and rebinding affected consumers.</p>
<h2 id="regional-raster-change">Regional raster change</h2>
<p>Kepler curated regional raster-change publication treats <code>complete=1</code> as success and
<code>complete=0</code> as loss; informational counts do not enter its loss gate.</p>
<p><code>addRegionalRasterChangeRecipe</code> accepts an aligned, calibrated, cell-major single-band slice stack,
explicit <code>GPUChangeDetection</code> comparison parameters, zone IDs, per-cell areas and a live absolute
change threshold. Encode missing samples as NaN and use the optional cell mask. The comparison is
<code>after - before</code> on common support.</p>
<p>Outputs include cell differences, per-zone finite comparison counts, unweighted mean differences,
changed area, valid comparison area, total area and area coverage. Areas must be finite and
positive. Means/counts describe finite difference observations; area accounting additionally
requires usable cell areas. Thresholds must be finite and nonnegative; otherwise
<code>thresholdInvalidCount</code> is set and changed area is NaN, while observed coverage is retained. These descriptive regional
summaries do not claim significance of a regional mean.</p>
<p>As with exposure, pass zone rasterization loss, rather than only its zone IDs:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {addRegionalRasterChangeRecipe} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Omit</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">Parameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> addRegionalRasterChangeRecipe>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'zones'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'producerOverflow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> zoneIds</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> zoneRasterizerOverflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> change</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addRegionalRasterChangeRecipe</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  ...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">inputs, zones: zoneIds, producerOverflow: zoneRasterizerOverflow</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> changeStages</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> change.status.stages;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Retain total-area, valid-area, changed-area and change-summary stage evidence with outputs.</span></span></code></pre>
<p>Read every <code>total-area</code>, <code>valid-area</code>, <code>changed-area</code> and <code>change-summary</code> stage's
<code>candidateOverflow</code> and <code>overflow</code>. On producer loss, floating summaries are NaN and the zonal
integer counts are <code>0xffffffff</code>, not measured zero counts. These live words distinguish
suppressed summaries from valid zeros after a complete submission: an empty zone then has zero
area/count, while its mean and coverage ratio are undefined. Cell differences remain available
independently of the lost zone ownership. Keep status and numeric readbacks from the same frame.</p>
<h2 id="cluster-footprints">Cluster footprints</h2>
<p><code>addClusterAndOutlineRecipe</code> retains its convex default and exposes the separately documented
concave outline option. Alpha-shape geometry uses a circumradius threshold, with holes and
multiple pieces retained. An alpha radius is not Shapely's concave-hull ratio. Inspect geometry
completion and capacity status before consuming its measures.
Select <code>outline: {kind: 'alpha', maximumCircumradius}</code> and consume <code>concaveHull</code> mesh and boundary
outputs. Legacy single-ring convex-hull fields are empty in alpha mode. Areas, perimeters and
centroids describe the selected geometry.</p>
<h2 id="drainage-network-analysis">Drainage network analysis</h2>
<p><code>addDrainageNetworkRecipe</code> composes D8 flow, stream order, watersheds, downstream flow distance,
connected stream reaches and per-catchment distance summaries on one complete domain. Pass ordinary
<code>GPUTerrainFlow</code> inputs in <code>flow</code>; its live parameter buffer supplies the stream threshold. Optional
pour points are cell IDs. Depression filling and flat resolution remain explicit flow options.</p>
<p>Pass a borrowed elevation raster’s <code>grid</code> as <code>flow.grid</code> and its <code>band</code> as <code>flow.elevation</code>. The recipe preserves the band’s declared vertical datum. Review the elevation producer’s loss evidence before interpreting drainage results.</p>
<p>The result includes directions, accumulation, stream mask/order, catchment labels, downstream
distance/terminal cells, and a compact network with source/target cell IDs, vertex offsets,
positions and lengths. Without pour points, catchments are keyed by terminal-cell IDs. With pour
points, they are keyed by pour-point row. Summary counts and mean distances include resolved valid
cells. The <code>downstream-distance</code> stage's scalar <code>unresolvedCount</code> counts unresolved valid cells;
<code>stream-network.unresolvedCount</code> aliases <code>network.unresolvedCount</code> and counts stream cells with
unresolved downstream traversal or junction membership.
These are different domains. Check them alongside fill/flat/accumulation, stream-order
and catchment convergence and final reach/vertex overflow; a finite subset summary does not certify
the unresolved part.</p>
<p>Reach capacity defaults to cell count and vertex capacity to twice cell count; both are explicit
options. Preserve fill, flat, accumulation, order, watershed and network completion evidence.
<code>maximumSteps</code> bounds tracing. This recipe does not stitch independent tiles or interpret branching
D-infinity/MFD flow as D8.</p>
<p><code>distance.distance</code>, <code>network.lengths</code> and <code>summary.meanDownstreamDistance</code> use the grid affine's
units in the default <code>flow.cellSizeMode: 'uniform'</code>. With <code>'geographic'</code> (a longitude/latitude grid in
degrees) or <code>'web-mercator'</code> (an EPSG:3857 grid), all three use WGS84 ground metres. Both modes
require an axis-aligned grid. <code>network.positions</code> use the grid affine's coordinates in all modes.</p>
<h2 id="track-quality-and-route-conformity">Track quality and route conformity</h2>
<p><code>addTrackQualityRecipe</code> is exported by <code>@luma-contributors/analysis/gpu-network</code>, since its optional map-matching stage consumes network topology. It preserves the trajectory's raw observation order and timestamp representation,
including double-single and Int64 words. Its live two-row threshold view holds maximum speed and
maximum gap in trajectory units. The recipe forwards <code>trajectory.temporalContext</code> to trajectory
metrics, preserving the declared unit, epoch and encoding; a declaration inconsistent with the
timestamp views is rejected before graph resources or nodes are declared, allowing a corrected
retry on the same graph. Raw flags use bits 1 invalid position, 2 nonpositive/nonfinite time step,
4 excessive speed, 8 time gap and 16 invalid threshold. The speed test also fails for a nonfinite
speed when elapsed time is finite and positive. First observations still report an invalid
timestamp and can have a point-centred speed flag based on the outgoing step. Rows outside the
track-offset domain carry <code>0xffffffff</code>. Per-track counts count flagged observations.</p>
<p>Optional <code>similarity</code> compares the raw tracks to explicit reference pairs using Hausdorff, Frechet,
DTW and LCSS. Its densification and dynamic-programming limits remain explicit, and <code>pairStatus</code>
retains failure evidence. <code>pairA</code> and <code>pairB</code> must have equal logical lengths. Invalid pair shapes
leave the graph unchanged, and corrected pairs can retry with the same recipe ID. Supplying
<code>frechetEpsilon</code> also returns <code>frechetWithin</code>. Optional <code>mapMatching</code> returns matched edge IDs, snap distances, breaks
and matched count, plus candidate and route-overflow stages. Route-search overflow must not be
interpreted as a reliable off-route result. Resampling is a separate upstream choice; raw flags do
not silently become flags on a resampled track.</p>
<p>For same-graph acceleration, add a <code>GPUNetworkCostTable</code> with <code>output.builtCostLimit</code> and <code>output.status.complete</code> destinations to the graph. Pass <code>table.outputTable</code> as <code>mapMatching.routeTable</code> to carry the captured build cutoff and completion word into the matching stage.</p>
<p>Bit 4 defaults to <code>speedOutlierMode: 'point-centred'</code>. An interior fix is flagged when both adjacent
steps fail the speed test. An endpoint is flagged when its only step fails and the next step inward
is absent or passes. Set <code>speedOutlierMode: 'step'</code> to flag each failing step's destination when
auditing arriving segments. See <a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage">network movement coverage</a>
for the two-fix ambiguity and single-pass limit.</p>
<h2 id="local-variability-comparison">Local variability comparison</h2>
<p><code>addLocalVariabilityRecipe</code> uses one explicit weights graph, values and mask for LOSH and local
Moran. It returns separate statistic and classification columns, per-row statuses and invalid counts.
LOSH is descriptive. Moran's analytic-normal p-values and optional correction apply to the Moran
family only; there is no combined significance score. See the statistical expansion documentation
for residual-power, island, bandwidth and inference contracts.</p>
<h2 id="cell-flow-topology">Cell flow topology</h2>
<p><code>addCellFlowTopologyRecipe</code> reads distinct, same-resolution H3 cells and original OD pair rows.
It returns incoming/outgoing cell totals, canonical directed edges, neighboring-cell edge flows,
shared-boundary geometry and pair validity. It retains the original arbitrary pair table. Self and
nonneighbor pairs contribute to cell totals but do not become H3 edges. Each direct-scan invocation
examines at most 4,096 pairs per pass, per cell or directed-edge slot. Larger tables run ordered
passes carrying the prior float32 accumulator; there is no total pair cutoff or discarded tail.
Work remains O(cells x pairs), including six edge-slot scans per cell, so preaggregating pairs
reduces the cost when appropriate. Aligned pair subviews let all full passes of a scan share one
shader; initialization runs separately. Each accumulator adds
valid rows in original input order with sequential float32 rounding. Summing cell totals regroups
those additions: outgoing, incoming and valid-pair sums need not be exactly equal. For example,
<code>16777216 + 1 + 1</code> rounds sequentially to <code>16777216</code>, whereas grouping the ones first gives
<code>16777218</code>. Edge-flow totals may be smaller because they exclude self and nonneighbor pairs.
H3 keys are exact; shared-boundary coordinates retain float32 H3 geometry precision.</p>
<p>The fleet zone-events recipe's <code>zone-statistics</code> stage exposes scratch-specific
<code>candidateOverflow</code>: nonzero means its dwell statistics may be incomplete. Per-track and final
event-list truncation are separate flags and leave dwell exact. The optional <code>visit-table</code> stage
publishes its own candidate-loss flag when supplied, otherwise the same scratch flag, even when
visit capacity did not overflow. Direct <code>GPUZoneEvents</code> callers can check optional
<code>output.status.candidateOverflow == 0</code>, or <code>output.status.candidateCount &#x3C;= candidateCapacity</code>,
to establish candidate scratch completeness. Both diagnostics remain optional.</p>
<p>The spatial regression recipe adds a <code>geographically-weighted-regression</code> status stage only when
<code>localFits</code> is requested. Its <code>rowCodes</code> holds the contributor's per-observation <code>localStatus</code>
codes (0 successful, 1 singular, 2 excluded), rather than a one-row <code>code</code> or failed-row count.
The OLS and diagnostics stages publish the solver <code>code</code> and a separate excluded-row <code>status.invalidCount</code>.
<code>predictorCount</code> may be omitted when the packed predictor length divided by the nonzero response
length determines it: fourteen predictor values and seven responses mean two predictor columns.
An explicit count must match the row-major design; zero-row layouts require it. Input weights
<code>count</code>, <code>requiredCount</code>, <code>overflow</code>, <code>candidateOverflow</code> and positive <code>complete</code> evidence must not
overlap the bytes each recipe output actually writes. OLS and diagnostics codes write only word
zero; unused tails of oversized code destinations may contain independent evidence. Destructive aliases reject
before graph mutation, allowing a corrected retry on the same graph and ID. Incomplete weights
suppress diagnostics, specification and residual inference while the independent OLS fit remains
available; clearing the producer loss restores those downstream results on a later submission.
A supplied <code>complete</code> certificate is consumed with positive polarity: zero suppresses dependent
spatial inference even when counts match. Local fits support at most eleven predictor columns.
Stage <code>code</code> exposes exactly one row, and GWR <code>rowCodes</code> exposes exactly one row per observation,
even when the caller supplies larger output buffers. The original output overrides retain
their view lengths and offsets. Each OLS and diagnostics <code>status.invalidCount</code> exposes one
excluded-row count.</p>
<h2 id="surface-preparation-with-provenance">Surface preparation with provenance</h2>
<p><code>addSurfacePreparationRecipe</code> applies bounded continuous nodata filling and an optional rank filter.
Its independent outputs must use separate physical buffers, including through separate graph imports;
read-only input sharing remains legal. The recipe captures declared output fields once, including
inherited getters, and checks the caller-provided boundary before allocating default outputs or
scheduling nodes. Each supplied output is also checked for packed scalar storage, its expected
format and exact row count before any defaults are registered. <code>values</code> is float32; the other
five outputs are uint32. Each output has <code>grid.width * grid.height</code> rows except <code>unresolvedCount</code>,
which has exactly one row. After a boundary or layout rejection, correct the supplied views and
retry on the same graph with the same recipe ID.
It returns a float32 buffer band, original validity, filled and filtered masks, downstream validity,
and unresolved-gap counts before and after filtering. Original valid calibrated observations are
preserved in fill-only mode; interpolated values never become donors during that fill pass.</p>
<p><code>maximumDistance</code> is in pixels. <code>method: 'nearest'</code> chooses the nearest original donor;
<code>'inverse-distance'</code> weights all original donors in the disk. This is distinct from GDAL's
four-quadrant donor selection. Rank filtering uses a square footprint, explicit border/nodata rules
and the SciPy rank convention (upper middle for an even median population). Filling missing
measurements is separate from filling drainage depressions. Supply the halo needed by both stages
when preparing tiles and publish only nonoverlapping cores.</p>`};export{e as default};