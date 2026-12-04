var e={slug:`api/gpu-spatial-analysis/change-points-and-expectation-based-scan`,title:`Change points and the expectation-based scan`,html:`<h1 id="change-points-and-the-expectation-based-scan">Change points and the expectation-based scan</h1>
<p>STX-06 and STX-07. Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>. Cubes use the layouts of
<code>GPUCubeLayoutTranspose</code>: <code>'cell-major'</code> (<code>cell * sliceCount + slice</code>) or <code>'period-major'</code>.
Both contributors, both GPU/CPU operation families and the exported CPU helpers reject any
other layout at construction or helper entry; unknown strings never select a fallback layout.</p>
<p>Contributors and both operation forms snapshot layout, dimensions, cost and output routing at
construction. To change these options, construct a new contributor or operation. Updating the
contents of the existing value and parameter views remains a per-frame operation.</p>
<h2 id="per-location-change-points-gpulocationchangepoints">Per-location change points: <code>GPULocationChangePoints</code></h2>
<p><code>GPULocationChangePoints</code> runs unpruned optimal partitioning per cell: <code>F(t) = min_s F(s) + C(s + 1..t) + beta</code>, the same optimum PELT
finds, with <code>sliceCount^2 / 2</code> bounded segment costs and no pruning. Missing (NaN) slices are skipped;
<code>minimumSegmentLength</code> counts finite slices. The mean cost retains raw observations and forms
segment-local offsets in data units. The other Normal costs standardize per location using the
series' own mean and standard deviation (the Poisson cost uses a deviance form). Changing units preserves the partition
when the penalty is scaled with its cost: by the square of the value scale for mean/slope, by the
value scale for Poisson, and unchanged for variance/mean-variance. Additive shifts preserve the
Normal costs' partitions; Poisson counts must retain their nonnegative domain.
For standardized Normal costs the center is the mean of offsets from the first finite observation, and
centering remains in those offset coordinates. This preserves small representable differences
under large translations; rounding an absolute mean must not invent a variance change point.
The mean cost does not subtract that global origin: doing so can erase small real changes
after large mixed-sign observations. Its required change count and overflow describe the full
optimal partition even when only the earliest changes fit the output capacity.
The moments of each segment are running sums that begin at the segment's own start, about its first value; no
difference of two long prefix sums is formed, so a quiet segment after a loud one keeps f32 relative accuracy at
<code>sliceCount = 512</code>.</p>
<p>Variance floor (<code>'variance'</code> and <code>'mean-variance'</code>): a segment variance below <code>1e-11</code> times the variance of the whole
series is raised to that value, so a constant segment has a finite cost whatever the unit. (Until 2026-11-10 the floor
was <code>1e-11</code> in data units, which clamped every segment of a series in small units, for example values near <code>1e-6</code>,
and returned no change point.) The R <code>changepoint</code> package substitutes <code>1e-11</code> in data units only when a segment
variance is not positive; these rules can affect different small-variance segments. A constant series has no change point, and its <code>optimalCost</code> uses <code>1e-11</code>
in data units.</p>
<table>
<thead>
<tr>
<th><code>cost</code></th>
<th>Segment cost</th>
<th>Smallest segment</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>'mean'</code></td>
<td><code>sum (y - mean)^2</code>, a unit-variance Normal cost: standardize <code>values</code> or scale <code>penalty</code></td>
<td>1</td>
</tr>
<tr>
<td><code>'variance'</code></td>
<td><code>n (ln(2 pi) + ln(s^2) + 1)</code>, <code>s^2 = sum (y - m)^2 / n</code>, <code>m</code> the mean of the whole series (the <code>changepoint</code> package's <code>cpt.var</code>)</td>
<td>2</td>
</tr>
<tr>
<td><code>'mean-variance'</code></td>
<td>As <code>'variance'</code> with each segment's own mean</td>
<td>2</td>
</tr>
<tr>
<td><code>'poisson'</code></td>
<td><code>2 x (ln n - ln x)</code>, <code>x</code> the segment total</td>
<td>1</td>
</tr>
<tr>
<td><code>'slope'</code></td>
<td>Residual sum of squares of a line per segment, true slice positions</td>
<td>3</td>
</tr>
</tbody>
</table>
<p><code>penalty</code> and <code>minimumSegmentLength</code> are per-frame; pack them with <code>getParameterValues</code>. The R <code>changepoint</code> package uses the <code>penalty</code> SIC
<code>(p + 1) ln n</code>, with <code>p</code> the parameters added per segment. With the unit-variance <code>'mean'</code> and <code>'slope'</code> costs, scale the
penalty by the variance.</p>
<p>Outputs per cell: <code>changePointCount</code> (clamped to <code>maximumChangePoints</code>, the earliest kept), <code>changePoints</code> at <code>cell * maximumChangePoints + index</code>, the first slice of each later
segment, unused rows <code>GPU_LOCATION_CHANGE_POINTS_NONE</code>. Optional: <code>requiredChangePointCounts</code> (unclamped), <code>optimalCost</code> (the sum of the
segment costs plus <code>penalty</code> per change point), and <code>status.overflow</code> (<code>1</code> when any cell needed more than the capacity).
A series with fewer finite slices than <code>minimumSegmentLength</code> has no feasible partition, including
a flat series: counts are zero, change-point slots are unused, and <code>optimalCost</code> is NaN. Negative
Poisson observations produce the same suppressed result. A lone allowed Poisson observation <code>x > 0</code>
has cost <code>-2 x ln x</code>. The first segment carries no penalty, which also preserves its residual when
the change penalty is much larger than that residual.</p>
<p>Limits: <code>sliceCount &#x3C;= 512</code> (<code>&#x3C;= 256</code> for <code>'slope'</code>, whose time sums are exact unsigned integers up to that length), <code>maximumChangePoints &#x3C;= 128</code>. In the slope cost, when one line explains almost all the variance the cancellation of
standardized moments limits the absolute residual to about <code>2e-6 * sliceCount * variance</code>.</p>
<p>Validated against ruptures 1.1.10 Pelt for <code>'mean'</code>, <code>'slope'</code> and <code>'mean-variance'</code>. The variance and Poisson costs are checked only against a binary64 reference of the published <code>changepoint</code>
definitions in the spec; the R package is GPL and R-only and was not run, so the external R fixture is pending.</p>
<p>{/* lens:GPULocationChangePoints */}</p>
<p>The operation forms are <code>GPULocationChangePointsOperation</code> and
<code>CPULocationChangePointsOperation</code>; both take the same cost, layout and dimension names.
The CPU operation is the host reference form.</p>
<p>{/* parameters: GPULocationChangePoints generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpulocationchangepoints-parameters"><code>GPULocationChangePoints</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPULocationChangePoints</code>.</p>
<ul>
<li>Packer: <code>instance.getParameterValues(settings)</code>, writes the <code>float32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>instance.getParameterValues</code>:</p>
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
<td><code>penalty</code></td>
<td><code>number</code></td>
<td>Penalty <code>beta</code> per added change point, finite and non-negative, on the scale of the cost: see <code>GPULocationChangePoints</code>. For the <code>changepoint</code> package's <code>SIC</code>: <code>(p + 1) ln n</code> with <code>p</code> the parameters added per segment (1 for mean, variance and Poisson, 2 for mean-variance and slope, the Poisson and Normal likelihoods assume unit-variance scaling for mean and slope).</td>
</tr>
<tr>
<td><code>minimumSegmentLength</code> (optional)</td>
<td><code>number</code></td>
<td>Smallest number of finite slices per segment. Defaults to the smallest length the cost is defined on: 1 for mean and Poisson, 2 for variance and mean-variance, 3 for slope.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpubayesianchangeaccumulation"><code>GPUBayesianChangeAccumulation</code></h2>
<p>Accumulates evidence of disappearance and modification relative to a baseline. Match objects
or regions across epochs before submitting them. Each object has one fixed hypothesis over
the supplied horizon, and observations are assumed conditionally independent under each
hypothesis. Model change onset, reversal and object association separately.</p>
<p>Import <code>GPUBayesianChangeAccumulation</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>.
Add it with <code>graph.add(new GPUBayesianChangeAccumulation({epochCount, priors, likelihoods, mask, output}))</code>.</p>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Layout</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>epochCount</code></td>
<td>Number of chronological slots per object, from 0 to 256. Slot order determines chronology.</td>
</tr>
<tr>
<td><code>priors</code></td>
<td>One packed <code>float32x3</code> row per object with weights for unchanged, disappearance and modification, in that order. Use finite weights in [0, 1] with at least one positive weight. They are normalized by the contributor.</td>
</tr>
<tr>
<td><code>likelihoods</code></td>
<td>One packed <code>float32x3</code> row per object and epoch in the same hypothesis order. Components are the conditional probabilities of the observation. Use finite values in [0, 1]. The three values may sum to any value in [0, 3].</td>
</tr>
<tr>
<td><code>mask</code></td>
<td>Optional packed <code>uint32</code> per likelihood row. Zero skips the observation and its validation. Omit to observe every slot.</td>
</tr>
<tr>
<td><code>output</code></td>
<td>Caller-owned packed posterior and validity rows, and three scalar status views.</td>
</tr>
</tbody>
</table>
<p>Row <code>objectRow * epochCount + epoch</code> holds that observation and the posterior after that epoch.
An occluded or unavailable observation carries the last accumulated evidence forward, using
the normalized prior if no observations have contributed. Replay with updated view contents
to fill missing slots or revise observations. Reconstruct the contributor if <code>epochCount</code>,
view shapes or mask presence changes.</p>
<p><code>output.posterior</code> is <code>float32x4</code> in unchanged, disappearance, modification and combined
change order. Combined change is disappearance plus modification. <code>output.validity</code> is
<code>uint32</code>, with one for a defined posterior on that row. Both views have exactly
<code>priors.length * epochCount</code> rows. A zero prior or zero likelihood rules out a hypothesis.
Ruling out every supported hypothesis makes that epoch and every later epoch undefined.
A malformed prior invalidates the whole object's series. A malformed observed likelihood
invalidates its row and contributes no evidence to subsequent rows. Invalid posterior rows
contain NaNs and have zero validity.</p>
<table>
<thead>
<tr>
<th>Status view</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>output.status.invalidCount</code></td>
<td>Number of output rows with zero validity.</td>
</tr>
<tr>
<td><code>output.status.complete</code></td>
<td>One when every output row is valid, including an empty batch.</td>
</tr>
<tr>
<td><code>output.status.approximation</code></td>
<td>One on nonempty batches because the log evidence and float32 probabilities are rounded.</td>
</tr>
</tbody>
</table>
<p>Each status view holds one <code>uint32</code>. Writable views of the same graph buffer must have
disjoint logical ranges and disjoint aligned binding ranges when bound in the same dispatch.
A batch supports at most 1,048,576 object–epoch rows, or 16 MiB for the largest packed output.
Nonempty batches require eight storage bindings per shader stage, and empty batches require
three. Device buffer and binding limits also apply.</p>
<p>The operation sums negative log2 likelihoods with a segmented scan. Quantization rounds
each log2 likelihood to increments of 2^-16. Its contribution to pairwise log2 odds error
is at most <code>256 * 2^-16</code>, separate from the rounding in float32 arithmetic and transcendental
functions. Exact zeros are tracked separately. The GPU may flush subnormal category weights
to zero before adding them. For example, two scaled change weights of 2^-127 can produce
zero even though their exact sum is the normal value 2^-126. Validity describes whether the
model posterior is defined. Approximation flags the numerical limits of the result.</p>
<p>{/* lens:GPUBayesianChangeAccumulation */}</p>
<h2 id="gpuobjectlineagechange"><code>GPUObjectLineageChange</code></h2>
<p>Attach per-epoch evidence to selected persistent IDs from <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpuobjectlineage">GPUObjectLineage</a>.
Add the lineage producer to the command graph, then pass its output as <code>lineage</code> when adding
<code>GPUObjectLineageChange</code>. Both stages run on the GPU. The likelihood prefixes use the
same Bayesian scan as <a href="#gpubayesianchangeaccumulation">GPUBayesianChangeAccumulation</a>.</p>
<h3 id="input-and-output-views">Input and output views</h3>
<p>Import <code>GPUObjectLineageChange</code> and <code>GPU_OBJECT_LINEAGE_OBSERVATION</code> from
<code>@luma-contributors/analysis/gpu-spatial-analysis</code>. All views use packed storage.</p>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Layout</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>epochCount</code></td>
<td>1–64 ordinal epochs, matching the source lineage.</td>
</tr>
<tr>
<td><code>lineage</code></td>
<td>Sorted history views <code>objectIds</code>, <code>observationRows</code> and <code>epochs</code>, plus <code>status.complete</code> from the lineage producer.</td>
</tr>
<tr>
<td><code>objectIds</code></td>
<td>One <code>uint32</code> persistent ID per requested series. Repeating an ID gives independent series with their own priors, miss likelihoods and coverage.</td>
</tr>
<tr>
<td><code>priors</code></td>
<td>One <code>float32x3</code> per series in unchanged, disappearance and modification order. Use finite weights in [0, 1] with at least one positive component.</td>
</tr>
<tr>
<td><code>missedLikelihoods</code></td>
<td>One <code>float32x3</code> per series in the same hypothesis order, containing the probability of no detection under each hypothesis.</td>
</tr>
<tr>
<td><code>semanticLabels</code></td>
<td>One <code>uint32</code> category per source observation in original epoch and feature order. Use <code>0xffffffff</code> for a missing category.</td>
</tr>
<tr>
<td><code>semanticLikelihoods</code></td>
<td>One <code>float32x3</code> per source observation, giving conditional category likelihoods for a detection.</td>
</tr>
<tr>
<td><code>appearanceEvidence</code></td>
<td>One <code>float32x3</code> per source observation, with each conditional appearance likelihood multiplied by its detection probability.</td>
</tr>
<tr>
<td><code>mask</code></td>
<td>One <code>uint32</code> per output slot. Zero indicates a coverage gap and nonzero indicates a surveyed slot.</td>
</tr>
<tr>
<td><code>parameters</code></td>
<td>Optional packed <code>float32</code> view of length two. Supply it exactly when requesting <code>output.onsetEpoch</code>, <code>output.reversalEpoch</code> or both.</td>
</tr>
<tr>
<td><code>output</code></td>
<td>Caller-owned views for gathered observations, posterior, validity and batch status, with optional onset and reversal views.</td>
</tr>
</tbody>
</table>
<p>The source columns use the same original epoch and feature order. The mask and per-slot outputs
use <code>seriesRow * epochCount + epoch</code>. Each slot gets an observation state independent of posterior
validity.</p>
<table>
<thead>
<tr>
<th><code>GPU_OBJECT_LINEAGE_OBSERVATION</code></th>
<th>Evidence at this slot</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>invalid</code> (0)</td>
<td>The ID is absent from the history. Every posterior for that ID is undefined.</td>
</tr>
<tr>
<td><code>beforeBirth</code> (1)</td>
<td>The slot precedes the ID's first observation. The posterior uses the normalized prior.</td>
</tr>
<tr>
<td><code>occluded</code> (2)</td>
<td>The slot is outside coverage. All three likelihood multipliers are one.</td>
</tr>
<tr>
<td><code>missed</code> (3)</td>
<td>The slot is surveyed after birth and has no matching detection. It uses <code>missedLikelihoods</code>.</td>
</tr>
<tr>
<td><code>observed</code> (4)</td>
<td>The slot is surveyed and has a matching row. Each likelihood multiplies detection probability by the conditional appearance and semantic factors.</td>
</tr>
</tbody>
</table>
<p>Supply <code>p_D(h) × g_appearance(z | h, D)</code> in <code>appearanceEvidence</code> and the conditional label
likelihood in <code>semanticLikelihoods</code>. Supply <code>1 − p_D(h)</code> in <code>missedLikelihoods</code> for the same
calibration. With neutral features and detection probabilities of 0.9 and 0.1 under unchanged
and disappearance, a detection moves equal odds to 9:1. A surveyed miss with likelihoods 0.1
and 0.9 returns those odds to 1:1. <a href="https://ba-ngu.vo-au.com/vo/RVVF_Bernoulli_TSP13.pdf#page=7">Ristic et al., equation 46</a></p>
<p>Likelihood factors must be finite and in [0, 1]. With a missing label, the original appearance
likelihood words pass through, including positive subnormal values. With a label, a product of
two positive factors must be normal in float32 (at least <code>2^-126</code> after multiplication).
A smaller product, including one that rounds or flushes to zero, invalidates that slot and
contributes no evidence to subsequent slots. A true zero likelihood excludes its hypothesis
from that point forward.</p>
<p><code>observationRows</code> and <code>semanticLabels</code> use <code>0xffffffff</code> for unavailable values. The gathered
<code>appearanceEvidence</code> retains the original words for observed slots and contains <code>[0, 0, 0]</code>
elsewhere. <code>posterior</code> is <code>float32x4</code> in unchanged, disappearance, modification and combined
change order. The combined change is the sum of disappearance and modification. Undefined
posteriors contain NaNs and have <code>validity</code> of zero. Invalid priors invalidate the full series.
Ruling out all supported hypotheses also leaves that epoch and later posteriors undefined.</p>
<p>Each status view holds one <code>uint32</code>. <code>invalidCount</code> counts undefined posterior rows.
<code>inputIncomplete</code> is one when <code>lineage.status.complete</code> differs from one, and <code>complete</code> requires
both a certified lineage and valid posteriors throughout. An incomplete lineage with usable IDs
can yield provisional posteriors, for example after event-buffer overflow or a geometry metric
failure. <code>approximation</code> is one on nonempty batches because the scan quantizes log evidence and
rounds probabilities in float32. An empty batch still reports the inherited certificate.</p>
<p>Split and merge branches use the producer's ID assignment directly. Each ID has its own
posterior history. An existing ID can resume contributing observations when coverage returns.
A geometric reappearance assigned a new ID starts a separate series. The scan assumes one
fixed hypothesis per series and conditionally independent appearance and label evidence given
the hypothesis and detection. Latent occlusion modelling remains outside this evidence model.</p>
<p>Active outputs and active inputs use separate physical buffers. Both gathered destinations
also use buffers separate from <code>output.observationRows</code>. Writable views have disjoint logical
ranges and disjoint aligned binding ranges when written together. Register one graph handle per
physical buffer. Inactive source views in an empty source history can share backing with
outputs and still undergo shape validation. That route fills gathered labels with <code>0xffffffff</code>
and appearance evidence with <code>[0, 0, 0]</code>.</p>
<p>A batch accepts 1–64 ordinal epochs, up to 262,144 source observations and up to 1,048,576
selected object–epoch slots. Nonempty batches require eight storage bindings per shader stage.
Empty batches require five, or six with thresholds. Device buffer and dispatch limits apply.
Replay with new contents to recompute the prefixes. The graph fixes the view identities,
shapes and epoch count.</p>
<h3 id="first-onset-and-subsequent-reversal">First onset and subsequent reversal</h3>
<p>Supply a packed <code>uint32</code> view of exactly <code>objectIds.length</code> rows for each requested destination.
Pack <code>parameters</code> with <code>getGPUObjectLineageChangeParameterValues</code> using <code>onsetThreshold</code> and
<code>reversalThreshold</code>, in that order. After float32 rounding the values must satisfy
<code>0 &#x3C;= reversalThreshold &#x3C; onsetThreshold &#x3C;= 1</code>. Update the caller-owned <code>GPUParameterBuffer</code>
between submissions to apply new thresholds to the same graph.</p>
<p>Onset is the first eligible epoch at or above <code>onsetThreshold</code>. Reversal is the first strictly
later eligible epoch at or below <code>reversalThreshold</code>. The pass finds onset internally for a
reversal-only request. An eligible slot has a valid posterior and an <code>observed</code> or <code>missed</code>
coverage state. Pre-birth slots and coverage gaps can carry probability and are skipped when
dating either event. Each output uses zero-based ordinal epochs and writes <code>0xffffffff</code> when
the event is missing. Thresholds are compared against component 3 of the published float32
posterior, the combined probability of disappearance or modification. Log-evidence quantization
can affect decisions near a threshold. These epochs summarize evidence under one fixed
hypothesis over the supplied history.</p>
<p>The optional pass adds one command on a nonempty batch and reads at most 64 slots per series.
Each requested destination is overwritten on every nonempty submission and must use a buffer
separate from <code>output.observationStates</code>, <code>output.posterior</code> and <code>output.validity</code>. A malformed
threshold update clears <code>status.complete</code> on every batch and writes missing epochs on a nonempty
batch. <code>status.invalidCount</code> still counts undefined posteriors and <code>status.inputIncomplete</code>
still reflects the lineage certificate. With valid thresholds, any epochs reported while the
batch is incomplete are provisional.</p>
<p>The contributor uses graph-owned scratch under <code>&#x3C;id>-internal-</code>. History key, likelihood and
Bayesian certificate allocations try numbered suffixes when their preferred IDs are occupied.
The delegated Bayesian accumulator uses the same policy for its own scratch buffers.</p>
<p>{/* lens:GPUObjectLineageChange */}</p>
<p>{/* parameters: GPUObjectLineageChange generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuobjectlineagechange-parameters"><code>GPUObjectLineageChange</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUObjectLineageChange</code>.</p>
<ul>
<li>Packer: <code>getGPUObjectLineageChangeParameterValues(settings)</code>, writes the <code>float32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUObjectLineageChangeParameterValues</code>:</p>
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
<td><code>onsetThreshold</code></td>
<td><code>number</code></td>
<td>First eligible epoch at or above this combined-change probability.</td>
</tr>
<tr>
<td><code>reversalThreshold</code></td>
<td><code>number</code></td>
<td>First later eligible epoch at or below this combined-change probability.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="pettitt-test-gpupettitttest">Pettitt test: <code>GPUPettittTest</code></h2>
<p><code>K = max_t |U_t|</code>, <code>U_t = sum_{i&#x3C;=t} sum_{j>t} sign(x_i - x_j)</code>, over the finite series in exact integers. Outputs one row per cell: <code>statistic</code> (uint32), <code>changeSlice</code> (the first slice after the
change, <code>GPU_PETTITT_TEST_NO_CHANGE_SLICE</code> under 2 finite slices) and <code>pValues</code> (<code>min(1, 2 exp(-6 K^2 / (n^3 + n^2)))</code>).
<code>pValues</code> uses Pettitt's large-sample approximation. Short or heavily tied series can give a
different decision from an exact conditional permutation test. For <code>[0,0,0,0,1,1,1,1]</code>,
<code>K = 16</code> and <code>changeSlice = 4</code>: the approximation gives <code>p = .13896690</code>, while exact conditional
enumeration of the 70 distinct arrangements of four zeros and four ones gives
<code>2/70 = .02857143</code>. The statistic's integer arithmetic does not make its p-value exact.</p>
<p><code>sliceCount &#x3C;= 512</code>. Checked against pyhomogeneity 1.1.
The operation forms are <code>GPUPettittTestOperation</code> and <code>CPUPettittTestOperation</code>; both return the
same approximate p-value and use the same layout and dimension names.
The first maximum wins; when all finite values are tied and there are at least two, <code>changeSlice</code>
is the second finite slice even though <code>statistic = 0</code> and <code>pValues = 1</code>.
With fewer than two finite observations the cell is untested: <code>statistic = 0</code>,
<code>changeSlice = GPU_PETTITT_TEST_NO_CHANGE_SLICE</code>, and <code>pValues = NaN</code>. Multiple-testing
adjustment excludes those cells from its family; tested constant cells retain <code>pValues = 1</code>.</p>
<p>{/* lens:GPUPettittTest */}</p>
<h2 id="corrected-emerging-hot-spot-trend">Corrected emerging hot spot trend</h2>
<p><code>GPUEmergingHotSpots</code> and <code>addSpaceTimeHotSpotsRecipe</code> take <code>trendAutocorrelationCorrection</code>:</p>
<ul>
<li><code>'none'</code> (default): the unmodified Mann-Kendall test, as before.</li>
<li><code>'hamed-rao'</code> (Hamed and Rao 1998): ranks of the Sen-detrended series, lags whose autocorrelation exceeds <code>trendCorrectionCriticalZ / sqrt(n)</code> (default 1.96).</li>
<li><code>'yue-wang'</code> (Yue and Wang 2004): autocorrelation of the Sen-detrended values over all lags.</li>
</ul>
<p><code>trendCorrectionMaximumLag</code> limits the lags (default every lag). An explicit value must be an integer
from 1 through 4,294,967,295; only lags through <code>n - 1</code> of the finite series are used. Missing slices
are removed before detrending, so the slope and autocorrelation use consecutive finite-series
positions. Both methods divide each lag's covariance sum by the full centered sum of squares,
without a lag-specific divisor. Hamed-Rao uses the absolute autocorrelation for its significance
filter. A nonpositive correction factor falls back to the unmodified variance; constant detrended
series also leave that variance unchanged. Exact comparisons of the detrended values (or their
midranks for Hamed-Rao) identify this constant case before using the centered variance, so rounding
in mean division cannot invent autocorrelation. No tolerance is used to discard small variation.
The correction is compile-time and needs
<code>sliceCount &#x3C;= GPU_EMERGING_HOT_SPOTS_MAXIMUM_CORRECTED_TREND_SLICE_COUNT</code> (63), where each cell can select the Sen slope in one
invocation. <code>trendS</code> and the category codes keep their meaning. Checked against pymannkendall 1.4.3.</p>
<h2 id="expectation-based-scan-gpuexpectationbasedspacetimescan">Expectation-based scan: <code>GPUExpectationBasedSpaceTimeScan</code></h2>
<p>The space-time permutation model of <code>GPUSpatialScanStatistic</code> conditions on the zone and bucket margins, so a rise shared by every zone is
explained by the bucket margin and is not a cluster (Tango et al. 2011). This scan compares the counts with a supplied <code>baseline</code> instead:
<code>F = C ln(C / B) + B - C</code> for <code>C > B</code>, Neill et al. (2005). It scans windows ending at the last bucket.</p>
<p>For each center and window length, the neighborhood is its nearest zones (the kNN table the scan builds,
<code>maximumNeighbors &#x3C;= 64</code>). Fast Subset Scan (Neill 2012): the best subset is a prefix of the zones sorted by
<code>C_i / B_i</code>, so an exact search over the subsets of the neighborhood is a fixed sort and one prefix scan.
Ordering compares exact cross-products of the finite float32 zone sums, so distinct ratios
remain ordered even when both quotients would overflow. Exact ratio ties retain neighbor-slot order.
Cells with non-positive or non-finite baselines contribute neither observed nor expected counts.
The remaining cells are summed per zone; a zone with no valid cell in the window is excluded.
The most likely cluster is reported with its member zones. For example, counts <code>[100,6,8]</code> with
baselines <code>[0,2,2]</code> contribute 14 cases and expectation 4 to the final two/three-bucket window,
not 114 cases. A negative or missing baseline cannot cancel a valid cell's expectation.</p>
<p>Construction captures settings, contexts and output-port maps. Mutating the caller's props later
does not change the validated graph; buffer contents and parameter views remain per-frame inputs.</p>
<p>Neighbor discovery defaults to <code>nearestZoneSearch: 'auto'</code>, which uses the same exact coordinate
indexes as the spatial scan for truncated lists (at most 64 rows). A whole-domain list uses
full-scan. Neighbors are ordered by <code>(separation key, zone row)</code>; a zero-distance tie with lower
rows can displace the center itself. For three coincident zones and <code>maximumNeighbors: 1</code>, every
neighborhood contains only row 0, so cases on rows 1 and 2 are outside those neighborhoods.
<code>'indexed'</code> selects it explicitly; <code>'full-scan'</code> selects the exhaustive route for comparison.
<code>contributor.nearestZoneSearch</code> reports the resolved route, and
<code>contributor.estimatedFullScanSeparationCount</code> bounds exhaustive separation evaluations per submission
by <code>5 * zones^2</code> for a shorter-than-domain list, or <code>zones^2</code> for a whole-domain list, excluding sorting.
Both scan classes also expose <code>estimatedIndexedCandidateSeparationCount = N²</code>,
<code>estimatedIndexedAxisSeparationCount = 2N(N+1)</code>, their sum as
<code>estimatedIndexedSeparationCount</code>, and <code>indexedRadixSortCount = 2</code> for each indexed frame,
where <code>N</code> is the zone count. These are conservative separation-call bounds and exclude sorting
work. Equal-latitude great-circle inputs can require all <code>N²</code> candidate calls: latitude pruning
cannot narrow them. No longitude pruning is assumed across wraps or poles.
Both routes order by <code>(separation key, zone row)</code> in planar and great-circle contexts. The index is
rebuilt each submission; axis-degenerate data can still require quadratic search work. See the
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-dynamics#gpuspatialscanstatistic">spatial scan neighbor discovery details</a>.</p>
<p><code>GPUExpectationBasedSpaceTimeScan.limits</code> describes route conditions and limits;
<code>GPUExpectationBasedSpaceTimeScan.getExecutionPlan(shape, deviceLimits)</code> checks the numeric
shape and reports the selected route, batch sizes, per-binding bytes, constraints and <code>feasible</code>
before allocating buffers. Count-table bindings use the smaller of the producer's 128 MiB cap
and the device limit. Indexed plans also include the published radix sort's key/value and
histogram/offset bindings (at least 64 bytes for a multirow radix sort); full-scan plans omit those
radix-only requirements. Supply <code>zones</code>, <code>timeBuckets</code>, <code>maximumNeighbors</code>,
<code>maximumWindowLength</code>, <code>maximumReplicates</code>, optional <code>nearestZoneSearch</code>, and the device's
<code>maxBufferSize</code> and <code>maxStorageBufferBindingSize</code> in bytes. This covers numeric admission;
actual views still undergo graph ownership, format, usage and alias checks.</p>
<p>Inference: <code>maximumReplicates</code> Monte Carlo replicates of independent Poisson counts from the baseline, each searched like the data.
The p-value is <code>(1 + #{replicate maxima >= observed}) / (P + 1)</code>.
Both scans report <code>pValueConstruction: 'upper-tail-count'</code> in inference metadata, including the
conditional scan with <code>rateDirection: 'both'</code>: windows of both directions compete in one maximum.
At 19 draws the minimum attainable p-value is <code>.05</code>, not the <code>.10</code> of a doubled minimum tail. Secondary clusters and repeated-analysis adjustment are not
implemented; convert with <code>getGPUScanRecurrenceInterval(pValue, analysisInterval)</code>. Checked against an exhaustive binary64 subset enumeration and the same Philox streams; the <code>scanstatistics</code> R package (GPL, R-only) was not run, so its fixture is pending.</p>
<p>Replicate sampling uses a product-of-uniforms Poisson sampler below mean 30 and PTRS rejection
sampling from mean 30 to below <code>1e7</code> (at most 64 proposals, then the rounded mean). At means
<code>>= 1e7</code>, it uses a rounded normal approximation because float32 cannot resolve the PTRS
acceptance calculation. The finite proposal limit and large-mean route are approximations.
<code>scan-sampling.spec.ts</code> checks sums, variance and CDF counts against independent SciPy Poisson
bounds at means 0, 0.5, 2, 29, 30, 100, <code>1e6</code> and <code>1e7</code>; these checks do not certify every mean.</p>
<p>Inputs: <code>cases</code> and <code>baseline</code>, <code>zones * timeBuckets</code> rows (<code>zone * timeBuckets + bucket</code>). The baseline is the caller's: for example a moving average of earlier buckets. Parameters (seed, replicate count,
per-frame window limit) are packed by <code>getGPUExpectationBasedScanParameterValues</code>. Limits on both routes: at most 64 neighbors per center, at most 32 buckets per window,
and 99,999 replicates total. The count table holds at most <code>2^25</code> words per batch,
<code>(batchReplicates + 1) * zones * maximumWindowLength</code>, with at most 4,096 replicates per batch
and 1,024 batches; each binding must also fit the device's byte limit.
Per-frame window-length requests above the uint32 range saturate before packing and are then
clamped to the compile-time capacity; they do not wrap to smaller windows.
Explicit per-frame window lengths must be finite and positive; they round down with a minimum of one.
The parameter packer captures each supplied setting once before validation and conversion, including
accessor-backed settings. The conditional scan packer follows the same capture rule.
The exhaustive test reference refuses neighborhoods above 16 zones because its subset count grows
exponentially. Larger GPU neighborhoods use independent closed-form cases, including a 31-zone
fixture whose only elevated singleton scores <code>2 ln 2 - 1</code>. The production limit remains 64 neighbors.
Outputs: <code>clusterZones</code>, <code>clusterStatistics</code> (<code>GPU_EXPECTATION_BASED_SCAN_CLUSTER</code>), <code>statistics</code> (maxima per replicate, observed first),
<code>summary</code> (<code>GPU_EXPECTATION_BASED_SCAN_SUMMARY</code>) and optional <code>zoneStatistics</code>.</p>
<p>{/* lens:GPUExpectationBasedSpaceTimeScan */}</p>
<h2 id="conditional-scan-input-diagnostics">Conditional scan input diagnostics</h2>
<p>For the Poisson model of <code>GPUSpatialScanStatistic</code>, an included cell with positive <code>cases</code>
and zero <code>baseline</code> is incompatible with the conditional null. Negative or non-finite baselines
are also invalid. A positive exposure whose binary exponent is more than 126 below the
largest positive exposure cannot survive this route's normal-float32 scaling: the frame is
reported as numerically unavailable, rather than certifying a no-cluster result. Optional
<code>output.status.invalidCount</code> counts incompatible or numerically lost cells; a count/population
overflow reports at least one. Invalid frames publish no clusters and fill inference statistics
with NaN even when the status destination is omitted. The summary's replicate-count word is
zero for an invalid frame because its batch dispatches are suppressed; valid frames report the
number of replicates actually evaluated. Zero cases at zero exposure are admissible.
The count and flags are reset each encoding. Space-time permutation margins use ordered parallel
integer prefixes; observed counts remain separate from replicate slots. Center overflow flags
are reduced afresh for the summary on every encoding.</p>
<p>The conditional scan's parameter packer accepts only <code>windowShape: 'circle' | 'nearest'</code> and
<code>rateDirection: 'high' | 'low' | 'both'</code>. Unknown strings are rejected before packing.</p>
<h2 id="prospective-mode-of-gpuspatialscanstatistic">Prospective mode of <code>GPUSpatialScanStatistic</code></h2>
<p><code>temporalMode: 'prospective'</code> keeps only windows that end at the last bucket, in the observed data and in every replicate. The default
<code>'retrospective'</code> is unchanged. No adjustment for earlier analyses is applied: report recurrence intervals with
<code>getGPUScanRecurrenceInterval(pValue, analysisInterval)</code>, in the unit of <code>analysisInterval</code>, and treat alarms from repeated analyses
accordingly (Correa et al. 2015; Kulldorff and Kleinman 2015).</p>`};export{e as default};