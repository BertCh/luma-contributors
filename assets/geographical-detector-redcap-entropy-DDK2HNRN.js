var e={slug:`api/gpu-spatial-analysis/geographical-detector-redcap-entropy`,title:`Geographical detector, constrained single linkage, spatial entropy and the contiguity-order correlogram`,html:`<h1 id="geographical-detector-constrained-single-linkage-spatial-entropy-and-the-contiguity-order-correlogram">Geographical detector, constrained single linkage, spatial entropy and the contiguity-order correlogram</h1>
<p><a id="geographical-detector-redcap-spatial-entropy-and-the-contiguity-order-correlogram"></a></p>
<p>STX-08, first group. Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>. Each method names its reference and what was
run against it. Where a reference package could not be installed, a binary64 CPU evaluation of the published definition stands in, and the section says so.</p>
<h2 id="geographical-detector-gpugeographicaldetector">Geographical detector: <code>GPUGeographicalDetector</code></h2>
<p>The label and response arrays support up to 16,777,216 rows at a 128 MiB storage binding limit.
The partition stage also caps <code>labelCapacity</code> at 33,554,431 at that binding size.</p>
<p>The factor detector of Wang et al. (2010): <code>q = 1 - SSW / SST</code>, the share of the variance of a response <code>values</code> explained by a
stratification <code>labels</code> (a classification, an administrative code, a zoning). It reads the sums of squares, strata sizes and strata means
from <code>GPURegionPartitionEvaluation</code> (which gained an optional <code>output.regionMeans</code> for this), then reduces the strata means in one tiled pass.
No float atomics; results are bitwise reproducible.</p>
<p>This interface is the factor detector. It does not return interaction classifications, risk
comparisons between strata or ecological comparisons between explanatory stratifications.
Those models have no input/result contract in this API. Separate single/joint stratifications
can each be passed to the factor detector to obtain q, without implying those additional tests.
The contributor reads declared construction fields once (including inherited getters) and
captures the output map. Later changes to caller label capacities or view maps cannot redirect
its graph; the original value/label buffers remain live inputs.</p>
<p><code>output.summary</code> is laid out by <code>GPU_GEOGRAPHICAL_DETECTOR_LAYOUT</code>: <code>q</code>, <code>fStatistic</code>
<code>F = ((N - L) / (L - 1)) q / (1 - q)</code>, <code>nonCentrality</code>, <code>strataCount</code> <code>L</code>, <code>observationCount</code> <code>N</code>, the two degrees of freedom and
<code>totalSumOfSquares</code>. Rows labelled <code>0xffffffff</code> or at or above <code>labelCapacity</code>, and rows whose value is NaN or infinite, are left out. A constant response gives NaN.</p>
<p>For solver-produced strata, supply the optional scalar uint32 <code>labelsComplete</code> together with
<code>output.labelsComplete</code> (one uint32 word). The output copies nonzero to 1 and zero to 0 on each
submission. Zero marks a provisional partition; all summary statistics remain available and
describe the supplied incumbent labels. Ordinary categorical or administrative labels need no
certificate: omit both ports. Neither the labels nor the certificate are a row count.</p>
<p>q uses the partition's directly accumulated <code>SSB/SST</code>, retaining small explained variation when
<code>SST-SSW</code> would round to zero. These independently reduced float32 SSDs can leave q a few ulps
below one even when the exact ratio rounds to one; q is not forced to one for nearly perfect
splits with positive SSW. A defined perfect partition with zero SSW and positive SSB publishes
exactly q = 1. For strata <code>[0]</code> and <code>[1,1,1,1]</code>, SSB = SST = 4/5, q = 1 and F = +Infinity.
A constant response still has undefined q and F. These numerical conditions are independent of
the optional partition-completeness certificate. For positive SSW, F uses the partition's exponent-safe pseudo-F
<code>((N-L)/(L-1)) * SSB/SSW</code>, with mantissas and exponents combined before scaling. It avoids
an intermediate ratio overflow when the final F is representable and remains finite when a
nearly perfect split rounds q to 1. Infinity represents zero within-
stratum SS with positive between-stratum SS. For <code>[0,0,0,1]</code> and <code>[10000,10000,10000,10001]</code>,
F is 800000000 and the packed-summary noncentral-F tail is about 1.52051e-24.
When positive within-stratum SS gives a finite mathematical F outside the float32 range,
F and its derived probability are NaN rather than a false exactly-perfect zero tail.
The small-signal regression has <code>SSB=2^-25</code>, <code>SSW=8</code>, <code>F=2.2351741790771484e-8</code> and
p about 0.9998855591. An extreme seven-stratum regression has <code>F=2^127</code> and p about
9.0780105121473e-20, despite its overflowing unscaled SS ratio.
When the absolute weighted mean sum in <code>nonCentrality</code> reaches <code>2^64</code>, the GPU scales one factor
and the observation count by the same power of two before forming their ratio. This keeps a
representable correction finite even when the unscaled square overflows. For strata
<code>[0.5h,1.5h]</code> and <code>[2.5h,3.5h]</code> at <code>h=2^62</code>, q is about 0.8, F is 8 and noncentrality is about 1.6.</p>
<p>Stratum-mean partials merge in parallel groups above 4,096 tiles, keeping the final summary
loop bounded. Up to 4,096 tiles retain the original accumulation order. The sparse-label
regression also exercises 4,097 tiles with just eight observations.</p>
<p>Before evaluating moments, responses whose largest usable magnitude is below <code>2^-32</code> receive
one common power-of-two normalization on the GPU. Integer bit classification retains tiny
response values before squaring and distinguishes zero from a subnormal word. Ratios and
noncentrality use the normalized moments; <code>totalSumOfSquares</code> is restored to response-squared
units with nearest-even float32 rounding, including subnormal results. Its stored value can
therefore round to zero while the dimensionless ratios remain defined. For strata <code>[0,2h]</code>
and <code>[4h,8h]</code>, SSW=<code>10h²</code>, SSB=<code>25h²</code>, q=<code>5/7</code>, F=<code>5</code> and noncentrality=<code>10/7</code>, both at
<code>h=1</code> and <code>h=2^-76</code>; underflow of an unnormalized within SS cannot certify a perfect split.</p>
<p>The p-value is computed on the host, from the read-back summary: <code>getGeographicalDetectorPValue(summary)</code> is the upper tail of the
non-central F distribution, summed as a Poisson mixture of incomplete beta functions in binary64 (<code>getNonCentralFUpperTail</code> is the
distribution tail itself). Both beta arguments are formed directly, retaining the smaller argument
even when the other rounds to one. Stable log-beta normalization handles disparate degrees of
freedom; weighted survival terms are accumulated in log space and rounded only after summation,
including subnormal tails. For finite positive <code>F</code>, supported non-centrality is at most 10000;
larger or infinite non-centrality throws an error. With valid positive degrees of freedom and finite
non-centrality, <code>F = Infinity</code> returns zero and <code>F &#x3C;= 0</code> returns one before applying that mixture
limit. This includes an exactly perfect detector (<code>SSW = 0</code>, positive <code>SST</code>) with non-centrality above 10000.
NaN statistics return NaN. Each mixture direction
and beta continued fraction is bounded by 100000 iterations; a convergence failure throws an error.
It is not computed on the GPU.</p>
<p>For consumers that can display a summary without inference, <code>readGeographicalDetectorPValue(summary)</code>
returns <code>{pValue, unavailableReason}</code>. A supported result has a numeric <code>pValue</code> and null reason;
an undefined statistic, unsupported range or numerical convergence failure has null <code>pValue</code> and
an explanatory reason. Unrelated read errors still throw. The strict helper above keeps its
throwing contract. Kepler preserves all summary rows, publishes null in the <code>pValue</code> row,
sets <code>summary.pValueStatus = 'unavailable'</code> and reports a
<code>geographical-detector-p-value-unavailable</code> warning with the reason. Supported probabilities have
<code>pValueStatus = 'available'</code>. The website readout likewise retains q and F and labels an
unavailable probability with its reason. For example, strata <code>[A,B,B,B]</code> with responses
<code>[1000,1001,1002,1003]</code> retain <code>q = 0.6</code> and <code>F = 3</code> even though their non-centrality exceeds 10000.</p>
<p>Reference: <code>geodetector</code> 0.2.0 (MIT) <code>q_statistic</code> and <code>q_significance_test</code>, whose formulas match the R <code>GD</code> package; its <code>_stats.py</code> ran in
<code>stx08-spatial-methods.py</code>. Differences from the reference, stated as they are:</p>
<ul>
<li>The package drops strata with a single row. This contributor keeps them (they add nothing to SSW but count in <code>L</code> and <code>N</code>). Compare on data whose strata have at least two rows.</li>
<li><code>nonCentrality</code> is the published formula <code>(sum_h mean_h^2 - (sum_h sqrt(N_h) mean_h)^2 / N) / sigma^2</code> with the population variance. It is not invariant to shifting <code>values</code>, and it differs from the textbook <code>sum_h N_h (mean_h - mean)^2 / sigma^2</code>. It was implemented as the reference computes it, not corrected.</li>
<li>float32 accuracy: <code>q</code> agrees to about <code>2e-5</code> in the fixture. <code>nonCentrality</code> subtracts nearly equal sums when the strata means dwarf their spread (the fixture's offset case, means near 50), and keeps one to two digits there; centre and scale <code>values</code> first when that matters, bearing in mind the formula is not shift invariant.</li>
</ul>
<p>{/* lens:GPUGeographicalDetector */}</p>
<p><a id="redcap-single-linkage-gpuredcapsinglelinkage"></a></p>
<h2 id="constrained-single-linkage-regions-gpuconstrainedsinglelinkageregions">Constrained single-linkage regions <code>GPUConstrainedSingleLinkageRegions</code></h2>
<p>The contributor cuts the <code>k - c</code> heaviest edges of the contiguity-constrained single-linkage tree,
where <code>k</code> is the per-frame region count and <code>c</code> is the number of trees in the forest.
<code>GPUSpatialWeightsMinimumSpanningTree</code> builds the tree with squared Euclidean dissimilarity
between standardised attributes. A stable <code>GPUSort</code> orders edges by <code>(cost, edge slot)</code>.
The contributor masks cut edges and labels the remaining weak components
(<code>createMaskedWeakComponentNodes</code>). The partition at <code>k</code> refines the partition at <code>k - 1</code>.</p>
<p>First-order single-linkage REDCAP (Guo 2008) chooses cuts by the reduction in within-region
sum of squared deviations (SSD). Compose <code>GPUSpatialWeightsMinimumSpanningTree</code> with
<code>GPUSkaterRegions</code> for that partition. On the path with values <code>[0, 1, 2.1, 3.3, 4.6, 6.0]</code>
and two regions, the heaviest-edge cut yields <code>{0..4}, {5}</code> (SSD 13.26). The SSD-based cut
yields <code>{0, 1, 2}, {3, 4, 5}</code> (5.85). Single linkage tends to peel off outlying rows.</p>
<p>The SSD distinction is covered by <code>redcap-audit-b.oracle.py</code>, which exhaustively evaluates all
five cuts of that path after float32 input rounding. With two additional islands and a target of
four regions, the heaviest-edge cut labels are <code>[0,0,0,0,0,5,6,7]</code> and its SSD is
<code>13.259999456405648</code>; MST followed by SKATER labels <code>[0,0,0,3,3,3,6,7]</code> and its SSD is
<code>5.853333263397228</code>. SKATER's cut log records slot 4 and a gain of <code>19.439999828338618</code>.
The node oracle checks the direct contributor, lowered GPU operation, CPU function and CPU
operation against those independent values. This verifies the SSD objective and the composition;
it does not verify the unavailable Guo primary paper or supply the other linkage tree builders.</p>
<p><code>parameters</code> holds the region count (<code>getGPUConstrainedSingleLinkageRegionsParameterValues</code>). Outputs: <code>labels</code> (the smallest row index of each region),
and optionally <code>regionCount</code> and <code>status</code> with <code>converged</code>, <code>iterationLimitReached</code> and <code>invalidCount</code> (the tree's non-finite entry count; an edge that touches a non-finite row costs <code>+Infinity</code>
and is cut first). The independent optional <code>status.iterationCount</code> receives the number of executed
label-propagation rounds: always <code>componentIterations</code>, because all scheduled rounds run even after
labels stabilize. It excludes the spanning-tree stage and is written even for a partition with no
retained edges; requesting it does not require either convergence output.
<code>regionCount</code>, <code>status.converged</code>, <code>status.iterationLimitReached</code> and <code>status.invalidCount</code>
require packed <code>uint32</code> views with at least one word, validated at
construction. Region count, convergence/iteration-limit flags and invalid count write only their
first word; spare scalar capacity remains untouched on ordinary, suppressed and recovery frames.</p>
<p>A supplied nonzero <code>weights.status.overflow</code> or <code>candidateOverflow</code> suppresses the partition:
every label is <code>0xffffffff</code>, <code>regionCount</code> is 0, and both convergence/iteration-limit flags are 0.
The executed iteration count and the attribute invalid count retain their own meanings. When the
producer restores complete weights and clears the loss flag, the next submission publishes the
ordinary partition again; a partial forest is never presented as a valid region assignment.
The contributor passes the original CSR and both supplied loss words directly to its minimum-spanning-tree
stage. That stage suppresses its tree flags and edge count on the GPU, and the contributor suppresses
the dependent partition outputs. Clean status words produce the same partition as weights without
status, and changing either word requires no graph recompilation.
Supply the producer's final <code>overflow</code> with any <code>requiredCount</code>. For producers reporting
<code>complete</code>, <code>converged</code>, <code>iterationLimitReached</code> or <code>unresolvedCount</code>, verify completeness
before construction and omit those views from the contributor input.
The contributor snapshots its declared weights, loss views and output maps before validation. Replacing
the caller's maps after construction cannot disconnect a validated loss port; change buffer
contents to resubmit with the same bindings.</p>
<p>{/* lens:GPUConstrainedSingleLinkageRegions */}</p>
<p>Limits and non-goals:</p>
<ul>
<li>Accepts 1–32 attribute columns. The attribute, row, neighbor and edge scratch allocations must
each fit one storage binding (33,554,432 32-bit entries at 128 MiB). The estimated graph is
limited to 32,768 command nodes.</li>
<li>The label propagation runs <code>componentIterations</code> iterations (default 32, at most 256) and <code>output.status.converged</code> reports whether that sufficed. A 300-row path with regions of 100 rows converged in 32; a region that is a much longer thin path may need more, and an unconverged labelling is not valid.</li>
<li>No minimum region size or bound (the GeoDa and <code>spopt</code> floor), and no full-order, average or complete linkage variants (they need the tree rebuilt per region). Weights must be symmetric.</li>
<li>Ties among edge costs are broken by the lower edge slot; other libraries tie-break differently, so compare on distinct costs.</li>
<li>float32: costs are float32 squared distances, so two edges whose true costs differ by about one part in <code>1e7</code> can swap order.</li>
</ul>
<p>The reference is the constrained single-linkage definition,
evaluated in binary64 with SciPy (minimum spanning forest, heaviest-edge removal, connected
components). For a connected graph with distinct costs, this agrees with
<code>sklearn.cluster.AgglomerativeClustering(linkage='single', connectivity=W)</code> on the same
preprocessed attribute table only if preprocessing and numerical distance handling preserve the
same edge order. Scikit-learn 1.6.1 replaces zero distances by machine epsilon during its
single-linkage MST construction. For the connected cycle <code>0–1–2–3–0</code>, raw values
<code>[0,0,1e-18,3e-18]</code> and three regions, its labels canonicalized to each cluster's smallest row
are <code>[0,1,1,3]</code>, while this contributor keeps the
exact zero-cost edge and returns <code>[0,0,2,3]</code>. Distinct costs alone do not ensure equivalence.
Scikit-learn 1.6.1 was run on this cycle and on connected and disconnected eight-row
fixtures in <code>redcap-audit-b.oracle.py</code>. Its <code>_fix_connectivity</code> completes a disconnected graph,
whereas this contributor never adds links: a six-row path and two islands requested as one region
remain three regions here, while scikit-learn joins them into one. Therefore that reference
equivalence requires connected inputs and matching numerical edge ordering. Existing SciPy fixtures also include a 7 by 7 and
a 9 by 5 lattice and a two-component graph, at region counts from 1 to above the row count.</p>
<p><a id="gpuredcapsinglelinkage-parameters"></a></p>
<p>{/* parameters: GPUConstrainedSingleLinkageRegions generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuconstrainedsinglelinkageregions-parameters"><code>GPUConstrainedSingleLinkageRegions</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUConstrainedSingleLinkageRegions</code>.</p>
<ul>
<li>Packer: <code>getGPUConstrainedSingleLinkageRegionsParameterValues(settings)</code>, writes <code>GPU_CONSTRAINED_SINGLE_LINKAGE_REGIONS_PARAMETER_LENGTH</code> (1) <code>uint32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUConstrainedSingleLinkageRegionsParameterValues</code>:</p>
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
<td><code>regionCount</code></td>
<td><code>number</code></td>
<td>Target region count, at least 1. A value at or below the number of trees of the spanning forest (the connected components of <code>weights</code>) cuts nothing; a value above the row count cuts every edge.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuredcapssdregions"><code>GPURedcapSSDRegions</code></h2>
<p><code>GPURedcapSSDRegions</code> constructs a linkage forest from a packed symmetric contiguity CSR
and a row-major float32 attribute table. It uses the CSR topology, regardless of the magnitude
of the weights. Population standardization is on by default. Supply <code>standardize: false</code> to
evaluate distances and SSD in the original attribute scale.</p>
<p><code>linkage</code> accepts <code>'single'</code>, <code>'average'</code> (default), <code>'complete'</code> and <code>'ward'</code>.
<code>constraint</code> accepts <code>'full-order'</code> (default) and <code>'first-order'</code>. Both merge only
contiguous clusters. Full order scores all cross-cluster pairs for single, average and
complete linkage. First order scores the original contiguity edges. Average uses Euclidean
distance. Ward requires full order and scores the increase in within-cluster SSD.
First-order complete adds the longest crossing contiguity edge, and the other linkages add the
shortest Euclidean bridge. Cluster ties use ordered minimum members and bridge ties use ordered
endpoints. <a href="https://doi.org/10.1080/13658810701674970">Guo (2008), §§3.2–3.3.3</a></p>
<p>Through 16 rows, the reference route evaluates all edge-cut masks with the requested region count and a
<code>minimumRegionSize</code> floor. Every component must meet the floor, including islands.
The smallest float32 within-region SSD over the constructed forest wins, with ties resolved by
ascending cut mask in merge order. Solutions at different counts need not form a hierarchy.
The reference implementation accepts 1–16 rows and 1–32 attribute columns, with up to
32,768 masks and 17 command nodes. <code>estimatedCommandNodeCount</code> includes optional passes.</p>
<p><code>output.labels</code> holds each region's minimum member row. Optional scalar outputs include
<code>regionCount</code>, <code>objective</code> and the following <code>status</code> views.</p>
<table>
<thead>
<tr>
<th>Status view</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>complete</code></td>
<td>One when a feasible exact-count cut has been published.</td>
</tr>
<tr>
<td><code>inputIncomplete</code></td>
<td>One if the CSR is malformed or asymmetric, an upstream overflow flag is nonzero, or a supplied completion certificate is zero.</td>
</tr>
<tr>
<td><code>invalidCount</code></td>
<td>Number of nonfinite attribute cells.</td>
</tr>
<tr>
<td><code>unresolvedCount</code></td>
<td>Through 16 rows, counts unordered row pairs with a nonzero coordinate difference below <code>2^-61</code> after common scaling. The larger route counts unresolved links and scoring work as described below.</td>
</tr>
</tbody>
</table>
<p>A cut is withheld when the requested count and size floor are infeasible, the input is incomplete,
or there are invalid cells or unresolved work. This publishes missing labels (<code>0xffffffff</code>),
a zero region count, a NaN objective and zero completion. Live inputs and parameters can recover
on the next submission. The reference difference guard keeps a squared contribution divided by at
most 16 rows in the normal float32 range. An extreme constant column can force down the common
scale and trigger the guard. Near ties are float32-sensitive, and the published SSD can overflow
when rescaled. Caller-owned outputs require buffers distinct from every supplied input view,
including CSR distances and status.</p>
<h3 id="first-order-single-linkage-above-16-rows">First-order single linkage above 16 rows</h3>
<p>Set <code>linkage: 'single'</code> and <code>constraint: 'first-order'</code> to use the larger CSR route.
It checks reciprocal CSR with strictly ascending neighbors and no self edges, builds a minimum
spanning forest in the selected attribute scale, and constructs its depth-first preorder on the
GPU. Equal link costs are ordered by the lower-row CSR slot. Each component starts at its smallest
original row, and outgoing tree arcs start in CSR order. The tiled scorer evaluates the uncut
forest or removes one edge. Equal float32 cut gains choose the earliest child in preorder. The
row floor applies to both split sides and every uncut component. The original reference kernels
and tie rule apply through 16 rows. All other linkage configurations retain that row cap.</p>
<p>The larger route accepts up to 1,048,576 rows, 32 attribute columns and 1,073,741,823 CSR slots,
subject to device storage binding limits. A nonzero absolute link difference outside the inclusive
range <code>2^-63</code> to <code>2^60</code> in the scoring metric counts that link as unresolved and withholds output.
The scorer also counts the normalization and gain diagnostics described in
<a href="#gpuredcapssdforestcut"><code>GPURedcapSSDForestCut</code></a>. Use
<code>getGPURedcapSSDForestCutParameterValues</code> to pack a count or floor above 16, with the same two-word
layout. For greedy repeated splitting, see <code>GPUSkaterRegions</code>.</p>
<p>{/* lens:GPURedcapSSDRegions */}</p>
<p>{/* parameters: GPURedcapSSDRegions generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuredcapssdregions-parameters"><code>GPURedcapSSDRegions</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPURedcapSSDRegions</code>.</p>
<ul>
<li>Packer: <code>getGPURedcapSSDParameterValues(settings)</code>, writes <code>GPU_REDCAP_SSD_PARAMETER_LENGTH</code> (2) <code>uint32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURedcapSSDParameterValues</code>:</p>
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
<td><code>regionCount</code></td>
<td><code>number</code></td>
<td>Exact requested count, including all the components of a disconnected input.</td>
</tr>
<tr>
<td><code>minimumRegionSize</code> (optional)</td>
<td><code>number</code></td>
<td>Every final region, including an island or an uncut component, must meet this row floor.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpuredcapssdforestcut"><code>GPURedcapSSDForestCut</code></h2>
<p>Score zero, one or two removed edges of a caller-supplied contiguity spanning forest. For
first-order REDCAP, supply a single-linkage minimum spanning forest. Encode the forest as three
equal-length packed uint32 views. <code>forest.rowOrder</code> maps preorder positions to original rows and
must be a permutation. <code>forest.parentPositions</code> indexes preorder positions, with roots pointing
to themselves. <code>forest.subtreeEnds</code> holds the exclusive end position of each contiguous subtree
interval, including the root. For a path <code>0–1–2</code> and island <code>3</code>, use <code>[0, 1, 2, 3]</code>,
<code>[0, 0, 1, 3]</code> and <code>[3, 3, 3, 4]</code>, respectively. The contributor checks the forest shape on
submission. An optional <code>forest.status.complete</code> must be nonzero. Supplied <code>overflow</code>,
<code>candidateOverflow</code>, <code>inputIncomplete</code> and <code>unresolvedCount</code> status words must be zero.</p>
<p>Supply 1–32 scoring columns as a packed row-major float32 view in original row order, already
in the desired scale. The hard row limit is 1,048,576. The entire attribute view and each scratch
view must fit the device storage binding limit. The two positive uint32 settings are bounded
by the row count. Request the original component count to leave the forest uncut, one more to
remove one edge, or two more to use the pair search below. Every resulting region must meet
<code>minimumRegionSize</code>, including uncut components and isolated rows.</p>
<p>Centered moments in 16-row tiles supply the sizes and means of the subtree and its remainder.
The gain is the squared distance between their means times the product of their sizes divided
by the component size. Maximizing this gain minimizes the within-region sum of squared
deviations (SSD) over eligible single-edge cuts under the float32 scoring rule. Equal gains
choose the earliest child in preorder. The optional objective rereads the original attributes
and computes SSD for all final regions, including uncut components, using final-region origins
and a fresh scale. Its rescaled value can overflow, and float32 rounding can change the order
of near-tied gains.</p>
<p><code>output.labels</code> gives the smallest original row of each region. Optionally publish
<code>regionCount</code>, <code>objective</code> and scalar <code>status</code> views. <code>complete = 1</code> indicates a feasible
result under the float32 scoring rule. <code>inputIncomplete = 1</code> indicates a malformed forest
or upstream loss, and <code>invalidCount</code> counts nonfinite cells. <code>unresolvedCount</code> includes
upstream unresolved work, nonzero normalized deviations below <code>2^-60</code>, and one count per
eligible candidate with a nonzero scaled mean gap below <code>2^-63</code> whose square could underflow.
When the request is unavailable, labels are <code>0xffffffff</code>, the count is zero, the objective
is NaN and <code>complete</code> is zero. Bound view shapes stay fixed while forest, attributes, parameters
and input status contents can change between submissions.</p>
<p>The implementation uses the analysis list-ranking helper and luma.gl’s published
<code>GPUReduction</code>. The direct CSR route also uses <code>GPUSpatialWeightsMinimumSpanningTree</code> and
luma.gl’s <code>GPUScan</code>. <a href="https://doi.org/10.1080/13658810701674970">Guo (2008), §§3.2–3.3.3</a></p>
<h3 id="two-removed-edges-on-a-supplied-forest">Two removed edges on a supplied forest</h3>
<p>Set <code>regionCount</code> to the input component count plus two and supply <code>maximumPairCount</code> at
construction. The budget is an integer from zero through <code>GPU_REDCAP_SSD_FOREST_CUT_MAXIMUM_PAIRS</code>
(1,048,576), with a default of zero. A forest with <code>edgeCount</code> non-root rows needs
<code>edgeCount * (edgeCount - 1) / 2</code> pair slots before size filtering. This fits the hard pair
cap for up to 1,448 non-root rows. Scratch capacity is bounded by the budget and the maximum
pair count implied by the fixed row count. The two-word score binding is at most 8 MiB.
The live forest and parameters determine the pair demand on each submission. The scorer uses
luma.gl’s published <code>GPUCompaction</code> to collect non-root positions in preorder.</p>
<p>For nested cuts in the same tree, the regions are the inner subtree, the outer subtree with the
inner subtree removed, and the complement of the outer subtree. For disjoint cuts in the same tree,
the third region is the complement of both subtrees. Cuts in different trees split each tree into
two regions. For each split tree and scoring column, the scorer adds the squared difference in
means times the product of the region sizes divided by the original tree size, for each pair of
resulting regions in that tree. It maximizes the leading gain word, then the trailing rounding
correction. Equal score words select the lexicographically earliest pair of preorder child
positions. The centered moments, individual contributions and trailing accumulation use float32.</p>
<p>Before checking the budget, the planner rejects an original tree below the row floor or a
requested count above the sum of <code>floor(componentSize / minimumRegionSize)</code> over original trees.
On an otherwise usable two-cut request that exceeds the pair budget, an optional one-row
<code>uint32</code> <code>output.status.candidateOverflow</code> is set to one. Infeasibility established by the floor
checks or by the exhaustive search leaves that status at zero. A budget exit publishes the
unavailable result described above. The two packed parameter words also serve zero- and one-cut
requests, which use the original scoring. Use <code>GPURedcapSSDForestCut</code> directly for the two-cut route.</p>
<p>{/* lens:GPURedcapSSDForestCut */}</p>
<p>{/* parameters: GPURedcapSSDForestCut generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpuredcapssdforestcut-parameters"><code>GPURedcapSSDForestCut</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPURedcapSSDForestCut</code>.</p>
<ul>
<li>Packer: <code>getGPURedcapSSDForestCutParameterValues(settings)</code>, writes <code>GPU_REDCAP_SSD_FOREST_CUT_PARAMETER_LENGTH</code> (2) <code>uint32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURedcapSSDForestCutParameterValues</code>:</p>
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
<td><code>regionCount</code></td>
<td><code>number</code></td>
<td>Exact desired region count, equal to the original component count plus zero, one or two.</td>
</tr>
<tr>
<td><code>minimumRegionSize</code> (optional)</td>
<td><code>number</code></td>
<td>Minimum row count for every output region. Defaults to 1.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="spatial-entropy-gpuspatialentropy-and-gpucategorypaircounts">Spatial entropy: <code>GPUSpatialEntropy</code> and <code>GPUCategoryPairCounts</code></h2>
<p>Both contributors capture category counts, category/CSR view maps, status/provenance metadata
and output maps before validation. Declared inherited getters are read once. Replacing those
maps or metadata later does not alter the validated graph; original GPU buffers remain live.
No distinct O'Neill estimator/mode is exposed: the available measures are the explicitly defined
Shannon, ordered-pair and endpoint-category quantities below.</p>
<p><code>GPUCategoryPairCounts</code> counts, over the links of a weights graph, the ordered category pairs and the rows per category, with exact integer atomics
(at most 32 categories). <code>GPUSpatialEntropy</code> builds on it: the Shannon entropy of the categories, the entropy of the origin and destination category of a link, the
co-occurrence entropy of the ordered pair (Leibovici 2009), and the endpoint-category mutual information
<code>H(origin) + H(destination) - H(pair)</code>, with its share of the destination entropy. All in nats. Every active slot (positive weight, another row: the shared neighbor rule) is a link;
self slots and zero-weight slots are not, and the size of a positive weight is not used: use
contiguity weights, or separate distance-band weights to obtain ordered-pair entropies per band
for comparison. These runs do not compute Altieri's decomposition. <code>output.summary</code> is laid out
by <code>GPU_SPATIAL_ENTROPY_LAYOUT</code>.</p>
<p>Category row counts and Shannon entropy depend only on the category rows, independently of
adjacency. With a complete graph containing no links, the link count is 0 and every link entropy
and mutual information is NaN; row counts and Shannon entropy retain their category-only values.
Both contributors require a verified complete CSR. Omit upstream loss, requirement, completeness,
iteration and unresolved-work status views once you have verified the graph.</p>
<p>Entropies are float32 from exact counts, with fixed pairwise accumulation of the entropy terms.
Two invocations compute integer totals and four parallel invocations each reduce one entropy,
visiting at most 32² counters
(<code>GPU_CATEGORY_PAIR_COUNTS_MAXIMUM_CATEGORY_COUNT = 32</code>). Eight publication invocations then
read those reduced values. Independent uniform 16- and
26-category tables have joint entropies <code>ln(256)</code> and <code>ln(676)</code> and exactly zero mutual
information. Device verification of their absolute error near zero is pending; no measured
near-zero tolerance is claimed here.
Altieri, Cocchi and Roli's decomposition uses mutual information between unordered category pairs
and distance classes; it is not the endpoint-category mutual information returned here. That
decomposition and Batty's area-weighted entropy require distance-class/area inputs absent from
this interface. Separate distance-band graphs provide ordered pair entropies for comparison.
Reference: independent binary64 NumPy/SciPy evaluations of the definitions above
(<code>stx08-spatial-methods.py</code> and <code>categorical-association-audit.oracle.py</code>); no pinned <code>SpatEntropy</code> run.</p>
<p><code>GPUCategoryPairCounts</code> and <code>GPUSpatialEntropy</code> reject any supplied <code>weights.status</code> view for
<code>overflow</code>, <code>candidateOverflow</code>, <code>requiredCount</code>, <code>complete</code>, <code>converged</code>, <code>iterationLimitReached</code>
or <code>unresolvedCount</code> at construction. Their output layouts have no field for upstream loss.
Before passing a complete CSR without those views, check all supplied producer evidence. Require
zero overflow flags, a required count within the retained link count and slot capacity, affirmative
completeness and convergence flags, and zero iteration-limit and unresolved-work indicators, wherever
the producer supplies them. Repeat these checks each time the producer writes a new CSR, or use an
immutable verified copy.</p>
<p>{/* lens:GPUCategoryPairCounts */}</p>
<p>{/* lens:GPUSpatialEntropy */}</p>
<h2 id="correlogram-over-contiguity-orders-addcontiguityordercorrelogramrecipe">Correlogram over contiguity orders: <code>addContiguityOrderCorrelogramRecipe</code></h2>
<p>Global Moran's I with analytic inference for the neighbors at exactly 1 to <code>maximumOrder</code> steps: per order <code>GPUSpatialWeightsAlgebra</code> <code>higherOrder</code>,
<code>GPUSpatialWeightsTransform</code> <code>'row'</code> and <code>GPUGlobalSpatialStatistics</code>. <code>outputs.correlogram</code> holds <code>GPU_CONTIGUITY_ORDER_CORRELOGRAM_COLUMNS.length</code> floats per order (I, expectation,
both variances, z and p under normality and randomization, <code>n</code>, island count). <code>outputs.incompleteOrders</code> is one flag per order; it includes upstream final/candidate loss and either loss introduced by that order. A flagged order publishes NaN Moran statistics and inference. Clearing input loss and resubmitting the same graph restores defined results when the order fits.
Capacities grow with the order: the defaults (<code>slotCapacity</code> and <code>workCapacity</code>) hold a square lattice, and memory is <code>maximumOrder</code> times the order capacity.
<code>intermediates.orderWeights</code> contains the algebra's described, row-standardized results. For
orders above one it omits <code>status.requiredCount</code>, which can describe retained intermediate work
after candidate loss; the raw algebra diagnostic remains available on the contributor's destination.
The public intermediate keeps <code>candidateOverflow</code> so downstream inference still suppresses loss.</p>
<p>Reference: a binary64 breadth-first ring construction and Moran's I with the <code>esda.Moran</code> expectation and variances, in <code>stx08-spatial-methods.py</code>; libpysal and esda
were not installed. The fixture has an 8 by 8 and a 10 by 6 lattice for orders 1 to 5. The reference excludes rows with no neighbor at an order, as <code>islands: 'exclude'</code> does; no fixture exercises an island order.</p>
<p>{/* lens:addContiguityOrderCorrelogramRecipe */}</p>`};export{e as default};