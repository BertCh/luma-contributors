var e={slug:`api/gpu-spatial-analysis/track-similarity-measures`,title:`Track similarity: EDR, ERP, SSPD and bounded search`,html:`<h1 id="track-similarity-edr-erp-sspd-and-bounded-search">Track similarity: EDR, ERP, SSPD and bounded search</h1>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>.</p>
<p><code>GPUTrackSimilarity</code> computes, besides Hausdorff, discrete Frechet, DTW and LCSS, three more
measures on the same pair list, and <code>GPUTrackSimilaritySearch</code> can prune on cheap lower bounds
before it evaluates any of them. Tracks are planar or great-circle vertex lines without time.
The contributor and <code>computeTrackSimilarityOnCPU</code> require <code>pairB.length</code> to equal <code>pairA.length</code>.
A mismatch reports the expected and received lengths.</p>
<p>Multipart <code>featureOffsets</code> is accepted by the contributor, GPU/CPU operations and direct CPU
function for Hausdorff, maximum distance and SSPD. Pair indices select logical features. Distances
use the union of the parts, with no connecting segments; densification stays within each part.
SSPD averages over all original vertices of each feature, including repeated part endpoints.
Empty features produce NaN distances and <code>emptyTrack</code>; invalid/inactive pair rows produce NaN
and <code>invalidPair</code>. The operations accept an optional graph-value <code>featureOffsets</code> on either line
input. Their descriptors are captured at construction.
Entire empty coordinate columns with <code>lineOffsets=[0]</code> and <code>featureOffsets=[0,0]</code> denote one
empty feature: track outputs publish NaNs/status 1; search publishes NaNs/status 2 and <code>matched=0</code>.
Terminal-only <code>lineOffsets=[0]</code>, <code>featureOffsets=[0]</code> denote zero features; a requested pair row 0
is absent (base status 4), while an empty pair list has no output rows. Generated
geometry can have spare part capacity. CPU forms use the terminal feature offset as its active
part count and require remaining line offsets to repeat the terminal vertex offset.</p>
<p>Frechet, DTW, EDR, ERP and LCSS require ordered, continuous traversals. A multipart geometry does
not specify the order, direction or connection between disconnected parts. Those measures refuse
<code>linesA.featureOffsets</code> / <code>linesB.featureOffsets</code>; supply explicit single-part tracks with the
chosen traversal, or select a set metric. This decision applies to the direct CPU function too;
its default request for every measure therefore requires explicit <code>measures</code> for grouped inputs.</p>
<p><code>GPUTrackSimilaritySearch</code> accepts the same grouping for <code>metric: 'hausdorff'</code> and
<code>'symmetric-segment-path'</code>. Bounds use each feature's union box; exact evaluation uses its
disconnected parts. Top-k indices and summaries are grouped by logical feature rows, including
empty features. Sequence-metric search has the same explicit-traversal refusal. Search has no
separate operation form or CPU twin.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Measure</th>
<th>Source</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>editDistanceOnRealSequence</code></td>
<td>EDR</td>
<td>Chen, Ozsu and Oria, SIGMOD 2005</td>
</tr>
<tr>
<td><code>editDistanceWithRealPenalty</code></td>
<td>ERP</td>
<td>Chen and Ng, VLDB 2004</td>
</tr>
<tr>
<td><code>symmetricSegmentPathDistance</code></td>
<td>SSPD</td>
<td>Besse, Guillouet, Loubes and Royer, 2016</td>
</tr>
<tr>
<td><code>hausdorff</code> (existing)</td>
<td>symmetric Hausdorff</td>
<td>Shapely/GEOS, the one <code>movingpandas.Trajectory.hausdorff_distance</code> calls</td>
</tr>
</tbody>
</table>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUTrackSimilarity} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addTrackSimilarityMeasuresExample0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  linesA</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUTrackSimilarity>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'linesA'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  linesB</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUTrackSimilarity>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'linesB'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  pairA</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUTrackSimilarity>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'pairA'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  pairB</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUTrackSimilarity>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'pairB'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  edr</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUTrackSimilarity>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'editDistanceOnRealSequence'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  erp</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUTrackSimilarity>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'editDistanceWithRealPenalty'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  sspd</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUTrackSimilarity>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'symmetricSegmentPathDistance'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">linesA</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">linesB</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">pairA</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">pairB</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">edr</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">erp</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">sspd</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTrackSimilarity</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    linesA, linesB, pairA, pairB,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    editDistanceTolerance: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">25</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,          </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// EDR match distance, context length unit</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    editDistanceGapPoint: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">],       </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// ERP gap point</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    output: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      editDistanceOnRealSequence: edr,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      editDistanceWithRealPenalty: erp,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      symmetricSegmentPathDistance: sspd</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>With gap <code>(0,0)</code>, <code>[(1,0),(2,0)]</code> and <code>[(1,0),(0,0),(2,0)]</code> have ERP zero:
inserting the gap vertex costs zero. Distinct tracks can compare equal; <code>erp === 0</code> is not a
safe deduplication test. The reverse-triangle lower bound remains valid.</p>
<h2 id="definitions">Definitions</h2>
<ul>
<li><strong>EDR.</strong> The least number of insertions, deletions and substitutions that turns one (densified)
vertex sequence into the other. Two vertices match, at cost 0, when their distance is at most
<code>editDistanceTolerance</code>; a substitution of non-matching vertices, an insertion and a deletion
cost 1. The result is a whole number and is not normalized; divide by the longer vertex count for
the normalized form. The match test is a metric ball like this package's <code>lcssTolerance</code>; Chen's
original uses a per-axis box.</li>
<li><strong>ERP.</strong> A substitution costs the distance between the two vertices; an insertion or a deletion
costs the distance of the vertex to the fixed <code>editDistanceGapPoint</code>. ERP is a pseudometric on raw sequences when the gap point is a permitted vertex. The gap
point is <code>[x, y]</code> in planar contexts and <code>[longitude, latitude]</code> degrees on the sphere.</li>
<li><strong>SSPD.</strong> The mean over the original vertices of one track of the distance to the nearest point
of the other track's polyline (the segments, not only the vertices), averaged over both
directions. It is not densified and has no vertex cap.</li>
<li><strong>Hausdorff</strong> is the existing output, unchanged.</li>
</ul>
<p>Planar Fréchet decisions, EDR matches and LCSS matches use inclusive Euclidean membership on the
stored coordinates, before rounding a displayed norm. Clear comparisons take the fast path;
ambiguous GPU comparisons expand the original endpoint products into exact integer sums, so
rounding the coordinate subtraction cannot erase a separation. At radius 1, both
<code>(-2^-25,0) → (1,0)</code> (exact distance <code>1+2^-25</code>) and <code>(0,0) → (1,2^-13)</code> (exact squared distance
<code>1+2^-26</code>) are outside. Each singleton pair can display Fréchet <code>1</code> while <code>frechetWithin=0</code>,
EDR is <code>1</code> and normalized LCSS is <code>0</code>. <code>(0,0) → (1,0)</code> is exact equality and is included:
<code>frechetWithin=1</code>, EDR <code>0</code>, normalized LCSS <code>1</code>. Direct and named forms use the same rule;
search uses the producer's Fréchet decision and the same LCSS membership in its possible-match bound.
This agreement applies when the predicates receive the same vertex coordinates.
Virtual densified vertices can differ between CPU and GPU: the CPU interpolates in float64,
while GPU virtual vertices use float32 arithmetic. Near a threshold, these different vertices
can change Fréchet, EDR and LCSS decisions even though both predicates compare their inputs
correctly. For example, parallel segments <code>[(1048576,0),(1048576.125,4)]</code> and
<code>[(1048576.125,0),(1048576.25,4)]</code>, with <code>densify=0.5</code> and tolerance <code>0.125</code>, have CPU
midpoints separated by <code>0.125</code>, but GPU midpoint x coordinates round to <code>1048576</code> and <code>1048576.25</code>.
The CPU returns within 1, EDR 0, LCSS 1; GPU interpolation gives within 0, EDR 1, normalized
LCSS <code>2/3</code> (rounded to float32). Original-vertex planar comparisons share the stored-coordinate rule;
geographic comparisons also retain backend differences in distance arithmetic.</p>
<p>For geographic Hausdorff and SSPD, projection and interpolation use one wrapped start-to-end
longitude arc. The nearest-segment candidate is compared with both endpoints; its distance never
exceeds either endpoint distance. This holds for queries on the opposite side of the globe as well
as for queries near the antimeridian. For example, the point <code>(0°, 0°)</code> and segment
<code>(100°, 0°) → (-100°, 0°)</code> have Hausdorff and SSPD distances of <code>100° × sphereRadius × π / 180</code>
with default densification. The local projection remains an approximation for long edges.</p>
<p>EDR and ERP run the anti-diagonal dynamic program of DTW with one extra table row and column for
the empty prefix, so the boundary prefix costs come from the same recurrence; they share the
shorter-track cap <code>maximumFrechetVertexCount</code> (<code>frechetCapExceeded</code> in <code>pairStatus</code>, NaN result)
and <code>densify</code>. SSPD uses 64 lanes per pair with fixed-order lane sums and a fixed binary tree (no
atomics). EDR is exact in f32; ERP sums in f32, so its error grows with <code>n + m</code> like DTW.</p>
<p>The CPU twin creates densified points only for requested measures that use them. Requests limited
to <code>maximumDistance</code> and/or <code>symmetricSegmentPathDistance</code> use the original vertices, even with a
small positive <code>densify</code>. For measures that densify, each expanded track must have at most
<code>2^32 - 1</code> vertices (the JavaScript array length limit); the CPU checks that count before
allocating the dense points. An explicit <code>maximumFrechetVertexCount</code> also binds CPU dynamic-program
measures: beyond the shorter densified track cap, status is <code>frechetCapExceeded</code> and their distances
are NaN (decisions are zero). Hausdorff, SSPD and maximum distance remain available. Omitting that
prop leaves the CPU shorter-track count uncapped.
The GPU also checks expanded counts only when a requested measure uses densification, and checks
the shorter-track cap only when a dynamic-program measure is requested. A maximum-distance-only
or SSPD-only request therefore remains valid when an unused expanded count would exceed uint32.</p>
<p>Hausdorff, EDR, ERP and SSPD are not in the MovingPandas 0.23 distance list except Hausdorff, DTW,
LCSS and Frechet, so EDR, ERP and SSPD are verified against double-precision definitions written
from the papers (see Verification).</p>
<h2 id="lower-bounds-and-pruned-search">Lower bounds and pruned search</h2>
<p>Empty positions with <code>lineOffsets=[0]</code> and <code>featureOffsets=[0]</code> contain zero tracks;
<code>featureOffsets=[0,0]</code> contains one empty track.</p>
<p><code>GPUTrackSimilaritySearch</code> takes <code>metric</code> <code>'hausdorff'</code>, <code>'edit-distance-on-real-sequence'</code>,
<code>'edit-distance-with-real-penalty'</code> or <code>'symmetric-segment-path'</code> in addition to the previous
metrics. For each pair it first computes an <code>O(n + m)</code> lower bound from the original vertices and
writes it to <code>output.lowerBound</code>. Pairs whose bound exceeds the <code>threshold</code> (with a relative f32
margin of <code>1e-6</code>) get status 1 and skip the measure, and their distance is NaN. The survivors are
compacted and evaluated, and <code>topK</code> selects the exact stable top-k among the pairs within the
threshold, grouped by <code>pairA</code>.
The bound and exact stages use the spatial context captured at construction. Search validates
shared metric options, including the DTW band radius, at construction for every survivor capacity.</p>
<table>
<thead>
<tr>
<th>Measure</th>
<th>Planar lower bound</th>
<th>Great-circle lower bound</th>
<th>Why it never exceeds the measure</th>
</tr>
</thead>
<tbody>
<tr>
<td>Hausdorff</td>
<td>largest distance of a vertex of one track to the bounding box of the other</td>
<td><code>0</code></td>
<td>planar tracks lie in their boxes; geographic zero is conservative and does not prune</td>
</tr>
<tr>
<td>SSPD</td>
<td>the same with means</td>
<td><code>0</code></td>
<td>planar mean box distances cannot exceed mean polyline distances; geographic zero does not prune</td>
</tr>
<tr>
<td>EDR</td>
<td><code>max(n, m)</code> minus the fewer vertices that lie within the tolerance-widened box of the other track</td>
<td><code>abs(n - m)</code></td>
<td>planar vertices outside the widened box cannot match; every extra geographic vertex costs an edit</td>
</tr>
<tr>
<td>ERP</td>
<td>absolute difference of the two sums of vertex distances to the gap point</td>
<td>the same with great-circle gap distances</td>
<td>ERP obeys the reverse triangle inequality even as a pseudometric; its distance to the empty sequence is that sum</td>
</tr>
<tr>
<td>Frechet, DTW</td>
<td>larger endpoint distance</td>
<td>larger great-circle endpoint distance</td>
<td>the first and last vertices are always coupled</td>
</tr>
</tbody>
</table>
<p>Here <code>n</code> and <code>m</code> are original vertex counts. Separated geographic singleton tracks have EDR
lower bound <code>abs(1 - 1) = 0</code>, even if the evaluated EDR is 1.
Planar EDR widens its box by <code>tolerance * 1.000001</code> and publishes an integer count difference;
it does not subtract summation slack. The SSPD and ERP bounds account for summed-distance
rounding: planar SSPD multiplies by <code>max(0, 1 - (n + m) * 1.2e-7)</code>, and ERP subtracts
<code>(n + m) * 1.2e-7 * (sumA + sumB)</code> in either context.</p>
<p>Pruning is exact: it only skips pairs that cannot be within the threshold. The threshold is the
caller's. To get the k nearest tracks without a known radius, run a first search with a generous
threshold or take the k-th distance of an earlier frame, widen it by about <code>1e-4</code> for f32 rounding,
and search again; a threshold-free adaptive top-k that tightens the radius while it runs is not
implemented.</p>
<p>Why this matters: a 2024 study (Ni et al., PVLDB 2024, arXiv 2311.00960) measured batched GPU DTW
over 512 pairs at only about 4.5 times a CPU (28.11 s against 6.21 s), so the pairs that never
reach the dynamic program are the larger saving than a faster program.</p>
<h2 id="verification">Verification</h2>
<ul>
<li><code>test/oracles/track-similarity-edit-measures.py</code> (MovingPandas 0.23.0, Shapely 2.2.0, Python
3.15) writes <code>fixtures/track-similarity-edit-measures.json</code>. <code>hausdorff</code> and
<code>dynamicTimeWarping</code> come from <code>Trajectory.hausdorff_distance</code> and <code>Trajectory.dtw_distance</code> and
are asserted equal to Shapely and to an independent DTW program; EDR, ERP and SSPD are written
from the paper definitions in recursive head/rest form, which differs from the GPU's table.</li>
<li>Specs in <code>test/gpu-spatial-analysis/track-similarity/</code>: the GPU against the fixture (planar and
great circle, tracks across the 256-lane strip boundary, cap status), fixed-order SSPD
repeatability, lower bounds at most the true distance for 404 random and degenerate pairs in
double precision and on the GPU, and pruned top-k equal to the unpruned top-k and to a CPU
reference.</li>
</ul>
<h3 id="operation-forms">Operation forms</h3>
<p><code>GPUTrackSimilarityOperation</code> and <code>CPUTrackSimilarityOperation</code> accept logical planar or
longitude/latitude great-circle line
positions/offsets for one or two line sets, pair-index columns, explicit <code>pairCount</code>, optional
active-pair count, and optional Fréchet epsilon. Select distance/relationship outputs by name;
<code>pairStatus</code> is the per-pair bit set that distinguishes invalid/empty/capped results. Inactive
pairs share the invalid bit with invalid indices: use <code>activePairCount</code> to identify the
inactive suffix. The CPU honors an explicit <code>maximumFrechetVertexCount</code> for dynamic-program
measures; omitting it removes that CPU cap. CPU/GPU rounding may differ. The GPU operation is
the base metric form of <code>GPUTrackSimilarity</code> and uses built-in graph lowering.</p>
<p>For decision-only Fréchet requests, inspect <code>pairStatus</code> before using the decision: a zero
relationship can mean invalid, empty or capped input rather than a measured rejection.
<code>activePairCount</code> belongs to base similarity and its operations; it identifies that base pair
list's inactive suffix. <code>GPUTrackSimilaritySearch</code> has no <code>activePairCount</code> prop. For LCSS search,
request <code>output.similarity</code> and <code>output.upperBound</code>; for distance-metric searches request
<code>output.distance</code> and <code>output.lowerBound</code>. Ports inactive for the selected metric are rejected
at construction (for example <code>output.distance</code> with <code>'longest-common-subsequence'</code>). All search
pairs are supplied explicitly; top-k summarizes evaluated matches and its own capacity/status.</p>
<p>Read <code>decodeGPUTrackSimilarityPairStatus</code> on base pair-status readback. Bit 8 is <code>invalidGeometry</code>;
bit 16 is <code>invalidDecisionThreshold</code>. An identical pair with negative epsilon can have distance 0,
<code>frechetWithin</code> 0 and status 16: the decision is unavailable, not a measured rejection. Use
<code>decisionValid</code> before interpreting the decision and the decoder's measure-validity fields for distances.
For <code>GPUTrackSimilaritySearch.output.status</code>, read the search codes directly. A value of 0 means
the pair was evaluated, 1 means the bound pruned it, 2 means the pair, data or threshold was
invalid, 4 means the dynamic-program capacity was exceeded and 8 means the survivor capacity
was exceeded.</p>`};export{e as default};