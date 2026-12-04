var e={slug:`api/gpu-terrain/output-oracles`,title:`Terrain output oracles`,html:`<h1 id="terrain-output-oracles">Terrain output oracles</h1>
<p>Texture publications are caller-owned outputs. Requesting a texture without its corresponding
buffer still computes and publishes channel zero; requesting both publishes the same defined
quantity to each. The texture-only tests use poisoned storage and independently expected values
on a nine-cell flat raster, including the last invocation of a partial workgroup.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Flat-fixture expectation</th>
</tr>
</thead>
<tbody>
<tr>
<td>Horizon solid-angle sky view</td>
<td>1</td>
</tr>
<tr>
<td>Relief hillshade, one 30-degree light</td>
<td>0.5</td>
</tr>
<tr>
<td>Relief with exposure 0.5</td>
<td>0.25</td>
</tr>
<tr>
<td>Solar hours, one two-hour daylight sample</td>
<td>2 hours</td>
</tr>
<tr>
<td>Solar energy, DNI 100 and diffuse 10 at 30 degrees for two hours</td>
<td>120 Wh/m²</td>
</tr>
<tr>
<td>Shadow illumination, ambient 0.2 and sun 0.6 at 30 degrees</td>
<td>0.5</td>
</tr>
<tr>
<td>Cast-shadow visibility, sun above flat ground</td>
<td>1</td>
</tr>
</tbody>
</table>
<p>These are mathematical expectations, not captured GPU results. GPU qualification is recorded
separately by the local gate; adding a spec does not establish that the GPU executed it correctly.</p>
<h2 id="counts-and-status">Counts and status</h2>
<p>Summit <code>candidateOverflow</code> describes loss before final publication. An exact summit mask has
no candidate loss, so this flag is zero even when a zero-capacity final ID list reports
<code>count=0</code>, <code>requiredCount=1</code>, and <code>overflow=1</code>. Do not substitute final-capacity overflow for it.</p>
<p>Iteration counts describe executed GPU rounds, including the unchanged confirming round.
On a one-cell fixpoint, relaxation fill with positive epsilon, downstream pointer jumping and
Euler-tour ranking each count one round. Flat resolution counts three rounds because it confirms
three separate relaxations. CPU operation forms normally report zero for these GPU-specific
diagnostics. With an explicit watershed <code>maximumIterations</code>, however, the CPU form counts
synchronous pointer-jumping rounds, including confirmation. For <code>[1,1,0]</code> with budget one,
pointers <code>[1,2,2]</code> become <code>[2,2,2]</code>: labels are all 2, but convergence is 0, limit reached is 1,
and iteration count is 1. Budget two permits the unchanged confirmation and reports <code>[1,0,2]</code>.
Requesting only filled elevation and flat diagnostics still runs flat resolution: the singleton
at elevation 7 reports convergence 1 and three GPU rounds even without a routing raster output.
An explicit CPU flat budget also counts those three confirming stages. On a 3×3 raster of tens
with zero fill epsilon, the lower stage changes the center from infinity to 2 in its first round.
Budget one therefore reports flat convergence 0 and count 3 in both operation forms; budget two
permits the lower confirmation and reports convergence 1 and count 4. Incomplete flats suppress
directions, classes, accumulation and streams with their unresolved values, while filled elevation
stays usable. CPU flat stages use frozen tile halos, so cross-tile GPU scheduling can affect which
flat budget suffices. Without an explicit flat budget the CPU retains exact complete traversals.</p>
<p>An explicit watershed budget is in <code>[1,1024]</code> on both operation forms and the CPU function.
Each explicitly budgeted GPU round copies its input pointers before updating them. The chain
<code>[1,1,1,0]</code> at budget one thus gives <code>[UNRESOLVED,3,3,3]</code> and status <code>[0,1,1]</code> on both forms,
independent of invocation order. The default GPU route retains its in-place jumping schedule.</p>
<p>Either flat diagnostic can be selected alone, including an explicitly undefined companion key.
Flat convergence and count share one finalizer dispatch, so pooled output words must occupy
disjoint storage binding windows: offsets 0 and 4 are rejected; offsets 0 and 256 are accepted.
The pooled singleton oracle poisons both words with 123 and requires <code>[1,3]</code>, retaining padding.
Output selection and compile-time options are captured at construction; later caller mutation
does not change lowering.</p>
<p>Point horizon <code>samples</code> counts evaluated lattice samples, separately for each ray. Declaring
<code>minimumDistance=maximumDistance=1</code> gives the singleton lattice <code>{1}</code>; an interior eye has exactly
one evaluated sample in each cardinal direction in both march and pyramid traversals. Ground 10
and eye height 2 give tangent -2 at that sample without curvature. On a rectangular 3-by-4 grid,
flow-fraction lengths are <code>[3,5,4,5,3,5,4,5]</code> in the east-first clockwise direction order.</p>
<h2 id="secondary-values-and-operation-forms">Secondary values and operation forms</h2>
<p>The scalar oracle specs use these independently derived fixtures:</p>
<ul>
<li>A radius-one ring of <code>z=-(x²+y²)</code> has four differences of one and four of two; gain two and
z factor three give curvature nine. Ring windows crossing the raster edge are invalid.</li>
<li>Eye <code>(0,1)</code>, wall <code>(5,2)</code>, target <code>(10,0)</code> give line-of-sight clearance -3 metres. Clearance
is a vertical margin at the target, not the slope difference alone.</li>
<li>The cumulative-view fixture has eyes at height 1, a wall of height 0.5 at column 6 and a target
at column 10. The wall rises 1/10 metre above the sight line, projecting to 1/6 metre at the
target. Each observer contributes one marginal count under a 0.5 metre tolerance and zero
visible counts there. The unobstructed target at column 2 has visibility code 1 in the
line-of-sight fixture and visible count 2 in the cumulative fixture, with optional outputs
present and absent for both march and pyramid traversals.</li>
<li>Relief color with tint disabled is elevation color multiplied by relief, packed in RGBA order;
the flat fixture gives linear RGB <code>[0.2,0.1,0.05]</code> with opaque alpha. Color, relief and hillshade
are tested separately as well as together.</li>
</ul>
<p>Operation fixtures compare named outputs directly with independent expectations in both forms.
The CPU operations execute the same fixture assertions in Node without a GPU. Coverage includes
parabola refinement and capacity-one peak counts; all five branching-flow recurrences; breach
depths, masks and complete paths; merge-tree birth/spill levels, ownership and stage curves;
catchment hypsometry and profile status; fill and drainage convergence/counts; peak prominence;
and the committed published-NOAA solar-position reference. These assertions do not obtain their
expected values by running the CPU twin. The texture-shade publication uses committed SciPy
convolution values with the same numeric budget as its buffer-reference test.</p>
<p>The breach fixture <code>[2,5,0]</code> with decrement 0.5 requires a cut of <code>5-1.5=3.5</code>.
A cut budget of four resolves it; a budget of three leaves elevations unchanged, publishes
no path (<code>pathLengths=0</code>, path cells are <code>0xffffffff</code>), <code>pitStatus=2</code> and <code>unresolvedCount=1</code>.
Solar-position fixtures include NOAA row 27 at night alongside daylight rows, including each
single-output selection. Azimuth must be finite and in <code>[0,360)</code> before circular comparison;
an otherwise equivalent angle plus 360 is outside the output contract.</p>`};export{e as default};