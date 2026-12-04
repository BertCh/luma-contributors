var e={slug:`api/gpu-spatial-analysis/urban-ecology-lenses`,title:`Urban morphology and landscape ecology computation lenses`,html:`<h1 id="urban-morphology-and-landscape-ecology-computation-lenses">Urban morphology and landscape ecology computation lenses</h1>
<p>These executable examples use explicitly synthetic planar geometry, categorical cells and population counts. Each lens runs the actual recipe on a caller-owned GPU command graph and captures its output and status views. They illustrate contracts; they are not observed city data or performance evidence.</p>
<h2 id="addstreetprofilesrecipe"><code>addStreetProfilesRecipe</code></h2>
<p>A street sample faces walls two and three units away, with building heights six and nine. The captured canyon width is five and the mean height/width ratio is 1.5; the validity mask records observation on both sides.</p>
<p>{/* lens:addStreetProfilesRecipe */}</p>
<p><a href="/luma-contributors/fn/street-profiles-recipe">View Street profiles (result)</a></p>
<p><a href="/luma-contributors/fn/street-profiles-recipe">View Street profiles (graph)</a></p>
<h2 id="addbuildingadjacencyrecipe"><code>addBuildingAdjacencyRecipe</code></h2>
<p>Two buildings share a wall of length two. Their axial orientations straddle the half-turn boundary and differ by 0.02π radians. The docs-sized fixture contains only this adjacent pair; their dissolved structure has exterior perimeter eight. The pair table, component labels, morphology and completeness evidence are all captured.</p>
<p>{/* lens:addBuildingAdjacencyRecipe */}</p>
<p><a href="/luma-contributors/fn/building-adjacency-recipe">View Building adjacency (result)</a></p>
<p><a href="/luma-contributors/fn/building-adjacency-recipe">View Building adjacency (graph)</a></p>
<h2 id="addsparseresistanceconnectivityrecipe"><code>addSparseResistanceConnectivityRecipe</code></h2>
<p>A 3 × 3 lattice of unit conductances with one weak diagonal chord carries unit current from one corner to the opposite corner. The sparse grounded-Laplacian Jacobi-PCG solve returns the potentials, the edge currents and the Circuitscape-style node currents (one at the source and the sink); the status and the independently recomputed true residual gate the effective resistance.</p>
<p>{/* lens:addSparseResistanceConnectivityRecipe */}</p>
<p><a href="/luma-contributors/lens/gpu-spatial-analysis.sparse-resistance-connectivity-recipe">View sparse resistance connectivity recipe (result)</a></p>
<p><a href="/luma-contributors/lens/gpu-spatial-analysis.sparse-resistance-connectivity-recipe">View sparse resistance connectivity recipe (graph)</a></p>
<h2 id="addrasterresistanceconnectivityrecipe"><code>addRasterResistanceConnectivityRecipe</code></h2>
<p>A 6 × 5 resistance raster has a no-data wall in its fourth column with a one-cell gap, and a high-resistance cell beside the gap. Eight-neighbour conductances <code>2 / (R(a) + R(b)) / edgeLength</code> are built on the GPU, and unit current flows from a cell on the west edge to a cell on the east edge: the whole current crosses the wall through the gap (its node current is one), and the wall cells have no potential.</p>
<p>Uniform mode uses the full affine for cardinal and diagonal distances, including rotation and
shear. For per-frame geographic or Web Mercator updates, call
<code>getRasterResistanceConnectivityParameterValues(grid, target, cellSizeMode)</code> with the recipe's
fixed mode: these two modes require an axis-aligned grid on every frame. Existing one- and
two-argument packer calls keep uniform shear support.</p>
<p>{/* lens:addRasterResistanceConnectivityRecipe */}</p>
<p><a href="/luma-contributors/lens/gpu-spatial-analysis.raster-resistance-connectivity-recipe">View raster resistance connectivity recipe (result)</a></p>
<p><a href="/luma-contributors/lens/gpu-spatial-analysis.raster-resistance-connectivity-recipe">View raster resistance connectivity recipe (graph)</a></p>
<h2 id="addisovistsrecipe"><code>addIsovistsRecipe</code></h2>
<p>Eight rays from the centre recover the square enclosure area and perimeter of sixteen. A second observer lies on the boundary and produces invalid measures, so the result also demonstrates the boundary mask.</p>
<p>{/* lens:addIsovistsRecipe */}</p>
<p><a href="/luma-contributors/fn/isovists-recipe">View Isovists (result)</a></p>
<p><a href="/luma-contributors/fn/isovists-recipe">View Isovists (graph)</a></p>
<h2 id="addvisibilitygraphrecipe"><code>addVisibilityGraphRecipe</code></h2>
<p>The <code>gpu-network</code> recipe of the same name supports budgeted exact CSR all-source metrics or deterministic sampled estimates via
metricsMode auto/exact. Auto samples when the exact command budget cannot fit; sampled maximum depth
is a lower bound. Approximation, overflow and convergence are separate statuses; explicit exact
rejects an insufficient budget.</p>
<p>Three collinear observers form a path graph. The middle observer has betweenness one. An edge capacity of one deliberately truncates the two-edge output; the status reports both the written and required counts while dense adjacency still supports the metrics.</p>
<p>This scenario uses the dense reference mode. In CSR mode this spatial recipe provides
adjacency and degree only; <a href="/luma-contributors/docs/api/gpu-network/visibility-graph">the gpu-network visibility recipe</a>
adds pivot betweenness, closeness and reached counts. As in the dense mode, an invalid viewpoint
(on or within tolerance of an obstacle, or non-finite) gets an empty CSR row and appears in no
other row; the rest of the graph is still published and <code>status.invalidCount</code> counts the invalid
viewpoints. An invalid <code>parameters</code> view invalidates every viewpoint, so the graph is empty.</p>
<p>{/* lens:addVisibilityGraphRecipe */}</p>
<p><a href="/luma-contributors/fn/visibility-graph-recipe">View Visibility graph (result)</a></p>
<p><a href="/luma-contributors/fn/visibility-graph-recipe">View Visibility graph (graph)</a></p>
<h2 id="addbuildingtessellationrecipe"><code>addBuildingTessellationRecipe</code></h2>
<p>The dispatcher selects reference mode explicitly with <code>mode: 'reference'</code>, local mode explicitly
with <code>mode: 'local'</code>, and otherwise selects local when <code>candidateRadius</code> is present. The named
<a href="#addbuildingtessellationreferencerecipe">reference</a> and <a href="#addlocalbuildingtessellationrecipe">local</a>
entries below expose the route-specific result types and evidence.</p>
<p>The existing <code>gpu-spatial-analysis.building-tessellation-recipe</code> scenario is registered under this
legacy name and calls <code>addBuildingTessellationReferenceRecipe</code> directly. It demonstrates the
reference route described below.</p>
<h2 id="addbuildingtessellationreferencerecipe"><code>addBuildingTessellationReferenceRecipe</code></h2>
<p>Eight boundary samples from two rectangular buildings are clipped to a rectangular enclosure and
dissolved by building. The complementary cells each have area twelve. This is reference-route
evidence: <code>outputs[i]</code> is a dissolved polygon with scalar <code>status.count</code>, <code>overflow</code>,
<code>candidateOverflow</code> and <code>requiredRingCount</code>. Recipe-level <code>status</code> contains the packed <code>sampling</code>
row and per-building <code>complete</code> view. Read both the per-output capacity/loss words and
<code>status.complete[i]</code> before consuming geometry.</p>
<p>For the four rectangular fragments per building, the scenario uses capacities of 64 intersections,
32 noded segments, 16 output vertices and four rings per dissolve. These are fixture capacities;
the route's limits are 64 buildings, 128 total samples and 32 total enclosure vertices per call.
See the <a href="/luma-contributors/docs/api/gpu-spatial-analysis/urban-morphology#addbuildingtessellationreferencerecipe">reference output and dissolve contract</a>.</p>
<p>{/* lens:addBuildingTessellationRecipe */}</p>
<p>{/* lens:addBuildingTessellationReferenceRecipe */}</p>
<p><a href="/luma-contributors/fn/building-tessellation-recipe">View Building tessellation (result)</a></p>
<p><a href="/luma-contributors/fn/building-tessellation-recipe">View Building tessellation (graph)</a></p>
<h2 id="addlocalbuildingtessellationrecipe"><code>addLocalBuildingTessellationRecipe</code></h2>
<p>The registered <code>gpu-spatial-analysis.local-building-tessellation-recipe</code> scenario calls the named
local entry. Four boundary samples from one square building partition a square enclosure of area
sixteen. It uses <code>candidateRadius: 16</code>, four own-sample and candidate slots, and sixteen vertices
per piece. These fixture settings exercise the union of sample cells, with no per-building dissolve.</p>
<p>Local output uses fixed <code>positions</code>, <code>cells</code> and <code>buildingStatus</code> slots. In general, a simple
nonconvex or holed enclosure is triangulated and each building owns a union of convex pieces.
Validity is per building; the scalar <code>count</code> counts usable buildings, not pieces. <code>overflow</code>
reports vertex capacity loss, while <code>candidateOverflow</code> reports sampling, search-capacity,
index-visit or radius-certification loss. A failed building's piece vertex counts are zero.
Follow the <a href="/luma-contributors/docs/api/gpu-spatial-analysis/urban-morphology#local-certification-and-loss-evidence">candidate-radius certificate, per-building validity and separate loss words</a>
before treating the output as complete. Local limits and the fixed row layout are in the
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/urban-morphology#addlocalbuildingtessellationrecipe">local route contract</a>.</p>
<p>{/* lens:addLocalBuildingTessellationRecipe */}</p>
<p><a href="/luma-contributors/lens/gpu-spatial-analysis.local-building-tessellation-recipe">View local building tessellation recipe (result)</a></p>
<p><a href="/luma-contributors/lens/gpu-spatial-analysis.local-building-tessellation-recipe">View local building tessellation recipe (graph)</a></p>
<h2 id="addlandscapemetricsrecipe"><code>addLandscapeMetricsRecipe</code></h2>
<p>Two 2×2 patches fill a 4×2 raster with two classes. Each class has area four, perimeter eight and aggregation one hundred percent. Class adjacency and the complete-domain landscape statistics are captured separately.</p>
<p>{/* lens:addLandscapeMetricsRecipe */}</p>
<p><a href="/luma-contributors/fn/landscape-metrics-recipe">View Landscape metrics (result)</a></p>
<p><a href="/luma-contributors/fn/landscape-metrics-recipe">View Landscape metrics (graph)</a></p>
<h2 id="addpatchproximityrecipe"><code>addPatchProximityRecipe</code></h2>
<p>Two two-cell patches are separated by one background cell. With edge depth 0.4 and search radius two, each has core area two, nearest boundary distance one and proximity two. Background remains excluded from the core mask.</p>
<p>{/* lens:addPatchProximityRecipe */}</p>
<p><a href="/luma-contributors/fn/patch-proximity-recipe">View Patch proximity (result)</a></p>
<p><a href="/luma-contributors/fn/patch-proximity-recipe">View Patch proximity (graph)</a></p>
<h2 id="addresistanceconnectivityrecipe"><code>addResistanceConnectivityRecipe</code></h2>
<p>A three-node network carries unit current between the first and last nodes. Potentials are one, one-half and zero; effective resistance is one. The status and independently recomputed current residual gate interpretation of the solver result.</p>
<p>{/* lens:addResistanceConnectivityRecipe */}</p>
<p><a href="/luma-contributors/fn/resistance-connectivity-recipe">View Resistance connectivity (result)</a></p>
<p><a href="/luma-contributors/fn/resistance-connectivity-recipe">View Resistance connectivity (graph)</a></p>
<h2 id="addsegregationdecompositionrecipe"><code>addSegregationDecompositionRecipe</code></h2>
<p>Four supplied population tables share the same two zones. Their dissimilarities are 0.8, 0.6, 0.4 and zero. The two-factor decomposition attributes −0.3 to composition and −0.5 to allocation, with zero reconstruction residual; no counterfactual is inferred by the recipe.</p>
<p>{/* lens:addSegregationDecompositionRecipe */}</p>
<p><a href="/luma-contributors/fn/segregation-decomposition-recipe">View Segregation decomposition (result)</a></p>
<p><a href="/luma-contributors/fn/segregation-decomposition-recipe">View Segregation decomposition (graph)</a></p>
<h2 id="addsegregationcounterfactualrecipe"><code>addSegregationCounterfactualRecipe</code></h2>
<p>Empirical-quantile population counterfactuals and Shapley components. This executes a synthetic fixture and preserves status independently from numerical output.</p>
<p>{/* lens:addSegregationCounterfactualRecipe */}</p>
<p><a href="/luma-contributors/fn/segregation-counterfactual-recipe">View Segregation counterfactual (result)</a></p>
<p><a href="/luma-contributors/fn/segregation-counterfactual-recipe">View Segregation counterfactual (graph)</a></p>
<h2 id="addpopulationsupportalignmentrecipe"><code>addPopulationSupportAlignmentRecipe</code></h2>
<p>The recipe reorders populations by explicit support ID. In <code>status.stages</code>, the <code>alignment</code> stage
reports <code>complete</code> and the <code>missing-targets</code>, <code>ambiguous-targets</code>, and <code>excluded-sources</code> stages
each report <code>invalidCount</code>.</p>
<p>{/* lens:addPopulationSupportAlignmentRecipe */}</p>
<p><a href="/luma-contributors/fn/population-support-alignment-recipe">View Population support alignment (result)</a></p>
<p><a href="/luma-contributors/fn/population-support-alignment-recipe">View Population support alignment (graph)</a></p>`};export{e as default};