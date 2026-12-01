# Area QGE: Geometry contributors, spatial joins, trajectories, and recipes

## What was read

I reviewed the working tree on disk. The census covers **607 TypeScript files, 200,818 lines, and 67 directories**. `S/` below means `modules/analysis/src/gpu-spatial-analysis/`, `C/` means `modules/analysis/src/analysis-core/`, and `T/` means `modules/analysis/test/gpu-spatial-analysis/`. File stems in the inventories omit `.ts`.

The **17-file primary reading set** comprised:

| Selection | Files |
|---|---|
| Four largest files declaring classes | `spatial-join/gpu-spatial-predicate-join`, `delaunay-tessellation/gpu-delaunay-tessellation`, `spatial-join/gpu-point-in-polygon-join`, `spatial-join/gpu-nearest-feature-join` |
| Four files at or within two lines of the 201-line median | `cell-aggregation/counted-cell-source`, `cell-indexing/h3-measures-wgsl`, `cell-topology/gpu-s2-cell-measures`, `polygon-overlay/overlay-planning` |
| Three files tied for newest addition | `spatial-join/spatial-predicate-route-plan`, `spatial-join/spatial-predicate-capacity-plan`, `geometry-refinement/refinement-construction-snapshot` |
| Three GPU operation and CPU twin pairs | The `gpu-` and `cpu-` files ending in `local-frame-projection-operation`, `healpix-point-to-cell-operation`, and `line-length-per-polygon-operation`. The last pair consists of internal factories. The line-density barrel exports its pure CPU function. |

I retrieved the full files in this set. For the four largest I traced constructors, every method, route selection, stage order, shader assembly, and publication. Their individual shader instructions received selective close reading. I also read the direct local-frame producer, the cell snapshot helper, and the shared snapshot implementation. I sampled the five class specs named under QGE-08, the files behind the clone matches, the ring assembler, triangulation shaders, hot-spot recipe, and installed graph declarations. The remaining source received the scripted census, without a claim of manual coverage.

I checked the contributor contract and walkthrough, the November 17 naming and Keep lists, the November 19 synthesis, decisions, conventions and relevant coherence reports, the luma.gl 10 optimal-use review, and applicable roadmap rows. Addition dates come from `git log --diff-filter=A --format='%ad %H' --date=short -- <scope paths>`. The first and last addition commits were `58dd86d85` on November 7 and `ad6721bf9` on November 21. `git ls-files --others --exclude-standard -- <scope paths>` returned no files. Addition date describes the file, including files subsequently edited in the working tree. No build, test, gate, or network request ran.

## Census

### Source distribution

Each entry is `directory files/physical-lines`. I recursively enumerated `.ts` files under the requested names and prefixes with `fs.readdirSync`, then summed `text.split('\n').length - Number(text.endsWith('\n'))` by directory. The last two entries are under `C/`.

```text
areal-interpolation 5/2522        bounds-filter 4/671               cell-aggregation 13/4490
cell-cover 6/2972                cell-indexing 27/4985             cell-set-outline 2/919
cell-table-compare 2/1033        cell-topology 28/7176             concave-hull 3/832
delaunay-tessellation 8/3916     dorling-cartogram 4/1038          dot-density 8/2040
geometry-edit 9/2747             geometry-measures 14/5544         geometry-predicates 6/1776
geometry-refinement 47/11792     geometry-topology 10/4374         geometry-validity 3/1226
global-coordinates 13/3433       grid-generators 3/1495            group-geometry 7/2161
healpix-cells 9/1524             hilbert-keys 3/638                label-point 4/1663
landscape-ecology 21/5792        line-clip 3/2429                  line-density 8/2287
line-merge 3/919                 line-segmentize 13/4029           line-simplification 9/2953
line-split 3/1225                linear-referencing 4/2345         lon-lat-polygons 4/1191
map-coloring 4/1037              minimum-bounds 4/1687             minimum-clearance 3/858
neighbor-search 9/3632           offset-expansion 2/234            outline-geometry 4/1500
pair-gather 2/948                polygon-buffer 2/1212             polygon-coverage-simplification 3/1980
polygon-coverage-topology 6/1804 polygon-overlay 10/2638           polygon-triangulation 8/943
recipes 31/13518                 rectangle-clip 3/1333             segment-intersection 8/1597
shape-descriptors 9/1958         spatial-join 49/21575             track-similarity 11/3541
trajectory-analysis 9/2108       trajectory-cleaning 11/2784       trajectory-encounters 6/2874
trajectory-estimation 7/1692     trajectory-home-range 8/1801      trajectory-interpolation 6/1854
trajectory-mobility 10/3037      trajectory-recursion 4/945        trajectory-restriction 7/2586
trajectory-staypoints 13/4682    trajectory-zones 3/2574           urban-morphology 20/6180
vertex-snap 2/436                zonal-statistics 4/2315
C/polygon-triangulation 9/5493   C/ring-assembly 14/3325
```

### Files, functions, and constructor validation

I used `ts.createSourceFile(file, text, ts.ScriptTarget.Latest, true)` and recursively visited `node.forEachChild`. Functions include methods, constructors, arrows, and nested callbacks with bodies. Spans are inclusive, from `getStart(sourceFile)` to `end`, excluding leading documentation. Percentiles use sorted index `floor((n−1) × p)`.

| Population, in lines | Count | Min | P25 | Median | P75 | P90 | P95 | P99 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Files | 607 | 6 | 80 | 201 | 480 | 833 | 1,021 | 1,470 | 2,466 |
| Function-like bodies | 3,468 | 1 | 2 | 11 | 41 | 120 | 199 | 508 | 1,422 |
| Constructors | 214 | 4 | 55 | 84 | 129 | 186 | 230 | 313 | 477 |
| Validator-call lines per constructor | 214 | 0 | 7 | 24 | 51 | 79 | 94 | 115 | 141 |

The last row takes the union of physical lines occupied by calls whose callee text matches `/^(validate|assert|require)[A-Z]/` in each constructor subtree. It finds **7,162 lines**, with **18 constructors** scoring zero. Delegated validation and inline `if (...) throw` are outside that count. A zero cannot establish missing validation.

The twenty longest functions follow. `nodes` denotes `getCommandNodes` only in this table.

| Lines | File and function | Lines | File and function |
|---:|---|---:|---|
| 1,422 | `C/ring-assembly/gpu-segment-ring-assembly:160` nodes | 719 | `line-split/gpu-line-split:446` nodes |
| 1,054 | `recipes/hot-spot-analysis-recipe:577` declareHotSpotAnalysisRecipe | 701 | `polygon-coverage-simplification/gpu-coverage-simplification:427` nodes |
| 1,052 | `spatial-join/gpu-spatial-predicate-join:1240` nodes | 697 | `line-clip/gpu-shared-paths:393` nodes |
| 1,009 | `polygon-overlay/gpu-polygon-overlay:281` nodes | 680 | `cell-topology/s2-covering-parallel:103` createS2CoveringParallelNodes |
| 966 | `neighbor-search/neighbor-search-nodes:56` getGPUNeighborSearchNodes | 680 | `dot-density/dot-density-sampling:405` getDotSamplingNodes |
| 931 | `geometry-topology/gpu-snap-rounded-noding:301` nodes | 671 | `areal-interpolation/gpu-areal-interpolation:648` nodes |
| 912 | `C/polygon-triangulation/polygon-triangulation-earcut-wgsl:11` getTriangulationWGSL | 670 | `cell-table-compare/gpu-cell-table-compare:329` nodes |
| 826 | `line-clip/gpu-line-clip-by-polygon:491` nodes | 648 | `trajectory-mobility/gpu-mobility-indicators:423` nodes |
| 800 | `spatial-join/nearest-nodes:671` getNearestNeighborNodes | 642 | `track-similarity/gpu-track-similarity:631` nodes |
| 746 | `spatial-join/gpu-point-in-polygon-join:769` nodes | 623 | `landscape-ecology/patch-proximity-boundary:117` addPatchProximityBoundaryRecipe |

<details>
<summary>All 259 functions over 150 lines, by file stem and declaration start line</summary>

```text
gpu-areal-interpolation@355,648 gpu-pycnophylactic@325 zone-anchor-nodes@26
cell-pyramid-planning@209,264 cell-table@301 cell-tiled-aggregation@24 gpu-cell-aggregation@346
cell-cover-kernels@439 cell-cover-scanline@379 gpu-cell-cover@322,560 s2-cell-cover@91
h3-boundary-wgsl@47 gpu-cell-set-outline@232,436 gpu-cell-table-compare@329
cpu-s2-polygon-covering-operation@74 gpu-cell-compaction@464,769 gpu-cell-grid-path@171,335,363
gpu-cell-topology@364,397 gpu-s2-cap-covering@359 s2-covering-parallel@103
gpu-concave-hull@456 packed-group-hull@15 delaunay-continuation@21
gpu-delaunay-tessellation@877,1125,1298,1504,1760 gpu-voronoi-diagram@278
gpu-dorling-cartogram@283 dot-density-sampling@405 gpu-random-points-on-line@178
gpu-geometry-cleanup@353 feature-measures-cooperative@112 geodesic-kernels@68
geometry-measures-kernels@432,976 gpu-geodesic-destination@221 gpu-geodesic-pairs@264
gpu-geometry-measures@313 gpu-geometry-predicates@240,559
cpu-convex-straight-skeleton-operation@100 cpu-offset-curve-components-operation@89
cpu-vector-straight-skeleton-operation@172 gpu-convex-straight-skeleton@154 gpu-line-loop-removal@130
gpu-maximum-inscribed-circle@168 gpu-normalize-geometry@323 gpu-normalize-polygons@87
gpu-offset-curve-components@207 gpu-precision-reduction@243 gpu-ratio-concave-hull@149
gpu-segment-snap@176,350 gpu-subdivide-polygons@134 gpu-vector-straight-skeleton@129
offset-component-assembly@34 segment-snap-candidates@43 gpu-line-noding@207 gpu-make-valid@278
gpu-polygonize@114,279 gpu-snap-rounded-noding@301 polygonize-dangle-pruning@24
gpu-geometry-validity@191,474 cpu-spherical-arc-overlay-operation@90 gpu-spherical-arc-overlay@218
gpu-spherical-convex-intersection@146 gpu-spherical-polygon-contains@231
gpu-spherical-polygon-overlay@192,422 gpu-grid-generator@483 gpu-shape-generator@316
gpu-group-convex-hull@428,1039 gpu-group-geometry@348 gpu-healpix-cell-aggregation@199
gpu-hilbert-keys@250 cpu-label-point-operation@127 gpu-label-point@314
gpu-population-support-alignment@187 landscape-metrics@95 landscape-patch-metrics@20
patch-proximity-boundary@117 patch-proximity@117 raster-resistance-connectivity@285
resistance-connectivity@65 segregation-counterfactual@70 segregation-decomposition@66
sparse-resistance-connectivity@131 sparse-resistance-solver@38 sparse-resistance-system@72
gpu-line-clip-by-polygon@198,491 gpu-shared-paths@205,393 cpu-line-length-per-polygon-operation@41
gpu-line-length-per-polygon@205,378 gpu-line-merge@259 gpu-line-chunk@231 gpu-line-smooth@253
line-segmentize-kernels@127,501 line-smooth-kernels@91 cpu-line-simplification-operation@219
empty-line-simplification@29 gpu-line-simplification@339 line-simplification-kernels@324
gpu-line-split@207,446 gpu-linear-referencing@366,561 linear-referencing-kernels@438,821
gpu-lon-lat-polygon-preparation@211 gpu-map-coloring@292 cpu-minimum-bounds-operation@238
gpu-minimum-bounds-operation@66 gpu-minimum-bounds@208,369 gpu-minimum-clearance@298
gpu-neighbor-search@354 neighbor-search-kernels@77 neighbor-search-nodes@56 gpu-offset-curve@531
gpu-pair-gather@163,525 gpu-buffer-surface@191,459,729 coverage-simplification-passes@265,502
gpu-coverage-simplification@266,427 gpu-coverage-dissolve@205,391 gpu-coverage-validity@308
gpu-polygon-overlay@281 constrained-delaunay-parallel@65 cell-flow-topology-recipe@80
change-of-support-recipe@259 cluster-and-outline-recipe@194 contiguity-order-correlogram-recipe@127
dasymetric-redistribution-recipe@99 drainage-network-recipe@61 fleet-dwell-recipe@314,680
hot-spot-analysis-recipe@577 period-comparison-recipe@192 points-in-polygons-choropleth-recipe@226
rate-cluster-map-recipe@318 recipe-utils@598 space-time-hot-spots-preflight@45,199
space-time-hot-spots-recipe@411 spatial-regression-recipe@427 stop-value-cube-recipe@120
straight-line-catchments-recipe@158 surface-preparation-recipe@52 gpu-segment-intersection@355
segment-table@32 gpu-shape-descriptors@384 shape-moment-tiles@84 cpu-feature-join@364
feature-join-operation@237 gpu-buffer-selection@422 gpu-nearest-feature-join@467,943,1106,1279
gpu-nearest-feature-weights@191,390 gpu-point-in-polygon-join@447,769
gpu-spatial-join-candidates@294 gpu-spatial-predicate-join@648,1240,2297 nearest-nodes@387,671,1095
nearest-wgsl@772 prepare-geometry-input@48 prepared-geometry-snapshot@37 spatial-join-candidates@57
spatial-join-passes@256,998 spatial-predicate-wgsl@88,445 spatial-relate-wgsl@285
cpu-track-similarity-operation@362 gpu-track-similarity-search@147,306 gpu-track-similarity@434,631
gpu-trajectory-metrics@243,420 gpu-trajectory-split@313 gpu-trajectory-thinning@271
gpu-trajectory-closest-approach@335 gpu-trajectory-encounters@379 cpu-trajectory-kalman-operation@231
gpu-trajectory-kalman@260 prepare-trajectory-observations@41 trajectory-kalman-full-covariance@42
gpu-utilization-volume-isopleths@187 trajectory-interpolation-kernels@643 cpu-mobility-indicators-operation@128
gpu-mobility-indicators@192,423 gpu-modal-split@256 gpu-trajectory-recursions@239
cpu-trajectory-restriction-operation@178 gpu-trajectory-restriction@176 trajectory-restriction-compaction@14
trajectory-restriction-kernels@100 trajectory-restriction-pair-merge-kernels@47
cpu-trajectory-locations-operation@78 cpu-trajectory-segments-operation@84
cpu-trajectory-staypoints-operation@84 gpu-trajectory-locations@282 gpu-trajectory-segments@180,412,608
gpu-trajectory-staypoints@408,664 gpu-zone-events@357,553 building-adjacency@76
building-tessellation-cells@15 building-tessellation-local@180 building-tessellation-sampling@23
building-tessellation@235 isovists@138 street-profiles@164 visibility-graph-csr@149,313
visibility-graph@153 gpu-vertex-snap@229 gpu-zonal-statistics@471,800
cpu-monotone-triangulation@59 cpu-polygon-triangulation-operation@656 polygon-triangulation-earcut-wgsl@11
polygon-triangulation-monotone-wgsl@1024 polygon-triangulation-monotone@225
gpu-segment-ring-assembly@160 ring-shell-index@27
```

</details>

### Shaders, assertions, and imports

- **WGSL versus host source.** Taking the union of lines in `TemplateExpression` or `NoSubstitutionTemplateLiteral` nodes whose source matches `/\bfn\s+|@compute/` gives **16,113 WGSL-marked lines and 184,705 remaining lines**. The remainder includes shader code. Direct template initializers of properties named `body`, `declarations`, or `source` add **15,777** otherwise uncounted lines. The predicate join alone scores zero by the requested marker and adds 179 by the property test. These are source-maintenance measures. Generated shader sizes require a different measurement.
- **Kernel sites.** `ts.isCallExpression(n) && n.expression.getText(sf) === 'createWGSLKernelNode'` finds **995** direct sites. In the **211 files declaring classes**, the histogram `sites → files` is `0→113, 1→25, 2→9, 3→9, 4→7, 5→9, 6→7, 7→5, 8→1, 9→2, 10→6, 11→4, 12→3, 13→2, 14→1, 16→4, 17→1, 18→1, 20→1, 32→1`. Operation wrappers, delegation, loops, and upstream primitives explain why static site count differs from runtime dispatch count.
- **Types and comments.** `ts.isAsExpression`, `ts.isTypeAssertionExpression`, and `ts.isNonNullExpression` give **1,458 `as` expressions, zero angle-bracket assertions, and 349 non-null assertions**. Of the `as` expressions, 1,067 target `const`, seven target `never`, and 15 wrap an inner `as unknown`. Raw scans with `/@internal\b/g` and `/\blegacy\b/gi` give **885** and **38**. The lead’s `!.` tally and the AST non-null tally measure different syntax.
- **Exports with no observed importer.** Of **2,520** directly exported, named declarations in scope, **625** had no resolved named import outside their defining file. Including statically named namespace property accesses lowers that to **620**. The script walked `rg --files` under `modules examples website scripts test` for TS/TSX/MTS/CTS and JS/JSX/MJS/CJS, excluding `dist`, `node_modules`, `.git` and `.typecheck`: **13,510 files**. It indexed exported declarations, followed relative and analysis-package imports through local named and star re-exports, and attributed imports to defining files. For namespace imports it additionally matched `ns.name` and `ns['name']`. Computed access, external consumers, declarations reached through other types, and documentation can all give a name value. In particular, `GPUArealInterpolationOutput` belongs on this list without thereby becoming a deletion candidate.

## Assessment

The public contributor form works. A caller can identify the inputs, supply the outputs, and place a geometry operation in a graph. The code is strongest where the implementation has the same clarity about its own inputs and outputs. The polygon overlay planner accepts dimensions and returns a frozen allocation plan. The S2 measures contributor separates chunk topology, device limits, arithmetic selection, and a small row calculation.

The main maintenance cost is **keeping construction, graph declaration, and shader publication in agreement**. A single feature can occur as a property in a snapshot list, a validation branch, a scratch-size expression, a binding name, and a generated assignment. Each occurrence can look reasonable in isolation. A second maintainer has to reconstruct which occurrences form one contract.

I would start with one end-to-end change in the predicate join. Give each scalar publication its typed destination and expression, then use the same grouping for validation and dispatch. This is small enough to verify against existing tests and addresses a concrete maintenance risk. It also sets a better precedent for the larger joins than a file-length limit or a new framework.

## Findings

### QGE-01 A predicate-join status field has several independent definitions

- **Dimension** — Implementation. **Weight** — STRUCTURAL. **Who pays** — Contributor author and maintainer.
- **Evidence** — `S/spatial-join/gpu-spatial-predicate-join.ts:1127` returns `[string, GraphDataView<'uint32'> | undefined][]`. At line 1044 the constructor partitions selected scalar destinations six at a time for alias validation. At line 2134 publication repeats the grouping. At line 2150 a `Record<string, string>` independently maps names to WGSL expressions. The writer builds `${scalarExpressions[name]}`. The hardware reason for six is explicit at line 2130: two inputs occupy the other storage bindings.
- **Why it matters** — Adding a diagnostic can typecheck with a destination and no matching expression. A mistake can also change which outputs the constructor regards as simultaneously writable. Both problems appear several hundred lines from the edit that introduced the field.
- **Proposal** — Start with a private, literal-keyed publication table carrying the name and expression. Resolve the destinations once, including graph-owned fallback slots, and hand the grouped plan to both alias validation and node construction. Preserve the existing empty-group dispatch, node IDs, ordering, and eight-binding ceiling. **M**, nonbreaking. Only the join and its structural specs need attention. Estimated net deletion **15–35 lines**, chiefly duplicate key lists and grouping logic.
- **Known** — **NEW**. `STD-04` covers public status vocabulary. This concerns agreement between the two internal interpreters of a status layout.

### QGE-02 The four largest classes need different decompositions

- **Dimension** — Implementation. **Weight** — STRUCTURAL. **Who pays** — Maintainer.
- **Evidence and proposal** — File size, marked WGSL lines, and direct kernel sites below use the census scripts above. Stage anchors are in the named files.

| Class | Lines / marked WGSL / kernel sites | Smallest useful decomposition |
|---|---:|---|
| `GPUSpatialPredicateJoin` | 2,466 / 0 / 18 | Keep the route planner. Extract one candidate-page declaration from the loop at `:1581`, with explicit page bounds, scratch, and running totals. Exact classification starts at `:1768`, stable compaction at `:2037`, and CSR publication at `:2195`. Keep global totals outside the page helper. |
| `GPUDelaunayTessellation` | 2,304 / 441 / 32 | Keep the scheduling methods. Site classification, grouped classification, insertion/flip, and output already start at `:1125`, `:1298`, `:1504`, and `:1760`. Move the adaptive incircle and symbolic-super-vertex sources at `:153` and `:421` into private shader modules together with their integer-width proofs. Preserve the step order and its node estimate at `:110`. |
| `GPUPointInPolygonJoin` | 1,699 / 107 / 4 | Extract device scratch preflight from `:785` through the slab-entry checks at `:939`. Return the checked slab capacity to the builder. Then isolate the paged probe/classification beginning at `:1155`. Keep the slabbed and ordinary edge walks independently readable, with the same half-open ownership fixtures. |
| `GPUNearestFeatureJoin` | 1,635 / 3 / 5 | Keep the public class and the different algorithms. Give neighbors, single-nearest traversal, and candidate reduction explicit internal plan shapes. At `:1003` traversal preflight supplies `views.overflow` as placeholder neighbor IDs and counts. At `:1120` the real traversal has distinct scratch views. Separate numeric scratch admission from checking actual writable views. |

- **Why it matters** — Tightening an output validation in `nearest-nodes.ts:387` asks a future author to know which call supplied real outputs. Adjusting page scratch in the other joins asks them to distinguish page-local counts from accumulated counts. These are identifiable boundaries with different lifetimes.
- **Cost and migration** — **M per class**, nonbreaking if node identities and graph mutations stay in order. Existing structural specs observe these details, including `T/delaunay-tessellation/gpu-delaunay-tessellation.node.spec.ts:57` and `T/spatial-join/spatial-join-edge-slabs.node.spec.ts:304`. **Zero net lines assumed** for moving coherent code. Delete repeated plan reconstruction where demonstrated. No consumer migration.
- **Known** — **NEW**. Earlier geometry and scale findings established the importance of bounded routes. The four proposed cuts concern how those routes can be changed safely.

### QGE-03 The largest sibling copies are in provenance, preflight, and dispatch

- **Dimension** — Code quality. **Weight** — SIGNIFICANT. **Who pays** — Contributor author.
- **Evidence** — I indexed exact windows of eight trimmed, nonblank lines after dropping comment-only lines and lines starting with `import ` or `export {`/`export type {`. I required 150 characters per window, excluded windows with more than 50 occurrences, and counted unique covered lines on each side. Import continuations and punctuation can contribute. Ranked by the smaller coverage, the five biggest pairs were:

| Sibling files | Matched lines | Shared core worth extracting |
|---|---:|---|
| `gpu-line-clip-by-polygon` / `gpu-line-split` | 222 / 230 | Piece-output validation, feature-offset reconstruction and provenance publication. Compare `:358/:324` and `:1263/:1108`. Keep intersection and split decisions local. |
| `gpu-line-noding` / `gpu-snap-rounded-noding` | 160 / 161 | Noded-edge provenance fields, validation and final output bindings. Compare `:175/:269` and `:347/:1013`. Snapping has its own work and bounds. |
| `gpu-spherical-convex-contains` / `gpu-spherical-polygon-contains` | 118 / 118 | Chunk binding and encoding tail at `:318/:556`. Some coverage comes from public generics; leave those readable at each API. |
| `gpu-geodesic-destination` / `gpu-geodesic-pairs` | 107 / 107 | The chunk workload, shader layout, bindings and dispatch tail at `:380/:454` and `:403/:477`. Retain the different geodesic calculations. |
| `gpu-cell-topology` / `gpu-h3-cell-identities` | 101 / 101 | Fixed-stride chunk addressing at `:558/:202` and encoding at `:629/:255`. Check compatibility with the existing `cell-aggregation/cell-row-kernel.ts:67`, especially recording and invocation stride. |

- **Why it matters** — A new source-identity column for clipped pieces also has to survive splitting. A change to subview offsets in one geodesic encoder needs to reach its sibling even though their scientific formulas differ. Searching for duplicate algorithm names misses both cases.
- **Proposal** — Start with clip/split, then noding. For the other three, compare published graph facilities and the existing family adapter before extracting anything. Estimated net deletions in table order are **80–130, 55–90, 20–40, 35–60, and 25–50 lines**. These are unverified engineering estimates, deliberately below measured overlap. **M** per pair, nonbreaking; migrate internal imports and retain each producer’s graph identity and recording behavior.
- **Known** — **KNOWN(DUP-01)** for the broad consolidation project. The ranked pairs and their exact matching regions are new evidence. The luma.gl 10 review, area 07, also identified the cell-row adapter as a local consolidation point.

### QGE-04 A snapshot can claim a field that it did not capture

- **Dimension** — Interface design. **Weight** — STRUCTURAL. **Who pays** — Contributor author and caller.
- **Evidence** — `C/kernels/construction-snapshot.ts:8` accepts a selected `readonly (keyof Props)[]` and returns `Props`. `S/cell-indexing/cell-construction-snapshot.ts:11` accepts nested lists of arbitrary strings and also returns `Props`. In `S/geometry-refinement/refinement-construction-snapshot.ts:106`, a single helper selects circle, CPU circle, convex skeleton, vector skeleton, or hull fields, casts their names to keys of the caller, and special-cases hull status. The AST counted **413 direct `snapshotConstructionFields` calls across 121 scoped files**. It found a `snapshot…(` spelling in **144 of 214** constructor texts.
- **Why it matters** — Adding an option to a props type can leave its snapshot unchanged while downstream access still typechecks. Conversely, copying every property would invoke unrelated getters. The existing shared helper deliberately preserves the difference between absent and explicitly undefined fields and reads a supplied getter once. That behavior is worth keeping.
- **Proposal** — Introduce a private typed field selection returning `Readonly<Pick<Props, Keys>>`. Pilot it on the cell helper, with typed nested output keys, and on one refinement operation. Put refinement field lists beside their respective props. Reuse the core spatial-context capture directly after checking the getter cases: the refinement wrapper at `:11` explicitly captures the context and frame fields the core helper already captures at `C/kernels/construction-snapshot.ts:26`. **M** for the pilot; an immediate signature change at every site would be **L**. Internal source migration only. Estimated **25–40 lines** removable from the redundant context capture.
- **Known** — **KNOWN(FRM-04)** for mutable operation closures. The false return-type guarantee and the multi-operation switch are additional evidence about why that failure class persists.

### QGE-05 Geometry kind information is lost at a locally owned adapter

- **Dimension** — Interface design. **Weight** — SIGNIFICANT. **Who pays** — Contributor author.
- **Evidence** — `S/spatial-join/point-join-operation-utils.ts:96` builds a geometry with `Object.fromEntries`, checks lengths, and asserts `GPUSpatialJoinGeometry`. The CPU counterpart at `:124` follows the same pattern. The caller has already established the kinds at `S/line-density/gpu-line-length-per-polygon-operation.ts:49`, but the polygon argument at `:120` becomes `as never`. Point-in-polygon does this for both operands at `S/spatial-join/gpu-point-in-polygon-join-operation.ts:154`. The installed `gpu-cpu-operation.d.ts:24` genuinely takes a string-keyed output dictionary. The local view getter already supports checking an expected format at `C/operations/gpu-contributor-operation.ts:91`.
- **Why it matters** — A new line or polygon hierarchy field can disappear in resolution while the constructor call still compiles. `as never` removes the most informative check at the exact point where typed geometry resumes.
- **Proposal** — Resolve each discriminant into its concrete geometry port, using the existing getter with the expected format. Narrow or overload the resolver at the point where `kind` is known. Keep the dynamic graph value name at the outer boundary. **S–M**, nonbreaking for public callers. Migrate the join, buffer-selection, choropleth, and line-length adapters. The return is fewer unchecked assertions; **zero net line saving assumed**.
- **Known** — **NEW** site and remedy. The November 20 narrowing decisions support this direction.

### QGE-06 Packed parameter words and generated shader names need local owners

- **Dimension** — Implementation. **Weight** — SIGNIFICANT. **Who pays** — Maintainer.
- **Evidence** — The affine packer documents its twelve words at `S/geometry-edit/gpu-affine-transform.ts:73` and writes them positionally at `:118`. The ordinary shader reads translations at words 4/5 and origins at 6/7 in `geometry-edit-kernels.ts:307`; the chunk shader repeats those positions in `gpu-affine-transform-chunks.ts:94`. Elsewhere, `spatial-join/spatial-predicate-wgsl.ts:29` explicitly documents that helpers ending in `DistanceSq` return central angles in radians on the geographic route. Its distance-limit generator returns an angle at `:871`.
- **Why it matters** — Changing a host layout requires finding every shader reader, including a reader that uses different vector syntax. Applying an ordinary squared-distance identity to the geographic comparison would be dimensionally incorrect. A maintainer should be able to tell the unit from the implementation they are editing.
- **Proposal** — Give the affine family one private layout and a shared WGSL read fragment used in both routes. Keep the public packer and word order. Use names such as `centralAngle` and `angularLimit` within the geographic generator. Keep externally recorded kernel names where applicable. **S–M**, public API nonbreaking; migrate local source-string assertions if they inspect private function names. Estimated **5–20 lines** removed.
- **Known** — **NEW** for these host/shader ownership and unit-name problems. `STD-05` concerns which parameters can vary at runtime.

A separate shader clone measurement helps set the priority. I extracted balanced-brace `fn` bodies from template source, stripped comments and whitespace, keyed by hash, and deduplicated nested-template observations by file and source position. **1,391 function sites** yielded **51 identical-body clusters across files, covering 161 sites**. The largest were coordinate loads (`pointAt`, 27 occurrences in 23 files), a finite-bit test (nine in nine), and a vertex load (nine in five). Each body occupies one line. A more substantial copy is the 14-line search at `S/line-segmentize/line-segmentize-kernels.ts:31` and `S/outline-geometry/gpu-outline-geometry.ts:611`.

For whole inline bodies, I compared sets of five-token windows for literal `body` arguments to direct `createWGSLKernelNode` calls, requiring at least 50 tokens. Of **677 eligible bodies**, **three cross-file pairs** reached Jaccard similarity 0.80: clip/split feature offsets at `:1302/:1147` (1.00), trajectory split/thinning gather at `:588/:487` (0.827), and coverage simplification/dissolve edge keys at `:595/:622` (0.800). This misses indirectly assembled kernels. It supports sharing the piece-offset implementation before collecting one-line coordinate readers into another library.

### QGE-07 Operation forms share graph declarations unevenly; CPU algorithms earn their space

- **Dimension** — Implementation. **Weight** — SIGNIFICANT. **Who pays** — Contributor author.
- **Evidence** — Inclusive AST spans give the following breakdown. “Port declaration” counts just the GPU `inputs` and `outputs` properties. “Factory” counts `createContributor`. Some factory lines perform real row validation, so the sum is an upper bound on mechanically generated wiring.

| Pair | GPU constructor or adapter | Port declaration + factory | CPU pure function | CPU constructor or adapter |
|---|---:|---:|---:|---:|
| Local-frame projection | 30 | 13 + 11 | 41 | 41 |
| HEALPix point-to-cell | 51 | 7 + 19 | 67 | 45 |
| Line length per polygon | 91 | 20 + 20 | 151 | 32 |

- **Why it matters** — Local-frame CPU projection calls the frame’s binary64 projection and avoids GPU polynomial approximation. HEALPix uses `BigInt` for the pixel key. Line length clips independently in float64 and explains why it retains actual crossing coordinates at `S/line-density/cpu-line-length-per-polygon-operation.ts:102`. These implementations give a reviewer an independent way to reason about the result. The six-line `Object.values(operation.outputs).map(...)` conversion copied at local-frame CPU `:112` and HEALPix CPU `:134` provides no such independence. Core constructs those descriptors at `C/operations/gpu-contributor-operation.ts:261`. HEALPix also snapshots its fields, constructs the GPU adapter that snapshots them, then repeats order, row-count, and context checks at CPU `:122`.
- **Proposal** — Start with one internal conversion from validated operation outputs to CPU output declarations. Reuse one captured HEALPix configuration for both adapters. Keep empty-batch behavior, format checks, CPU numeric choices, and CPU-only input validation explicit. **S** for conversion, **M** for shared capture. Nonbreaking; migrate these adapters and the geodesic-pairs copy at `S/geometry-measures/cpu-geodesic-pairs-operation.ts:435`. Estimated **15–30 lines** removed in the measured examples.
- **Known** — **KNOWN(c09-forms-parity)**. The measured split identifies what can sensibly be generated and what should remain independently implemented.

### QGE-08 The specs explain execution better than they explain the import path

- **Dimension** — Information architecture. **Weight** — LOCAL. **Who pays** — Caller and contributor author.
- **Evidence** — I inspected the imports, fixture construction, graph addition, and assertions in these five specs. **Zero of five** import the class from the public package specifier. Four use the family source index and shared contributor test utilities. Local-frame projection imports its defining module and builds the small graph directly.

| Spec under `T/` | What a reader can learn |
|---|---|
| `spatial-join/gpu-spatial-predicate-join.spec.ts:130` | `runJoin` builds a real graph. The nearby one-point/two-polygon case at `:58` distinguishes candidate loss from final pair overflow. |
| `spatial-join/gpu-point-in-polygon-join.spec.ts:63` | The domain fixture shows the required ports. The cases at `:508` and `:554` show reuse across encodings and the global cutoff across pages. |
| `spatial-join/gpu-nearest-feature-join.spec.ts:72` | A local fixture uses shared buffer helpers. The parameter buffer at `:106` demonstrates the radius update path. |
| `delaunay-tessellation/gpu-delaunay-tessellation.spec.ts:32` | `runDelaunay` shows construction at `:56`. The hull assertion at `:266` gives the reader an independent combinatorial check. |
| `geometry-measures/gpu-local-frame-projection.spec.ts:9` | The most portable short example: frame, graph, projection, and expected coordinates referenced to a binary64 oracle. |

- **Why it matters** — Someone copying the local-frame example gets the right execution sequence and a source-tree import their packed consumer cannot use. Conversely, a maintainer investigating join boundaries benefits from the local fixtures and independent domain oracles.
- **Proposal** — Put the short public-import version of the local-frame call in the existing consumer-facing example or packed-consumer coverage. Let source-level specs continue to exercise working-tree code directly. **S**, nonbreaking, no runtime migration or meaningful line saving.
- **Known** — **KNOWN(c13-first-run)**. The five-spec comparison identifies a copyable example and explains which parts of the test rig are actually shared.

## Keep

**House style as practised.** Copy `S/cell-topology/gpu-s2-cell-measures.ts` when authoring a chunked contributor. The file moves from imports, a justified component-count limit and documented status values, through typed props and units, to the class. The constructor captures props at `:75`, plans chunk topology at `:86`, checks formats, capacities and aliasing, and records a command estimate. `getCommandNodes` checks device limits at `:140`, selects the published precision module, and passes explicit bindings and a short row calculation to a domain helper at `:160`. A packer belongs in this sequence when the operation has per-frame numeric settings. The AST found 44 `getGPU…ParameterValues` function declarations in scope. Cell precision here is a compile-time choice.

The two most different producers are both legitimate. `S/geometry-measures/gpu-local-frame-projection.ts:77` compiles a bounded projection plan and delegates execution and resource disposal to published `GPUProjection`. The predicate join owns paging, geometry classification, uncertainty, and several output forms. Giving both the same public `getCommandNodes` shape makes composition straightforward. Giving their implementations the same amount of scaffolding would obscure the short producer.

**Host work follows topology in the inspected constructors.** Point-in-polygon walks view and chunk descriptors at `:529` and `:542`. S2 walks chunk metadata at `:92`. Local-frame construction compiles over a declared domain and tolerance at `:81`; it does not read the resident position rows. Delaunay’s step loop is declaration work at `:1609`, bounded by the documented command estimate. I found no CPU scan of resident vertex values in the four large constructors. A scope-wide absence of indirect data-sized CPU work is **UNVERIFIED**.

**Five comments worth copying** give a reason a later editor can check:

| Location | Useful fragment |
|---|---|
| `gpu-delaunay-tessellation.ts:331` | “Aligned coordinates have at most 24 + 55 = 79 bits” explains the workspace width. |
| `gpu-nearest-feature-join.ts:1495` | “bound up to 10 storage buffers, above the default limit of 8” explains the separate filter pass. |
| `gpu-point-in-polygon-join.ts:1293` | “classify the point moved by (epsilon^2, epsilon) with epsilon infinitesimal” defines boundary ownership. |
| `cpu-line-length-per-polygon-operation.ts:102` | “two distinct cuts can have the same rounded global t” explains the coordinate representation. |
| `h3-measures-wgsl.ts:149` | “the differences of nearby unit vectors are exact in f32” explains where cancellation is avoided. |

**Five comments to tighten on the next edit** use history where the present behavior would be more informative: “retaining the legacy association” in `gpu-utilization-volume-isopleths-kernels.ts:79`; “legacy track-cursor rule” in `trajectory-restriction-compaction.ts:13`; “review finding FX-08” in `gpu-trajectory-outlier-flags.ts:107`; “before 2026-11-10 it listed rows” in `gpu-spatial-predicate-join.ts:440`; and “per-coordinate (legacy behavior)” in `gpu-canonical-geometry-equality.ts:33`. State the scan association, cursor advancement rule, outlier definition, unknown-row policy, or metric. Historical IDs remain useful in regression specs.

The November 20 renames examined here landed. `GPUNearestFeatureJoin` declares `neighborCount` at `:342` and rejects old `k` at `:492`. `GPUPairGather` requires `output.status.count` and rejects `output.rowCount` at `:203`. Mathematical *k* in prose follows the explicit NAM-13 exception. More consequential naming issues remain inside shaders, particularly the angular `DistanceSq` names. On the host, `ksa`, `ksb`, `ksd`, and `kse` at `gpu-affine-transform.ts:114` make a reviewer reconstruct the matrix product from the preceding comment.

**Newest against oldest.** The November 7 point-in-polygon file now contains explicit capture, paging, and preflight. The November 21 route and capacity files put independently testable arithmetic behind named interfaces. That is convergence. The same November 21 batch introduced the refinement snapshot switch and a 966-line neighbor-search function in a separate nodes file. Moving a method into a new file improved navigation there, while leaving the reader responsible for nearly the entire pipeline. Age alone is a poor guide to what to copy.

## Top five, in order

The deletion estimates are **UNVERIFIED**, overlap where noted, and assume preservation of existing results, graph ordering, diagnostics, and recording.

1. **Unify predicate scalar publication and validation** — **M**, estimated **15–35 lines** removed. It gives one owner to a concrete binding-limit invariant. Mechanically require exhaustive expression coverage for the literal publication keys.
2. **Restore the geometry discriminant at graph resolution** — **S–M**, approximately **zero net lines**. Flag new production `as never` casts at geometry-constructor arguments. The resolver and existing format-aware getter provide a specific replacement.
3. **Share clip/split piece output, then noding provenance** — **M per pair**, estimated **135–220 lines combined**. Report new cross-file copies of substantial host blocks for review. Whitelist independently implemented numerical oracles.
4. **Make a selected snapshot type describe the selected fields** — **M** for a family pilot, estimated **25–40 lines** removed in the context wrapper. Typecheck nested field names and flag deferred factories that close over the original mutable constructor argument.
5. **Separate route preflight and page declaration in the large joins** — **M per class**, **zero net lines assumed**. Use existing node-order and binding-limit fixtures. A size report is appropriate for review; a hard length limit would give the 912-line Earcut shader string and a 1,052-line orchestration method the same diagnosis.

For recipes, apply the fifth change first to `S/recipes/hot-spot-analysis-recipe.ts:577`. The points route begins at `:690`, the common hot-spot stage at `:1401`, and permutation and color publication at `:1488` and `:1583`. Return the prepared values, mask, weights, and loss evidence from the source-specific stage. Keep the public `addPreparedRecipe` entry at `:574` so the established preparation semantics survive. **KNOWN(LR-10)** for preparation and rollback; the proposed extraction changes local readability, with no consumer migration or assumed deletion.

## Questions for the maintainer

1. Should recorded node IDs and ordering be treated as stable observations across private refactors? Existing specs assert both. An explicit answer would set the acceptance criteria for all four large-class changes.
2. Is the desired authoring example a small chunked producer or a multi-stage geometry operation? S2 measures already serves the first purpose. Predicate scalar publication would make a compact worked example of the second.
3. Should independent CPU implementations share only the captured graph contract, or also share numerical preprocessing? The three measured pairs support sharing the former. The projection and clipping examples show what the library gains by retaining independent arithmetic.

## Appendix: defects noticed in passing

- **KNOWN(FRM-04), new sites; source-confirmed closure, runtime consequence UNVERIFIED.** `S/geometry-measures/gpu-local-frame-projection-operation.ts:42` closes over the caller’s `props` for deferred contributor construction. `cpu-local-frame-projection-operation.ts:118` later reads that object’s format, row count, frame, bounds, and output names during execution. The bridge stores the factory at `C/operations/gpu-contributor-operation.ts:215`. Mutating the original props can therefore make deferred reads differ from the graph declaration. This is a focused candidate for the existing mutation-fixture pattern.