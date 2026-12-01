# Area SUR: The public surface of `@luma-contributors/analysis`

## What was read

I reviewed the working tree and the declarations already present in `modules/analysis/dist`. I read the package manifest, package README, root barrel, contributor-contract public-surface rules, and the November 20 decisions. I traced every manifest entry and every relative re-export reachable from it. The trace covered **12 entry points, 1,397 source files, 201 reachable `index.ts` files, and 245 files containing relative re-exports**. The last two figures differ because implementation files also forward declarations. I compared the names at every entry with its emitted `.d.ts`. All matched the supplied census. These are source and declaration checks, not release qualification.

I sampled the implementations behind the public names, the authoring walkthrough, the November 17 and 19 reviews, the c12 and c16 reports and convention register, the luma.gl 10 optimal-use review, and the relevant roadmap rows. I inspected the installed luma.gl declarations, public-surface tests, catalog assembly, recording registry and repository consumers. Outside analysis, I examined imports and selected usage sites only. I did not read every algorithm body, test or documentation page in full. No build, test, gate, package import, network request or file write was performed.

Paths beginning `S/` below are relative to `modules/analysis/src/`. Paths beginning `D/` are relative to `modules/analysis/dist/`.

## Census

### What a consumer can import

The lead’s `exports.json` contains **6,378 entry/name pairs, 6,263 distinct `(origin file, public name)` pairs, and 6,262 distinct spellings**. The distinction matters. The recording entry is duplicated at the root. Conversely, `addVisibilityGraphRecipe` names different functions at the spatial and network entries. Counting spellings loses that distinction.

| Entry | Names | Entry | Names |
|---|---:|---|---:|
| `.` | 97 | `./computation-record` | 97 |
| `./gpu-spatial-analysis` | 3,056 | `./gpu-spatial-analysis/ontology` | 210 |
| `./gpu-network` | 443 | `./gpu-terrain` | 424 |
| `./dataframe-analysis` | 448 | `./raster-analysis` | 680 |
| `./pointcloud-analysis` | 147 | `./splat-analysis` | 425 |
| `./geospatial-analysis` | 15 | `./analysis-core` | 336 |

By originating declaration, the census reports **798 classes, 1,136 functions, 2,776 types, 1,550 constants and three unresolved kinds**. The three names exist in the emitted public interface. “Unresolved” describes the source census’s handling of forwarding, not a failed import.

The reproducible core of these counts, with `E` the parsed lead JSON, is:

```js
const pairs = Object.values(E).flat();
const origins = [...new Map(pairs.map(x => [x.file + '#' + x.name, x])).values()];
const spellings = new Set(pairs.map(x => x.name));
const byKind = Object.groupBy(origins, x => x.kind);
```

For the barrel count I started at each `package.json#exports[*].import`, replaced `dist` and `.js` with `src` and `.ts`, and traversed `ts.isExportDeclaration` statements with relative module specifiers. A `Set` of resolved paths counted each file once. The same traversal counted **2,366 relative export declarations, of which 364 were stars**. For emitted names I followed stars in each manifest `types` target and collected named export clauses and directly exported declarations. This compared names and entry membership. Signature equivalence to a fresh build is **UNVERIFIED**.

### Who needs the names

The repository records declaration kinds and catalog roles. It does not record an intended audience for every export. The table gives an **inferred, mutually exclusive allocation** of the 6,263 origins. It is deliberately conservative about moving anything out of caller scope.

| First applicable classification | Origins | Meaning |
|---|---:|---|
| Wildcard exposure requiring a public-use decision | 81 | Constant, validator or WGSL helper admitted by a star at its defining file, with neither an outside-directory named import nor an identified downstream textual use |
| Sibling integration | 52 | Record, ontology or graph-support declaration whose only observed named public-entry importers were lenses or kepler production sources |
| Contributor authoring | 80 | Core construction validators, selected kernel and publication helpers, chunk or operation implementation services and associated types |
| Caller-facing named types | 2,724 | Remaining type declarations, including props, ports, results, settings, units and readback contracts |
| Caller-facing values | 3,326 | Remaining constructors, computations, recipes, packers, readers, constants and the three unresolved-kind entries |

**How to reproduce the allocation.** Start with `origins` above. Mark a leaf as star-admitted when a reachable barrel stars its defining file and no reachable export clause explicitly selects that name from that file. Intersect with the negative-use scan below and select constants or functions matching `^validate|WGSL`. Next select sibling-only public-entry imports under `computation-record/`, `gpu-spatial-analysis/ontology/` and `analysis-core/graph-support/`. For authoring, select core validators, WGSL node construction and recording, fill and publish helpers, and declarations in the `operations/{cpu-operation*,gpu-contributor-operation*}`, `kernels/{graph-chunk*,wgsl-kernel*}` and `graph-support/device-limits` implementations. Count the public lowering constant as caller-facing. Assign remaining types and values by census kind.

These are **review buckets**, not evidence that only a sibling could ever use a declaration, or that a TypeScript caller must annotate every inferred value. As a cross-check, I walked `TypeReferenceNode`s under publicly named declarations in the existing `.d.ts` files, skipping private and protected members. **2,701 public type spellings occurred as references in those declaration trees.** Deleting apparently unused type exports would make a substantial amount of the interface harder to name. A concrete sibling example is `guessGPUAnalysisMeasurementLevel` in `modules/kepler/src/profile/dataset-profile.ts:628`. A concrete authoring example is `createWGSLKernelNode` at `S/analysis-core/index.ts:7`. Neither belongs in the same removal queue as an unreferenced scratch allowance.

### Which names have no outside importer

I scanned the output of `rg --files -g '*.{ts,tsx,js,jsx,mjs,cjs,mts,cts,md,mdx}'`. For each public name I recorded named imports from analysis package paths and candidate relative imports, excluding the defining directory and its descendants. I separately searched identifier tokens throughout those files, including prose, tests, examples, website, scripts and sibling sources. A textual mention can be a comment or declaration. Its absence is stronger evidence than its presence.

Across **14,087 files**, **2,057 origins had no detected outside-directory named import**, and **987 had no outside-directory identifier occurrence at all**. The named-import measure can miss namespace access, computed lookup and unusual import syntax. The identifier measure catches literal namespace access and overcounts historical references. Computed names and external consumers are **UNVERIFIED**.

For a reproducible sample, I sorted by `file + '#' + name` and selected `index % 32 === 0`. Of **196 sampled origins**, **69 had no detected outside named import** and **32 had no outside identifier occurrence**. Examples from the stronger group include `GPUNetworkCoarseningSummary`, `GPUHotSpotDistanceBand`, `GPURegionRadius`, `GPUSpatialJoinOnAttribute`, `GPUSpatialWeightsSpaceTimeProps`, `GPULatticeWeightsSettings`, `GPUTrajectorySegmentsOutput`, `GPUProfilePeaksStatus`, `GPURasterEmbeddingCovarianceProps`, `GPURasterMetadataOptions`, `GPURasterHANTSProps` and `GPUSplatVoxelMergeSettings`. Several are precisely the names an external typed adapter would need. **Absence of an importer is a reason to inspect the signature, not a reason to withdraw the name.**

## Assessment

The family is a sound unit for importing analysis. A developer working with a splat depth raster can find the contributor, settings, output, port and live-parameter packer together. The compiled declarations preserve those names. The library also respects the boundary with luma.gl better than the shared `GPU` prefix initially suggests.

The design breaks down where the repository equates *available for reuse in source* with *supported for import from the package*. A contributor author can add a constant for another file in the same implementation and thereby add a public promise. A test can then make that promise harder to withdraw. The opposite mistake would be to remove thousands of names based on counts alone. Public props, packed layouts and readback types are necessary precisely because callers own the graph and its buffers.

The highest-value change is to make the **leaf public barrel an explicit decision about what an independent caller can do**. Keep family paths, keep coherent groups of types and functions, and keep internal reuse independent of that decision. Then give the package root a package-wide task and make the existing stability decision visible where callers select an import.

## Findings

### SUR-01 A local implementation export can become a package commitment without a public-use decision

- **Dimension** — API design
- **Weight** — STRUCTURAL
- **Who pays** — Contributor author, maintainer, caller
- **Evidence** — `S/gpu-spatial-analysis/index.ts:5` explains the deliberate rule that each subdirectory index is forwarded whole. `modules/analysis/test/analysis-core/analysis-layering.node.spec.ts:792` enforces preservation of the whole family surface. A more specific test at `modules/analysis/test/analysis-core/public-contract-exports.node.spec.ts:209` requires the literal `export *` spelling for a result leaf. Meanwhile `S/splat-analysis/operations/index.ts:5` stars `splat-camera`, which exports its construction validators at `splat-camera.ts:149` and `:165`. The provenance traversal found **1,234 origins admitted by a star at the defining file without an explicit selection from that file, including 377 splat origins**. Many are legitimate. The 81 in the census are the smaller review queue.
- **Why it matters** — Moving camera validation into a reusable function is an implementation change. Today, exporting that function for the next contributor in the directory can also make it available to installed applications. A subsequent refactor then looks like a package break, even though the documented way to validate a camera is to construct or call the operation that accepts it.
- **Proposal** — **M**, starting with splat. Keep whole-family aggregation where the lower barrel is explicitly public. Replace stars **from implementation leaves** with named selections at that boundary. Retain names needed to construct a contributor, allocate storage, interpret a result, or implement a documented extension. For names without such a use, remove the family export and keep the internal module export where needed. Replace source-spelling assertions with positive assertions for the supported names and negative assertions for representative internals. Preserving the initial name set is nonbreaking. Withdrawing reviewed names breaks public imports and requires updating membership tests, inventories and any consumers found during migration. It deletes public forwarding obligations without deleting implementations.
- **Known** — **NEW** as a package-wide admission rule. ENT-13 removed three particular shader generators. That decision was carried out. The splat family and the tests enforcing whole-leaf forwarding show how the same design problem can recur.

**Twenty examples of star admission.** Each of the following passed the wildcard-provenance test and had no outside-directory identifier occurrence in the scan. They illustrate different dispositions. A caller allocating an output can have a good reason to retain its segment width even when no repository importer names it.

| Source area | Names |
|---|---|
| Splat construction | `validateSplatRasterGrid`, `validateSplatCamera`, `validateSplatNeighborsPort` |
| Splat status and defaults | `GPU_SPLAT_CLUSTERING_STATUS_INVALID`, `GPU_SPLAT_CLUSTERING_STATUS_TRUNCATED`, `GPU_SPLAT_OVERLAP_STATUS_MASKED`, `GPU_SPLAT_OVERLAP_STATUS_TRUNCATED`, `GPU_SPLAT_SIMPLIFY_DEFAULT_ROWS_PER_GROUP` |
| Point-cloud implementation | `validatePointCloudGridParameters`, `GPU_POINT_CLOUD_NORMAL_SCALE_INDEX_NODE_ALLOWANCE`, `POINT_CLOUD_MAXIMUM_COVARIANCE_FIT_LENGTHS` |
| Fitting implementation | `GPU_FITTING_GRADIENT_TILE_ROWS`, `GPU_FITTING_MINIBATCH_ORDER_SORT_NODE_ALLOWANCE`, `GPU_FITTING_MAXIMUM_FOURIER_PHASE` |
| Raster output and fitting | `GPU_RASTER_COLD_MONITOR_COEFFICIENT_COLUMN_COUNT`, `GPU_RASTER_COLD_MONITOR_SEGMENT_WORD_COUNT`, `MAXIMUM_HANTS_REJECTION_PASS_COUNT` |
| Core device budgeting | `ANALYSIS_DEFAULT_STORAGE_BUFFERS_PER_SHADER_STAGE`, `ANALYSIS_DEFAULT_COMPUTE_WORKGROUP_STORAGE_SIZE`, `GRAPH_CHUNK_GROUP_MAXIMUM_STORAGE_BINDING_COUNT` |

For example, the cold-monitor constructor actually uses both widths to reject undersized caller outputs at `S/raster-analysis/raster-time-series/gpu-raster-cold-monitor.ts:299`. The case for exposing those widths is materially different from the case for exposing an internal sort-node allowance.

### SUR-02 The root names the recording subsystem instead of answering a package-wide question

- **Dimension** — Information architecture
- **Weight** — STRUCTURAL
- **Who pays** — Caller, downstream package
- **Evidence** — `S/index.ts:5` contains `export * from './computation-record/index'`. The two entry/name sets are identical. The README now accurately describes the alias at `modules/analysis/README.md:39`. Its first CPU computation imports from dataframe at `docs/api/operation-forms-and-cpu-twins.md:118`, and its GPU computation imports from spatial at `:349`. The repository import scan found no named root import of an actual recording export. Bare-root import strings in `modules/analysis/test/analysis-core/release-build.node.spec.ts:477` and the build-input fixture use synthetic package exports.
- **Why it matters** — A developer starting with the package name receives recording, capture and provenance completions. Someone who knows they need recording already has an accurately named subpath. Someone who knows their question but does not know the owning family gets no help from the root.
- **Proposal** — **M, breaking.** Give the root the existing `searchGPUAnalysisTasks` function and its named result contract. It already returns a qualified package and export name, and distinguishes analysis-owned tasks from upstream ones at `S/gpu-spatial-analysis/ontology/all-entry-points/analysis-operator-catalog.ts:283`. Keep recording at `./computation-record` and detailed inspection at the dedicated ontology entry. Move task-search imports, the catalog guide at `docs/api/analysis-catalog.md:416`, and its import-location tests together. Update the root-heading ownership assumption at `modules/analysis/test/gpu-spatial-analysis/ontology/catalog-reference-targets.node.spec.ts:215`. This removes the entire duplicate recording surface and gives the root a useful operation without choosing a favored algorithm.
- **Known** — **KNOWN(ENT-09)** for the root alias and earlier documentation omission. The README fix landed and the alias grew from the earlier 92 names to 97. Reassigning the root to the existing qualified task search is the new proposal.

### SUR-03 Public limits, packed layouts and runtime settings need different owners

- **Dimension** — Interface design
- **Weight** — STRUCTURAL
- **Who pays** — Caller, contributor author
- **Evidence** — The lead’s **1,544** is correct for distinct uppercase constants **excluding** the five WGSL-named constants. The inclusive figure is **1,549**. There are **247** distinct `getGPU…ParameterValues` functions. I counted with `origins.filter(x => x.kind === 'const' && /^[A-Z0-9_]+$/.test(x.name))` and `/^getGPU.*ParameterValues$/`. Applying name tests in order gave five WGSL, 95 default, two threshold, 533 maximum/minimum/limit, 152 status/code/reason, 377 layout/count-like and 385 residual names. These are spelling buckets. For example, a status named `NO_THRESHOLD` falls into the threshold bucket.
- **Evidence in use** — `S/splat-analysis/operations/splat-limits.ts:10` defines a record stride; `:17` defines a compositing alpha ceiling; `:45` defines an image-axis limit with a binding-size qualification. `S/splat-analysis/operations/gpu-splat-depth.ts:75` packs mutable thresholds, and `docs/api/splat-analysis.md:394` tells the caller when the parameters view wins. These contracts answer different questions even though all appear as sibling completions. The splat manifest entry has **164 constants, 34 packers and 33 classes**, counted by kind and the packer expression above.
- **Why it matters** — A caller selecting a feasible image size needs a shape- and device-aware answer. A caller allocating a frame needs a stride. A caller replaying depth with a different opacity needs the packer. A single list of capitalized numbers gives no indication which ones are sufficient to make the decision.
- **Proposal** — **M** for a splat pilot. Keep the named packer next to the operation, as contributor-contract §5 requires. Give a packed public port a documented layout shared by writer, allocator and reader. Put hard route bounds and their qualifications in a **source-owned descriptor**, accessible as `Contributor.limits` where meaningful. Let the catalog consume that same data. Use the planner when shape or device changes the answer. `S/gpu-spatial-analysis/ontology/all-entry-points/operator-annotations.ts:15` currently repeats the splat image-axis value, and `:21` repeats the tile-edge value. Start by deleting those duplicate literals. This step is nonbreaking. Later removal of redundant public constants is breaking and must migrate allocation code, reference docs, catalog assertions and import fixtures.
- **Known** — **KNOWN(SCL-16)**. c16 proposed static limits and executable planning. It has been partly implemented: scanning class members in the reachable source found **six classes declaring static `limits` and 12 declaring static `getExecutionPlan`**, including function-valued static fields. `GPUNeighborSearch` provides both at `S/gpu-spatial-analysis/neighbor-search/gpu-neighbor-search.ts:335`. The new splat family supplies the strongest evidence for sharing the descriptor rather than adding another representation of each bound.

### SUR-04 `analysis-core` is an authoring contract, a data adapter and an algorithm family

- **Dimension** — API design
- **Weight** — STRUCTURAL
- **Who pays** — Contributor author, caller, downstream package
- **Evidence** — The barrel introduces sibling-package helpers at `S/analysis-core/index.ts:5`, the contributor contract at `:27`, and model-fitting kernels at `:80`. `S/analysis-core/graph-support/index.ts:5` exposes Arrow table preparation. `docs/api/analysis-core/fitting-kernels.md:111` directs an algorithm caller to the same entry for `GPUAdamStep`. The entry also supplies caller infrastructure such as `GPUParameterBuffer`, which the splat guide imports at `docs/api/splat-analysis.md:629`. The source directory has still more responsibilities, but consumers cannot infer public membership from the directory tree. Ring assembly, for example, is forwarded by the **spatial** entry at `S/gpu-spatial-analysis/index.ts:8`. `S/analysis-core/operations/index.ts:7` explicitly selects the bridge and row helpers.
- **Why it matters** — An author following the contributor contract needs validation, port and lowering rules. A model builder looking for an optimizer is choosing an algorithm. Adding a fitting contributor today enlarges the apparent authoring protocol, while an internal CPU implementation residing in core need not be public at all.
- **Proposal** — **M, breaking for moved fitting imports**. Preserve `./analysis-core` as the established home of authoring and common graph contracts. Give the documented fitting contributors a named `./fitting` entry with their settings, parameters, output contracts and relevant limits. Keep the agreed Arrow adapter exports available at core and group them separately in its reference. Migrate fitting docs, catalog package identities, kernel-audit inventory, tests and any named consumer imports in one change. Internal source files can stay where they are. This deletes the fitting wildcard section from the authoring interface and avoids turning a public-surface decision into a repository-wide file move.
- **Known** — **NEW** as an audience-based separation of public fitting operations. The earlier core review documented the mixture and the Arrow dependency. The presence of triangulation or routing under `analysis-core` alone is insufficient evidence to move or publish either.

### SUR-05 A network import reaches Arrow through an unrelated geometry implementation

- **Dimension** — Implementation
- **Weight** — SIGNIFICANT
- **Who pays** — Caller, maintainer
- **Evidence** — I followed static `import` and `export … from` edges in the existing emitted ESM, resolving relative files and installed package export conditions without executing modules. Arrow was reachable from **spatial, dataframe, network and analysis-core**. It was absent from the other eight entry closures in that traversal. The network path includes `S/gpu-network/network-accessibility/gpu-network-snapping.ts:41`, which imports one nearest-feature contributor from the whole join barrel. That barrel also exposes the predicate join, which imports from the weights barrel at `S/gpu-spatial-analysis/spatial-join/gpu-spatial-predicate-join.ts:51`. The latter exposes polygon-contiguity preparation, which imports Arrow values at `S/gpu-spatial-analysis/spatial-weights/prepare-polygon-contiguity-topology.ts:16`.
- **Why it matters** — A native ESM program interested in network snapping traverses unrelated polygon-preparation code. The first-party static closures contained **527 emitted modules for network**, compared with **48 for point cloud** and **22 for geospatial**. These are distinct paths reached, not bundle sizes, timings or measured memory. The installation requirement and the cost of evaluating an entry are separate decisions.
- **Proposal** — **S** to replace the demonstrated internal barrel imports with owning-leaf imports, **M** to inspect remaining paths and eliminate incidental reachability. Nonbreaking. Preserve the required Arrow peer and public adapters. Recheck the emitted network closure after each change before claiming it is Arrow-free. This removes dependency edges, not supported capabilities.
- **Known** — **KNOWN(ERG-04, ENT-12, LR-D2)**. Arrow is now correctly required and documented. The earlier recipe-specific fix has a regression fixture at `modules/analysis/test/gpu-spatial-analysis/recipes/recipe-builder-glue.node.spec.ts:1158`. Network snapping supplies a separate concrete path on the luma.gl 10 tree.

### SUR-06 Catalog stability is absent at the point where a caller selects a declaration

- **Dimension** — Interface design
- **Weight** — SIGNIFICANT
- **Who pays** — Caller, downstream package
- **Evidence** — `S/gpu-spatial-analysis/ontology/freeze-catalog.ts:13` fills omitted stability with `'experimental'`. The resolver applies it at `all-entry-points/resolve-operator-descriptor.ts:43`. The catalog test at `modules/analysis/test/gpu-spatial-analysis/ontology/catalog-stability.node.spec.ts:15` explicitly checks the public projections and the experimental value. Neither the manifest paths nor the `GPUSplatDepth` declaration at `D/splat-analysis/operations/gpu-splat-depth.d.ts:150` conveys this. I found no `@experimental`, `@alpha`, `@beta` or `@stable` declaration tags with `rg` over `modules/analysis/src`. The declaration-origin scan also found no such tags on directly matched public origins.
- **Why it matters** — A caller can distinguish a stable operator from an experimental one by querying the catalog. The same caller reviewing a proposed TypeScript import sees an ordinary class. For a helper without its own record, even the catalog lookup may be the wrong question.
- **Proposal** — **S**, nonbreaking, to state the current package-wide experimental default in the installed README and entry documentation. **M**, nonbreaking, to project the existing tier into published operator declaration documentation, first for classes and their operation forms. Derive related props and packer documentation from their owner. Keep package compatibility, operator evidence and catalog audit status distinct. This avoids a second manually maintained stability inventory and requires no import migrations.
- **Known** — **KNOWN(R19-22, decision 3)**. The catalog decision was carried out. The uncovered interface is editor completion and installed declaration inspection. Nothing here changes the admission rule or assigns any operator stable status.

## Keep

**Keep family imports and qualified identities.** The split is useful once the family is known. The spatial entry’s 3,056 names and geospatial’s 15 are uneven, but equal-sized namespaces would solve little. `S/geospatial-analysis/index.ts:5` groups datum transformation, point buffers and viewport helpers. Spatial covers many analytical methods. Its actual problem is finding the right owner and separating supported operations from implementation details. Retain the c12 decision on family paths, the dedicated ontology path from ENT-10, and `{package, exportName}` for catalog identity. The README’s manifest-to-guide table is particularly valuable where `raster-analysis` maps to `docs/api/gpu-raster`.

**Keep the `GPU` prefix.** Filtering distinct public classes gives **666 `GPU*` classes**, comprising **536 without an `Operation` suffix and 130 with it**. I intersected their names with the exported names obtained by walking the installed `.d.ts` files from each non-internal, non-wildcard manifest `types` entry of `@luma.gl/graph` and `@luma.gl/core`. There were **zero exact matches** across the **39 graph and 11 core entries** examined. `GPUHistogram` and `GPUGridIndex` belong to upstream at `node_modules/@luma.gl/graph/dist/gpu-core/index.d.ts:97` and `:102`. Analysis has `GPUSpatialJoinPrepared` and `GPUSpatialJoinCandidates`; neither package in this comparison exports a class named exactly `GPUSpatialJoin`. The genuine near-neighbors are names such as upstream `GPURasterStatistics` and local `GPURasterZonalStatistics`. In mixed code the prefix describes execution style, while the import identifies ownership. `GPUPointDensity` actually constructs the upstream `GPUHistogram` at `S/gpu-spatial-analysis/point-density/gpu-point-density.ts:1395`. A global class rename would disrupt callers without resolving an observed collision.

**Keep the internal-symbol boundary and distinguish named exports from visible members.** Counting `/@internal\b/g` in `rg --files modules/analysis/src -g '*.ts'` reproduced **2,838 occurrences**. By directory these were spatial 1,558, core 290, network 247, terrain 217, raster 210, dataframe 170, splat 134, point cloud 11 and recording one. Walking attached JSDoc with `ts.createSourceFile` found **2,834 tagged syntax nodes**, including 1,865 functions, 612 variable statements and 337 type aliases. From top-level tagged declarations in sorted file order I took every `floor(total / 40)`th declaration, stopping at 40. **Zero of 40** matched a public `(file, name)` origin. The complete direct-origin comparison also returned zero. Examples checked include `GPUCapacityPlanningOptions` at `S/analysis-core/contracts/capacity-planning.ts:12` and `getDefaultSpatialSort` at `S/gpu-spatial-analysis/spatial-join/spatial-join-passes.ts:223`.

The answer differs for a caller inspecting a public type. `slabs` and `packed` remain visible at `D/analysis-core/contracts/study-window.d.ts:32` and `:47`, and `createContributor` remains callable at `D/analysis-core/operations/gpu-contributor-operation.d.ts:115`. **KNOWN(ERG-09)**. These are the three documented exceptions in `scripts/contributor-contract-baseline.json:4`, including the reason for retaining the mixed-execution factory. They are not newly discovered checker escapes.

**Keep explicit packaging and private testing.** The root `types`, `main` and `module` targets agree with the root export conditions at `modules/analysis/package.json:15`. All manifest target files existed. The ordinary dependencies are `@math.gl/core` and `@math.gl/geospatial`, both `^5.0.5`. The required peers are the three luma.gl packages at `~10.0.0` and Arrow at `>=17.0.0`. The README distinguishes the tested target from the accepted ranges. The manifest excludes `dist/testing` at `:83`. Scanning literal production module specifiers in the **2,184 analysis, 1,031 lenses and 299 kepler `.ts` files**, using `rg --files modules/<package>/src -g '*.ts'`, found **no production import of analysis testing helpers outside that private directory**. No emitted public entry closure reached `dist/testing`.

**Keep `sideEffects: false` on the available evidence.** Across **2,158 first-party emitted ESM files** in the union of the entry closures, an AST scan found zero bare side-effect imports and zero direct top-level call statements with a registration-named callee. There *is* observable initialization: `S/analysis-core/kernels/wgsl-kernel-nodes.ts:783` initializes shared weak maps on `globalThis`. The recording functions use those registries, and the shared keys serve the cross-format design from ENT-03. I found no supported workflow in which merely importing an otherwise unused analysis file registers operators for a later lookup. A tree-shaken production bundle was **UNVERIFIED**. The earlier lenses registration finding should not be transferred to this package.

## Proposed target surface

| Canonical entry | What belongs there |
|---|---|
| `.` | Task search and its named result. Return the qualified owner and export name so the caller can select a family import. |
| `./computation-record` | Recorder, capture, description, schema and provenance contracts. |
| `./analysis-core` | Public contributor-authoring protocol, shared caller buffer and readback contracts, lowering, validation, and the established Arrow preparation adapters. Distinguish these audiences in the reference. |
| `./fitting` | Documented reusable fitting contributors and the types, parameters and constraints needed to use them. |
| `./gpu-spatial-analysis` | Spatial contributors, CPU and graph forms, recipes and caller-facing contracts. Use task groups in discovery and docs. Keep source subdirectories private unless a separately supported import has an identified caller. |
| `./gpu-network`, `./gpu-terrain` | Network and terrain operations, respectively, including their route selection, preparation and result interpretation. |
| `./dataframe-analysis`, `./raster-analysis` | Table and raster computations with their directly associated types, packers and readback contracts. |
| `./pointcloud-analysis`, `./splat-analysis` | Point-cloud and Gaussian-splat contributors, including documented interoperable scene, frame, grid and resident-output contracts. |
| `./geospatial-analysis` | Coordinate and geographic preprocessing, including datum grids and viewport helpers. |
| `./gpu-spatial-analysis/ontology` | Qualified catalog inspection, capabilities, descriptors and existing interpretation contracts. Keep the established dedicated import. |

**Admission rule.** A new public name must complete a named caller or author task: construct, configure, plan, compose, allocate, execute, interpret, inspect or implement a supported extension. Its proposal should identify the owning entry and show the line of consumer code that needs the name. Types used to describe a supported input or result qualify even when existing examples infer them. A shared binary layout qualifies when independent readers or writers need it. An implementation helper used only to assemble the owner stays importable within source. A star may aggregate explicitly public barrels; it should never be the sole decision that promotes a new implementation declaration.

## Top five, in order

1. **SUR-01** — Make the leaf barrel the public admission boundary. Pilot this in splat while its usages are easy to inspect.
2. **SUR-03** — Make splat limits and catalog annotations share the same source. Preserve the packers and caller-owned layouts.
3. **SUR-02** — Give the package root the existing qualified task search and leave recording at its named entry.
4. **SUR-04** — Separate model-fitting operations from the contributor-authoring contract.
5. **SUR-05** — Remove incidental internal barrel imports from network snapping and measure the resulting emitted dependency closure.

## Questions for the maintainer

- Should the bare import primarily help a developer **find an operation**, or is there a particular package-wide executable workflow that deserves that position? The existing task search is the smallest evidenced choice.
- Which packed layouts are intended for independently written GPU consumers? Those deserve an explicit interoperability promise even where repository-wide named-import counts are zero.
- Is external contributor authoring a publication goal for the alpha? The answer determines which kernel-construction helpers need compatibility commitments beyond the needs of lenses and kepler.

## Appendix: defects noticed in passing

No numerical defect was identified in this surface review. No numerical or release gate was run.