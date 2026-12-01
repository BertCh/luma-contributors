# Area SRC: Source and test tree information architecture

## What was read

I reviewed the working tree on disk. I enumerated every directory and regular file under `modules/analysis/src` and `modules/analysis/test`, and parsed all 2,184 source TypeScript files with `ts.createSourceFile`. I inspected declarations, imports, re-exports, class names, function names and shader literals. I did not use a type checker.

I read the package manifest, package README, root forwarding barrel, spatial family barrel, package-local documentation pointers and November 20 decision register in full. I sampled implementation bodies, tests, the contributor contract, authoring walkthrough, both earlier review summaries, the coherence register and reports c01, c12 and c14, the luma.gl 10 optimal-use review, and relevant roadmap rows. The fifteen lookup traces below identify what I checked directly. I did not read every kernel, fixture or test body. I did not inspect emitted modules, run a gate, use the network or change files.

Paths below use `S` for `modules/analysis/src`, `T` for `modules/analysis/test`, `P` for `S/gpu-spatial-analysis`, and `D` for `docs/api`. Counts are from the following read-only scans. Public name counts are the lead’s supplied `census.cjs` results.

- **Tree scan.** A Node stdin script recursively called `fs.readdirSync(dir, {withFileTypes:true})`, recording directories before descending and counting regular files against their immediate parent. It included empty directories, hidden files and fixtures. Depth is relative to `src` or `test`. The largest-directory tables sort by descending immediate file count, then `localeCompare` on the relative path. Spec counts match `/\.spec\.[jt]s$/` and include benchmarks.
- **Declaration scan.** For each source `.ts`, the script used `ts.createSourceFile(file, text, ts.ScriptTarget.Latest, true)`. It selected `sf.statements.filter(ts.isClassDeclaration)` and checked `implements` clauses for the exact identifier `GPUCommandNodeProducer`. The filename comparison lowercased both names and removed hyphens from the file stem. For barrels it collected each `ExportDeclaration`’s module specifier, exported spellings and statement text in source order.
- **Dependency scan.** From those same statements, resolve each static import relative to the file, or map an `@luma-contributors/analysis` self-reference to `S`. Try the target, `target.ts` and `target/index.ts` after stripping `.js`. All candidate local specifiers resolved. Count statements, coalesce edges by directory, then find mutually reachable vertices. The value-only pass drops `import type` and named imports whose bindings are all explicitly type-only. I ran the graph both with and without re-exports. Dynamic imports, type queries and downstream modules are outside these counts.
- **Helper and shader scans.** For helper names, visit function declarations and identifier-bound arrow or function expressions, deduplicate by filename and sort by descending file count, then name. For shaders, visit literal text, including the literal portions of interpolated templates. Match `fn name(`, `@compute`, `var<storage`, `var<workgroup`, `@group(`, `@binding(`, or a template immediately preceded by `/* wgsl */`. This measures recognizable source text. Runtime shader assembly was **UNVERIFIED**.

## Census

### Depth and breadth

| Tree | Directories at depths 0 / 1 / 2 / 3 | Regular files | Directories with 0 / 1–4 / 5–9 / 10–19 / 20–49 / 50+ immediate files | Median |
|---|---:|---:|---:|---:|
| Source | 1 / 11 / 194 / 2 | 2,186 | 0 / 88 / 54 / 40 / 21 / 5 | 6 |
| Test | 1 / 29 / 202 / 22 | 6,929 | 16 / 37 / 56 / 61 / 56 / 28 | 12 |

The two non-TypeScript source files are `spatial-interpolation/kriging-compatibility.md` and `spatial-clustering/optics-xi-license.txt` under `P`. Both serve the implementation beside them. The two deepest source directories are `ontology/all-entry-points` and `ontology/analysis-experience`. Elsewhere, directories generally stop at family → subject. This is a shallow tree with a few very broad shelves.

**Largest twenty directories in each tree**, by immediate regular files from the tree scan. Spatial paths in both columns omit `gpu-spatial-analysis/` where marked `P/`.

| Rank | Source directory | Files | Test directory | Files |
|---:|---|---:|---|---:|
| 1 | `P/spatial-regression` | 151 | `oracles/fixtures` | 790 |
| 2 | `splat-analysis/operations` | 86 | `P/spatial-regression` | 421 |
| 3 | `analysis-core/kernels` | 65 | `oracles` | 358 |
| 4 | `P/spatial-weights` | 57 | `analysis-core` | 265 |
| 5 | `dataframe-analysis/pair-statistics` | 50 | `P/spatial-join` | 174 |
| 6 | `P/spatial-join` | 49 | `analysis-core/kernel-audit` | 169 |
| 7 | `P/geometry-refinement` | 47 | `gpu-splat` | 162 |
| 8 | `P/spatial-interpolation` | 47 | `P/spatial-weights` | 133 |
| 9 | `raster-analysis/raster-time-series` | 38 | `P/spatial-interpolation` | 126 |
| 10 | `gpu-network/network-optimization` | 37 | `gpu-dataframe/pair-statistics` | 104 |
| 11 | `dataframe-analysis/column-classification` | 33 | `utils` | 99 |
| 12 | `P/recipes` | 31 | `P/spatial-regionalization` | 98 |
| 13 | `gpu-terrain/terrain-processing` | 31 | `P/geometry-refinement` | 82 |
| 14 | `P/cell-topology` | 28 | `P/recipes` | 77 |
| 15 | `P/point-density` | 28 | `gpu-terrain/hydrology` | 73 |
| 16 | `P/spatial-regionalization` | 28 | `P/global-coordinates` | 70 |
| 17 | `gpu-terrain/hydrology` | 28 | `P/spatial-clustering` | 68 |
| 18 | `pointcloud-analysis/operations` | 28 | `gpu-network/network-optimization` | 67 |
| 19 | `P/cell-indexing` | 27 | `P/spatial-autocorrelation` | 67 |
| 20 | `computation-record` | 23 | `gpu-pointcloud` | 62 |

### Family names across the trees

The canonical spelling should be the existing **package export key**. An author can copy it from an import, it already matches the source family, and using it requires no package migration. Preserve existing documentation URLs when improving navigation.

| Source or entry | Immediate source directories | Test homes on disk | Current documentation home under `D` |
|---|---:|---|---|
| `analysis-core` | 6 | `analysis-core`, also substantive specs in `utils` | `analysis-core/`, operation-forms guide |
| `computation-record` | 0 | `computation-record` | `computation-record.md` |
| `dataframe-analysis` | 15 | `gpu-dataframe`, `dataframe-analysis`, empty `dataframe` | `gpu-dataframe-analysis.md`, `dataframe-analysis/` |
| `geospatial-analysis` | 3 | `geospatial-analysis`, `gpu-project`, `gpu-geometry`, empty `geospatial` | `geospatial.md` |
| `gpu-network` | 25 | `gpu-network`, some `geospatial-expansion` | `gpu-network/` |
| `gpu-spatial-analysis` | 104 | `gpu-spatial-analysis`, some `geospatial-expansion` | `gpu-spatial-analysis/`, spatial cross-reference |
| `gpu-spatial-analysis/ontology` | 2 beneath ontology | `gpu-spatial-analysis/ontology` and contract tests | `analysis-catalog.md`, spatial analysis-experience guide |
| `gpu-terrain` | 12 | `gpu-terrain`, some `geospatial-expansion` | `gpu-terrain/` |
| `pointcloud-analysis` | 2 | `gpu-pointcloud`, some `geospatial-analysis` | `pointcloud-analysis.md` |
| `raster-analysis` | 26 | `gpu-raster`, substantial `geospatial-expansion` coverage | `gpu-raster/` |
| `splat-analysis` | 1 | `gpu-splat`, shared kernel audit | `splat-analysis.md` |
| `testing` | 0 | helpers and their consumers across families | private workspace support |

The root has one executable-source statement, `export * from './computation-record/index'`. It does expose the same 97 names as `./computation-record`. The package README labels it explicitly, and the November 17 Keep list chose the narrow root. I would retain it. A newcomer looking for analysis operations needs the family chooser linked near the top of that README. Root barrel (`modules/analysis/src/index.ts:5`) · Package guide (`modules/analysis/README.md:21`)

### Fifteen newcomer lookup traces

These are observed source searches, not timed usability tests. I used `rg --files <root> | rg '<stem>'`, then `rg -n 'class <name>|function <name>'` or followed the named re-export. The wrong turns are reproducible from the filenames.

| Task | Search path and outcome |
|---|---|
| Find DBSCAN | Searching contributor filenames for `dbscan` misses the class. `GPUDBSCAN` → `P/spatial-clustering/index.ts:8` → `gpu-spatial-clustering.ts:262`. |
| Find HDBSCAN | `hdbscan` finds kernels and tree code. The constructor is `P/spatial-clustering/gpu-hierarchical-density-clustering.ts:208`. The analogous OPTICS filename does match its class. |
| Find key lookup | `key-lookup` misses both directory and implementation. `GPUKeyLookup` → `S/dataframe-analysis/key-join/index.ts:5` → `gpu-key-join.ts:215`. |
| Find capacity validation | `contracts/capacity-planning.ts` is a plausible first stop. `function validateCapacity` lands in `S/analysis-core/kernels/gpu-contributor-utils.ts:525`. |
| Find the status contract | `S/analysis-core/contracts/status.ts:21` is the natural and correct destination. It also distinguishes candidate, invalid, iteration and approximation statuses by name. |
| Add a raster morphology operator | `S/raster-analysis/index.ts` leads both to `raster-morphology/` and directly to `gpu-raster-reconstruction.ts`. The contract and root-file baseline distinguish the intended home from a grandfathered one. |
| Find kriging | `P/spatial-interpolation/` contains ordinary, local and space-time variants. `kriging-compatibility.md` beside the implementations answers the next question about which one to change. |
| Find H3 | `h3` reaches tables and shaders under `cell-indexing`, `cell-topology` and `cell-cover`. The point-to-cell producer is `cell-indexing/gpu-point-to-cell.ts`. The relevant distinction is the operation on cells. |
| Find CPU twin tests | For OPTICS, `T/gpu-spatial-analysis/spatial-clustering/cpu-optics-operation.node.spec.ts` checks the twin. `optics-operation.spec.ts:12` imports the mixed execution harness. Empty `T/operations` offers no clue. |
| Find polygon triangulation | `P/polygon-triangulation/gpu-polygon-triangulation.ts:6` forwards to `S/analysis-core/polygon-triangulation/`. The constrained Delaunay implementation really is in the spatial directory. |
| Find network routing arithmetic | Start with network cost-table, then follow its CPU operation’s import at line 18 into `S/analysis-core/operations/cpu-network-routing.ts:79`. |
| Find point-buffer coverage | `S/geospatial-analysis/point-buffer/` is straightforward. The executed contributor spec is `T/gpu-geometry/gpu-point-buffer.spec.ts:12`; `T/geospatial` is empty. |
| Find splat raycasting | `S/splat-analysis/operations/gpu-splat-raycast.ts:262` → `T/gpu-splat/gpu-splat-raycast.spec.ts`. Searching the class stem works across the directory rename. |
| Find the catalog for a raster operator | Package README → `/gpu-spatial-analysis/ontology` → `P/ontology/all-entry-points/entry-point-operator-details.ts:812`. Looking under raster source does not reach the registration. |
| Find the independent Arrow conversion fixture | `T/arrow/data/geoarrow-data/README.md:14` explains that the retained sample files have no known executable consumer. Current conversion checks use different fixtures. The apparent test home is an archive. |

## Assessment

The package has a sound outer structure. Its public family entries correspond to real implementation owners. The source dependency ordering is acyclic, and the strongest subject directories put the producer, operation, CPU twin, parameters and numerical reference within reach of one another. The documented kriging variants and the OPTICS source/test pair are good models.

The main design problem is that a directory name can mean a scientific subject, a public import, an upstream dependency, a verification technique or the delivery pass that introduced the work. The reader cannot reliably infer which meaning applies. The sharpest examples are `test/utils`, which contains 81 specs, `splat-analysis/operations`, which contains virtually the entire family, and a spacing computation that imports its numerical defaults through the user-advice index.

**Make ownership discoverable before moving large trees.** Connect each public producer to its implementation, test owner and evidence using the qualified export identity that already exists. Then correct the few dependency edges and misleading homes where a physical move buys something. This preserves useful entry points, historical identifiers and independent evidence while making subsequent changes much cheaper.

## Findings

### SRC-01 Test directory names conceal both ownership and active coverage

- **Dimension** — Information architecture. **Weight** — SIGNIFICANT. **Who pays** — Contributor author and maintainer.
- **Evidence** — The tree scan found 229 specs under `T/gpu-dataframe` and five under `T/dataframe-analysis`. Both contain active coverage. `T/utils` holds 81 specs among 99 files, including dense solves and network operation lifecycle. `T/geospatial-expansion` contains 44 specs among 57 files covering raster morphology, watershed, network and spatial statistics. The production catalog stores these paths as evidence at `P/ontology/spatial-analysis-catalog.ts:824` and `:830`. The documentation checker already carries a family-name translation table at `T/analysis-core/analysis-layering.node.spec.ts:60`.
- **Why it matters** — Running the apparently correct `dataframe-analysis` test family omits most dataframe specs. Moving them casually would also change the lexically ordered verify chunks and invalidate catalog evidence links. The slow manifest and selection rules contain literal paths.
- **Proposal** — **M** for one family, **L** for the full migration. Start with dataframe because the split is demonstrable. Merge its ordinary subject tests under `T/dataframe-analysis/<subject>`. Update imports, catalog evidence, the authoring walkthrough, slow manifest, selection rules, fixtures and chunk boundaries together. Compare old and new spec inventories after applying the path mapping, including benchmark and opt-in status. This is package-API compatible. Saved test commands and evidence URLs change. It deletes one active alternative home and its tooling translations. Chunk boundaries (`scripts/verification-policy.mjs:278`) · Slow manifest (`test/test-tiers.json:44`)
- **Known** — NEW. ENT-09 addressed identifying the import from documentation. The active test split and its effect on scoped verification are separate.

The unmatched test directories deserve individual treatment:

| Test directory | What is there | Disposition |
|---|---|---|
| `gpu-core`, `gpu-graph` | Published luma.gl primitive and graph-algorithm qualification, including histogram shader parsing and graph degree parity. See `gpu-core/parity-wp6-histogram-kernels.parity.node.spec.ts:5` and `gpu-graph/parity-wp3-graph-core-degree.parity.spec.ts:8`. | Keep the downstream qualification cases with an identified library dependency under `integration/upstream`. Pure upstream coverage can be proposed upstream separately. |
| `gpu-project`, `gpu-geometry` | The former mixes local datum-grid coverage with published projection planning. The latter tests the local point buffer through its public geospatial entry. | Split by tested owner. Put local cases under `geospatial-analysis`, qualification cases under integration. |
| `geospatial-expansion` | Subject tests, mixed workflows, reference implementations and benchmarks grouped by delivery date. | Move subject tests to owners. Retain an integration home for actual multi-family workflows. |
| `oracles`, `reference` | Independent generators, fixtures and parity support in the former. CPU reference implementations for histograms, traces and regression in the latter. | Keep independent provenance visible. Place a single-family reference with its tests and retain a common oracle collection where several families consume it. |
| `arrow` | GeoArrow sample assets and provenance, zero specs. | Label as retained fixtures. The existing README reserves removal for the owner. |
| `gpu-data`, `gpu-physics`, `gpu-simple-graph`, `gpu-vector`, `experimental`, `execution`, `operations`, `dataframe`, `geospatial` | Zero regular files recursively on this checkout. `execution/compute` is also empty. | These represent no observed test coverage. Empty-directory cleanup is local workspace housekeeping. |
| `utils`, `analysis-core/kernel-audit` | Shared harnesses mixed with subject specs in `utils`; a genuine cross-family audit under `kernel-audit`. | Keep the audit intact. Give substantive `utils` specs an owner. |

### SRC-02 Spatial analysis needs a subject map before it needs more entry points

- **Dimension** — Information architecture. **Weight** — STRUCTURAL. **Who pays** — Caller and contributor author.
- **Evidence** — `P` has 104 immediate directories. Its barrel exposes 3,056 names in the lead’s census. `P/index.ts:8` starts with shared ring assembly, lines 38–45 group line operations, lines 89–98 group much of movement, and lines 105–119 append more geometry, trajectories, validation, entropy and coordinates. The docs already have a better task vocabulary in `D/gpu-spatial-analysis-cross-reference.md:35,95,219,371,384`. The catalog has `primaryCapability` and combined family records at `P/ontology/all-entry-points/analysis-operator-catalog.ts:57,87`.
- **Why it matters** — An H3 contributor author needs indexing, cover and topology references. A sidebar organized solely by mathematical algorithm, or a barrel organized by append order, makes those related owners harder to discover. A separate public subpath for each subject would turn an editorial classification into a package commitment.
- **Proposal** — **S** for an initial source map, **M** to derive and validate the paths. Add subject → existing source directories to the task cross-reference or contributor guide. Resolve each qualified export through the barrels to show its implementation and tests. Keep cross-listing where a task spans subjects. Start with the groups below. No public break or consumer migration. It removes the need to maintain a second handwritten list of individual symbols.
- **Known** — KNOWN(DST-15, DST-08). Earlier evidence concerned page order and coverage. The current tree shows why the mapping should end at a source owner and why the docs groups need not become package subpaths.

| Suggested subject | Existing directories it brings together |
|---|---|
| Neighbors, joins and weights | `neighbor-search`, `spatial-join`, `pair-gather`, `bounds-filter`, `spatial-weights`, `neighborhood-summary` |
| Statistics and inference | Global and local statistics, permutation, multiple testing, rates, categorical association, segregation, entropy, change points |
| Models, interpolation and validation | `spatial-regression`, `spatial-interpolation`, `areal-interpolation`, `spatial-validation`, `scoring-rules`, `optimal-transport` |
| Points, density and regions | Point density and processes, study windows, spatial clustering, regionalization, REDCAP, geographic distribution |
| Geometry, lines and polygons | Geometry predicates/edit/measures/validity, line operations and referencing, polygon coverage/overlay/triangulation, clipping, bounds |
| Cells and global coordinates | `cell-*`, `healpix-cells`, `global-coordinates`, `lon-lat-polygons`, `hilbert-keys`, `grid-generators` |
| Movement and time | `trajectory-*`, `track-similarity`, `space-time-*`, emerging hot spots and distribution dynamics |
| Applied workflows | Accessibility, location-allocation, urban morphology, landscape ecology, zonal statistics and recipes |

These should be **documentation groups first**. Physical subdivision earns its cost where a single implementation directory is already a poor unit of work, particularly regression and splats.

### SRC-03 One compute-to-advice import exposes the actual catalog boundary

- **Dimension** — Implementation. **Weight** — STRUCTURAL. **Who pays** — Maintainer and downstream package.
- **Evidence** — `P/analysis-spacing/gpu-analysis-spacing.ts:29–34` imports the spacing result type, neighbor-rank constants and extent calculation from `../ontology/analysis-experience/index`. That index also forwards questions, website helper kinds, data roles and interpretation at lines 5–17. Conversely, `P/ontology/all-entry-points/operator-routes.ts:5–11` reads source-owned planner descriptors. The dependency scan found 20 import declarations into ontology from outside it, including network visibility. Nineteen are explicitly type-only. The remaining value import is spacing.
- **Why it matters** — A maintainer trying to reuse the extent calculation follows computational code into a UI-advice barrel. Moving that barrel or changing its initialization now affects an executable import chain. Actual bundle cost is **UNVERIFIED**.
- **Proposal** — **S** to move the common spacing limits and extent calculation, with their data type, to a domain leaf consumable by both spacing and advice. Keep their existing public exports through the ontology entry. **M** to put shared route descriptor types beside execution-planning contracts as those files change. Extend the existing runtime-boundary test with a compute → advice check that reports the import chain. No caller break. This removes the reverse value dependency without changing catalog identities or reopening ENT-10.
- **Known** — KNOWN(ENT-10) for separating the spatial and ontology public entries; **NEW** evidence of an internal reverse value dependency after that migration.

**Family import graph**, from the static import scan. Numbers are declaration counts, including explicit type imports. Arrows in this table point from importer to imported family.

| Importer | Internal targets |
|---|---|
| `analysis-core` | None outside core |
| `computation-record`, `dataframe-analysis`, `geospatial-analysis` | Core 9, 341 and 12 respectively |
| `gpu-network` | Core 412, spatial 43, dataframe 5, raster 2 |
| `gpu-spatial-analysis` | Core 3,121, dataframe 46, raster 36, terrain 5 |
| `gpu-terrain` | Core 267, raster 115 |
| `pointcloud-analysis`, `splat-analysis`, `testing` | Core 68, 320 and 1 respectively |
| `raster-analysis` | Core 446, dataframe 1 |

All ten other families directly import core. The eleven-family graph has 18 distinct directed edges and no cycle. This agrees with the policy actually expressed in `T/analysis-core/analysis-layering.node.spec.ts:767`.

Inside spatial, there are 320 distinct directory edges. One strongly connected group contains 34 directories. Dropping explicit type-only imports leaves 308 edges, a group of 28 and the two-directory `point-process`/`spatial-clustering` group. The largest incoming directory counts are spatial weights 35, geometry measures 21, regression 19, spatial join 17 and `shared` 17. Directory aggregation joins unrelated files: across the entire package the value-only **file** import graph has 14 nontrivial strongly connected components, each of size two or three; including re-exports gives 15. These are static results, not evidence of an initialization failure. A blanket prohibition on spatial directory cycles would force substantial rearrangement with little demonstrated benefit.

### SRC-04 Give shared code a home according to who actually uses it

- **Dimension** — Implementation. **Weight** — SIGNIFICANT. **Who pays** — Contributor author and maintainer.
- **Evidence** — `S/analysis-core/operations/cpu-network-routing.ts:79` has 11 direct source importers, all under `gpu-network`. `cpu-trajectory-rows.ts` has nine, all spatial. `cpu-trajectory-distance.ts` has consumers in both network and spatial. Ring assembly has external source importers in network, raster and spatial; core triangulation has them in raster and spatial. Moving the latter algorithms wholesale into spatial would introduce a raster → spatial edge opposite today’s spatial → raster dependency.
- **Why it matters** — The author deciding where to fix routing precision sees a core path and can reasonably assume several families depend on it. Meanwhile a genuinely common buffer-identity operation appears under a network topology contract. That contract imports its validator from `kernels/gpu-contributor-utils.ts:21`, which imports the buffer helper back from `contracts/network-topology.ts:9,175`.
- **Proposal** — **S** to move private CPU network routing under network and migrate the direct imports and `T/analysis-core/network-routing-contracts.node.spec.ts:11`. Apply the same ownership test to trajectory rows. Give physical buffer identity a low-level analysis view helper shared by topology and validators. Keep shared geometry below raster and spatial, grouped as geometry. No public break; the private routing helpers are absent from `analysis-core/operations/index.ts`. This removes a real file cycle and misleading private paths.
- **Known** — KNOWN(CORE-09, CORE-14) for the mixed role and structure of core. The current importer counts distinguish moves that simplify the graph from moves that would damage it.

`analysis-core/kernels` has **65** immediate files. My filename classification, in priority order, is eight fitting files (`adam|fitting`), 22 shader modules (`-wgsl.ts`, `wgsl-common`, identifiers, Poisson, Theil–Sen and spatial point helpers), six authoring/validation/readback files, nine host numeric or coordinate files, and 20 remaining graph, dispatch or algorithm-support files. Reproduce from `find modules/analysis/src/analysis-core/kernels -maxdepth 1 -type f` using those categories. `GPUFittingGradientSums` is a complete contributor at `kernels/gpu-fitting-gradient-sums.ts:60`; `AnalysisValidationError` and `packed-readback.ts` have different jobs again. The first useful split is authoring contracts, graph/view support, shared numerics and shared geometry. `kernels` alone communicates none of those distinctions.

### SRC-05 Shared filenames reveal fewer copies than comparing implementations

- **Dimension** — Code quality. **Weight** — SIGNIFICANT. **Who pays** — Maintainer.
- **Evidence** — Outside core, 40 `.ts` files are in `shared`/`common` directories or have a hyphen-delimited `utils`, `shared` or `common` token in the filename. By family: spatial 20, raster 9, terrain 7, dataframe 2, network 1 and testing 1. The same physical buffer expression occurs at `P/spatial-clustering/spatial-output-validation.ts:14`, `S/raster-analysis/raster-grid/raster-view-validation.ts:21` and `S/splat-analysis/operations/gpu-splat-change-detection.ts:476`. Core contains it again as `getBufferIdentity` in `gpu-contributor-utils.ts:388`.
- **Why it matters** — A change to how graph views identify their underlying storage would have to reach the new splat family as well as older validation paths. Searching for a shared helper by its name misses the core copy.
- **Proposal** — **S**. Extract the existing analysis-side identity comparison once. Preserve the callers’ distinct dispatch overlap rules and the upstream `Buffer`/`DynamicBuffer` behavior. Migrate the four sites. This deletes duplicated expressions, introduces no new luma.gl abstraction and has no public effect.
- **Known** — NEW for this verified four-site duplication, including splats.

The requested top twenty repeated helper names across families are below. `files/families` counts distinct defining files and top-level families, including nested named closures. Methods and calls are excluded.

| Name | Files/families | Name | Files/families |
|---|---:|---|---:|
| `read` | 63/7 | `node` | 14/3 |
| `write` | 55/7 | `scalar` | 14/4 |
| `validateOptions` | 43/4 | `getOutputs` | 13/2 |
| `transient` | 38/6 | `visit` | 10/3 |
| `kernel` | 37/6 | `add` | 9/3 |
| `view` | 31/4 | `getOutputViews` | 9/5 |
| `u32` | 30/4 | `fail` | 8/2 |
| `binding` | 27/3 | `unsigned` | 8/2 |
| `f32` | 20/2 | `getBindings` | 7/2 |
| `getInputs` | 14/2 | `word` | 7/4 |

Most of these are local vocabulary. For example, `getGreatestCommonDivisor` appears in four files across two families, but network cost-matrix operates on `number` at line 904 and harmonic-ratio comparison on `bigint` at line 14. A checker should flag a repeated implementation for inspection. Identical function names alone are a poor consolidation rule.

### SRC-06 Preserve the decided class names and make their defining files findable

- **Dimension** — Information architecture. **Weight** — SIGNIFICANT. **Who pays** — Contributor author.
- **Evidence** — The declaration scan found 811 top-level classes, including 535 explicitly implementing `GPUCommandNodeProducer`. There are 32 class-to-stem mismatches across all classes, 20 among those explicit producers. The latter include private helpers. Eight files have multiple top-level classes; seven contain multiple producers. The eighth pairs a private `PolygonEarWalk` with its CPU operation. `P/geometry-refinement/gpu-precision-reduction.ts:99,566` defines separate public polygon and line producers. The DBSCAN, HDBSCAN, pycnophylactic interpolation and key-lookup paths in the lookup table retain earlier stems.
- **Why it matters** — `rg --files` is reliable for OPTICS and local kriging and fails on DBSCAN and key lookup. An author cannot tell from the naming contract when to switch strategies. Renaming a source file also affects path-based baselines and catalog evidence; `scripts/upstream-first-internal-baseline.json:15` names the HDBSCAN file.
- **Proposal** — **S**. Put the class → defining file link in the source map immediately. Carry the deliberately retained paths as named exceptions to the class/filename rule. For new exported producers, compare the normalized class name and defining file; give an existing exception a reason. Split a multi-producer file when its producers gain independent changes. Preserve the November 20 public names and serialized IDs. No public break; any later filename move migrates imports, baselines and evidence paths in the same change.
- **Known** — KNOWN(NAM-14, UDF-14, STD-12). The public renames landed. The current declaration count separates their retained stems from unrelated multi-producer files.

### SRC-07 A barrel can expose a type or algorithm without owning it

- **Dimension** — Interface design. **Weight** — SIGNIFICANT. **Who pays** — Contributor author and maintainer.
- **Evidence** — Of 202 `index.ts` files, four contain statements other than re-exports from a module. All four define types: alternative routes, spatial interpolation, spatial join and terrain illumination. For example, `S/gpu-network/alternative-routes/index.ts:16` defines a public options type with `Parameters<>`, and `P/spatial-join/index.ts:59` defines a plan with `ReturnType<>`. There are 15 forwarding statements crossing top-level family boundaries. Examples include spatial interpolation forwarding the dataframe variogram model at `P/spatial-interpolation/index.ts:28` and terrain processing forwarding a raster band contract at `S/gpu-terrain/terrain-processing/index.ts:16`.
- **Why it matters** — Opening the declaring leaf can show the implementation without the public name for its input or result. Conversely, ten non-index source files consist exclusively of forwarding statements. `P/shared/hash-uint32.ts:5` even directs the reader to `utils/` while its export points into core kernels.
- **Proposal** — **S**. Put the derived types beside their owning functions, preserving the same public exports. Remove private one-hop paths as their importers are migrated. Keep intentional public cross-family forwarding where it lets a caller obtain the companion type from the producer’s entry. This removes false stops during navigation. No package break. The migration includes deep workspace imports and structure specs.
- **Known** — KNOWN(ENT-06, ENT-08) for availability of companion types. Their present implementation in barrels and the private forwarding-file census are new evidence.

The barrel scan found zero identical repeated export statements and zero repeated explicit exported spellings within an index. There are 948 later statements reusing an earlier module specifier, commonly the separate value/type export pair. Counting adjacent specifiers where `previous > next` in JavaScript string order gives 460 inversions in 129 barrels. That measures ordering only. The spatial root has especially visible append-order breaks at `P/index.ts:69,105,107`. I would alphabetize within deliberate subject blocks when editing a barrel. A package-wide sorting change would obscure more important moves.

### SRC-08 The new splat family shows the limit of an `operations` directory

- **Dimension** — Information architecture. **Weight** — SIGNIFICANT. **Who pays** — Contributor author.
- **Evidence** — `S/splat-analysis/index.ts:5` forwards its sole subject directory, which holds 86 files. `operations/index.ts:33` exports the scene contract; lines 46, 52 and 65 export normals, raycast and viewshed. The same directory holds shared geometry, scene types, parameter packers, generated-node helpers and individual shaders. Point cloud already has two physical subjects, `operations` and `voxel-merge`.
- **Why it matters** — “Add the new splat operation under operations” gives no guidance about which existing contracts and algorithms to build on. For a simulated sensor author, the relationship to raycasting is more informative than the fact that both are operations.
- **Proposal** — **M**, internal and nonbreaking. Start with a coherent ray-query group and its shared ray state. Keep image/frame products, scene geometry/transforms and derived terrain products as the other candidate groups. Move private files and their imports incrementally while preserving the public barrel. Update source paths in ontology annotations, docs and kernel audits. It replaces one generic destination with subject owners. The 151-file regression directory warrants the same treatment by model family after the navigation map exists.
- **Known** — NEW. The splat family postdates the earlier library reviews. Its family-root rule was carried out; that rule does not address breadth inside the sole child directory.

### SRC-09 Shader location is searchable by content, only partly by filename

- **Dimension** — Implementation. **Weight** — LOCAL. **Who pays** — Contributor author.
- **Evidence** — `rg --files modules/analysis/src -g '*-wgsl.ts' | wc -l` gives 137. The shader scan recognized WGSL in 773 files: 132 suffix files, 285 other files containing a top-level class, and 356 other non-class files. A suffix file may compose fragments or solely re-export another module. Conversely, `S/splat-analysis/operations/gpu-splat-raycast.ts:464` embeds its finish fragment, while `splat-clustering-link-wgsl.ts:33` owns a named reusable fragment. Short unmarked expression-only shader strings can evade the scan.
- **Why it matters** — A filename-only shader audit misses edits in hundreds of class files. Moving every short finish expression to its own file would make its binding context harder to inspect.
- **Proposal** — **S**, no public break. State the observed convention: keep small operation-specific fragments beside their bindings; put reusable or independently audited shader programs in named modules. Apply the existing content-aware selection approach to shader inventories. This removes the need for parallel filename-only discovery. `scripts/test-selection-rules.json:52` already has a shader-sensitive rule.
- **Known** — NEW for the source-placement census. Upstream shader replacements and numerical shader rules remain covered by the luma.gl review and contributor contract.

### SRC-10 Distinguish checkout debris from intentional package support files

- **Dimension** — Information architecture. **Weight** — LOCAL. **Who pays** — Maintainer.
- **Evidence** — `find categorical-association outlier-detection segregation spatial-entropy spatial-weights -type f` returns nothing. The five roots contain five `.ts`-named child directories in total; `spatial-weights` itself has none. In contrast, `.gitignore:5` ignores `*.tsbuildinfo`, `scripts/build.mjs:75` uses the module-root cache, and `scripts/build-release.mjs:145` handles it during promotion. All ten files in `modules/analysis/docs` point to canonical pages. The package README links the CPU and GPU walkthroughs, chooser, family docs, release contract, notices, roadmap and fixture generator. Its GitHub `blob/master` targets all had a corresponding local path; remote links and anchors were **UNVERIFIED**.
- **Why it matters** — A cleanup based on appearance could erase useful incremental compiler state or inbound guide destinations while leaving the misleading empty subject directories unexplained.
- **Proposal** — **S**, no caller migration. An owner can remove the empty root directories after identifying the process that creates them. A lightweight repository check for directories ending in `.ts` outside generated/dependency trees would catch recurrence. Keep the compiler cache and guide pointers under their existing policies.
- **Known** — NEW for the root debris. KNOWN(DOC-07) for the guides; the publication fix is present. KNOWN(LR-17) for the 16 raster and five network non-index root files; they remain explicitly baselined.

## Keep

- **The family DAG and narrow public entry points.** Existing layering tests encode the order, and the source import census agrees. A second catalog spelling or an all-family root would add migration cost without solving ownership.
- **Producer, operation and CPU twin beside one another.** `P/spatial-clustering/index.ts:39–42` connects the OPTICS forms; their independent fixture and mixed-execution spec are easy to trace. Preserve that unit during physical moves.
- **Independent oracle provenance and shared audits.** An oracle may legitimately serve several families. Keep its generator, data provenance and executable consumer trace together.
- **Shared geometry below its consumers.** Raster and spatial genuinely use core triangulation. Network, raster and spatial genuinely use ring assembly. The DAG supplies a concrete reason for their placement.
- **The package-local guide pointers and family README links.** They let an installed-package reader and a repository contributor reach the same canonical documentation.

## Top five, in order

| Priority | Move and value | Cost / compatibility |
|---:|---|---|
| 1 | Add a task → qualified export → defining file → tests map to the existing source/authoring navigation. It immediately resolves historical stems and ownership questions. | S–M; additive |
| 2 | Remove spacing’s executable dependency on the advice barrel and extract the common physical-buffer identity helper. Both changes have precise edges to delete. | S; internal |
| 3 | Pilot canonical test-family naming with dataframe. Compare inventories and migrate catalog evidence, selectors and chunk boundaries in the same change. | M; test paths change |
| 4 | Move single-family routing and trajectory-row helpers to their owners; group genuinely shared geometry below its consumers. | M; private paths change |
| 5 | Subdivide splat ray queries, then the largest regression subjects, as work touches them. Preserve public family entries. | M per subject; private paths change |

**Target tree, two levels below each root.** Braces denote sibling directories. This describes ownership; the documentation subject groups in SRC-02 can span several physical directories.

```text
src/
  analysis-core/{contracts,graph-support,operations,numerics,geometry,fitting}
  computation-record/
  dataframe-analysis/{column-profile,pair-statistics,key-join,…}
  geospatial-analysis/{datum-grid-transform,point-buffer,viewport-bounds}
  gpu-network/{routing,network-accessibility,network-optimization,…}
  gpu-spatial-analysis/{spatial-regression,spatial-weights,cell-indexing,…,ontology}
  gpu-terrain/{hydrology,terrain-processing,…}
  pointcloud-analysis/{operations,voxel-merge}
  raster-analysis/{raster-grid,raster-morphology,raster-time-series,…}
  splat-analysis/{scene,frame-products,ray-queries,geometry,terrain-products}
  testing/

test/
  <existing package family>/<subject>
  integration/{upstream,cross-family}
  oracles/{generators,fixtures}
  fixtures/geoarrow-data
  utils/                         shared test helpers
  analysis-core/kernel-audit     cross-family construction and shader evidence

docs/api/
  <existing public routes>       task, import, source owner and test links
```

**Checker rules with a measurable outcome**

1. Extend manifest-based discovery to resolve the defining file for every exported producer. Every source-map link must resolve to that declaration, including named historical exceptions.
2. Extend the existing import boundary check to reject a new value path from computational leaves into `ontology/analysis-experience`. Print the full path. Keep type-only dependencies distinguishable.
3. Require a declared owner for ordinary specs in newly created test directories. Allow separately identified integration, oracle and audit directories. Verify old-to-new inventory equality during test moves.
4. In forwarding indexes, allow intentional public re-exports across families and report duplicate exported names. Keep type declarations with their owning functions. Report an unexpected private forwarding hop with both its importer and final owner.
5. Retain name checks for new producers and content-aware shader discovery. Avoid encoding a maximum directory size, a mandatory shader suffix, or a ban on repeated local function names.

## Questions for the maintainer

1. Would you accept migrating test paths one family at a time if each change preserves the selected spec inventory, resource grouping and catalog evidence links?
2. Should the source-owner link live only in contributor documentation, or should users browsing the existing operator catalog also see it? Both can derive it from the same qualified export.
3. Which next substantive change to splat ray queries or spatial regression would provide a natural occasion to trial subject-level ownership?

## Appendix: defects noticed in passing

No new numerical defect was established during this source-structure review.