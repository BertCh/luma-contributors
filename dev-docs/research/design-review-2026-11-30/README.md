# Design review: API, interfaces, implementation, code quality, information architecture and ontology (2026-11-30)

A review of `@luma-contributors/analysis` (`modules/analysis`: 2,184 source files, 711,118 lines, twelve package entry points exporting about 6,260 distinct names, 536 `GPU*` classes that are not operation forms (532 of them producers of command nodes), 129 operation forms with 129 CPU twins, 45 recipes, 593 catalog records). It reviewed the working tree of the afternoon of 2026-11-30: commit `36ad152f5` plus the then-uncommitted luma.gl 10.0.0 upgrade, Gaussian splat family and test-infrastructure pass, which another session committed as `a9a56a9d9` to `394482bd7` while the review ran. `modules/lenses`, `modules/kepler`, `examples/` and `website/` were read only as consumers.

The two library reviews before this one ([2026-11-17](../library-review-2026-11-17/README.md), [2026-11-19](../library-review-2026-11-19/README.md)) were organised around wrong results and around consistency item by item. This one asks a different question: is the design as a whole the right design, in six respects the maintainer named: API design, interface design, implementation, code quality, information architecture and ontology. Work items are in [../../roadmap.md](../../roadmap.md) under "Design review 2026-11-30 (DR)". This directory is the evidence.

## Summary

1. **The low-level design is sound and should not change.** A contributor is a class with caller-owned views and one method, `getCommandNodes(graph)`. 532 producers share that shape, the family dependency graph has no cycle, the kernel builder is one function used 3,145 times, and no source file contains `as any`, `@ts-ignore` or a TODO. The reviewers were asked whether the class should be a function, whether contributors should be luma.gl operations natively and whether status should be one packed word. In each case the answer, with evidence, was to keep what exists.
2. **The main design problem is that one contract is written down many times by hand.** An operator's ports, formats, lengths, word layouts, limits and defaults are stated in its output type, its snapshot field list, its validation, its GPU operation form, its CPU form, its packer and again in its shader, four catalog files, the API page and the website entry. Nothing makes the copies agree. Nine of the thirteen reviewers reached this from different directions, and most of the thirty defects found in passing (below) are two copies disagreeing.
3. **Composition works where the producer publishes a readable result, and is fragile where the caller reassembles one.** `weights: builder.outputWeights` carries the data, its metadata and its loss evidence in one object. Elsewhere the caller rebuilds the object from the destinations it supplied, and the evidence, the row order, the build horizon or the vertical datum is lost on the way.
4. **Three implementation mechanisms can fail silently.** The chunked and tiled statistics routes are produced by running `.replace()` on the exact statement text of the reference shader, with no check that anything matched. The snapshot helper copies only the fields it is given but returns the full props type. The kernel builder reads the caller's binding descriptors again at compile and at encode. Each has passed every gate so far because nothing has exercised the gap.
5. **The public surface is larger than what was decided.** About 1,234 of 6,263 exported declarations are public only because a barrel says `export *` on an implementation file. Nothing in a declaration says the package is experimental. The adapter that every operation form uses calls a luma.gl method tagged `@internal`.
6. **The catalog is a good identity model carrying facts at the wrong level.** Family defaults are asserted as facts about each operator (291 records are tier `scale` with no audit). "What can follow this operator" is answered by data-kind overlap, which admits 125,828 of 342,810 ordered pairs. 8,205 lines of the catalog are source text copied into strings. Advice for one website's display sits in the core library.
7. **Names of places carry history, not meaning.** The same family is `raster-analysis` in source, `gpu-raster` in tests and `docs/api/gpu-raster` in docs. Test directories are named after delivery passes. Catalog files are named after the review that added them. 407 uses of "legacy", five "Compatibility URLs" sidebar sections and a compatibility lowering callback exist in a package that has never been published.
8. **The vocabulary is mostly right.** Method names where the method is the contract (`GPUDBSCAN`), `…Rows` against `…Ids`, unit suffixes on fixed units. The remaining traps are names whose value indexes a different collection than the name says, mostly in the newest family.
9. **What to do is narrow.** No framework and no restructuring. Correct what is demonstrably wrong (about thirty defects and a dozen documentation and catalog claims), remove the three silent mechanisms, run three small pilots that give one contract one owner, and make the handful of breaking changes that are cheap only before the first publication.

## Method and what was checked

- **Who.** The lead reviewer (Claude Fable 5.2) took the first census, set thirteen briefs, read every report and every verification, re-checked the headline claims in source and wrote this document. Thirteen Codex `gpt-6.2-astra` sessions each reviewed one area, read-only ([brief.md](./brief.md)). Thirteen more `gpt-6.2-astra` sessions, which had not seen the code, each verified one report: reopen the evidence, find prior decisions, argue the case against, give a verdict ([verify-brief.md](./verify-brief.md)).
- **Run.** Syntax-level census scripts over source (`ts.createSourceFile`, no type checker); [scripts/export-census.cjs](./scripts/export-census.cjs) reproduces the export table. Three parameter packers were bundled in memory and executed by the lead to confirm defects 1 and 2 below; reviewers executed two more pure functions the same way.
- **Not run.** `yarn typecheck`, `yarn typecheck-tests`, `yarn build`, `yarn lint`, any test, any GPU code. Another session was running tests in the checkout and the machine had under 5 GB of free disk and 1.6 GB of free swap when the review started. Every statement about what a shader does is traced from source.
- **Re-checked by the lead in source.** The shader text replacement (`chunked-weights-kernels.ts:60–118`, `gpu-global-spatial-statistics.ts:548–562`); the `@internal` tag on upstream `GPUCommandOperation.lower` and the local delegation to it; the snapshot helper's return type; the import cycle between `contracts/network-topology.ts` and `kernels/gpu-contributor-utils.ts`; the unused Mantel publisher; that 112 of 129 CPU twin files contain `new GPU…Operation(`; about 1,400 unchecked `getView<'format'>('port')` calls against 14 checked ones; 3,086 `throw new Error(` against 30 `throw new AnalysisValidationError`; the lowering registration named in 20 documentation files and 101 source files; the `packedStatus` promise against the test that asserts its absence; the empty test directories.
- **Hypotheses of the lead that were wrong.** "A status with six fields costs six allocations and six readbacks": refuted by three reviewers, since scalar status views may alias one packed allocation and be read once, and recipes already do this. "The catalog's operation-form contracts have no consumer": they are joined into the public descriptor, though their content is as described in section 5. "`splat-analysis` exports 164 constants for 33 classes, so most are accidental": the count holds, but 33 are parameter lengths, 36 status values, 55 maxima and 9 record layouts that a caller who owns the buffers needs.
- **How weights were set.** Reviewers graded findings STRUCTURAL, SIGNIFICANT or LOCAL. Verifiers regraded and were consistently more conservative: of the 97 findings they ruled on (out of 102), they would adopt 18 as proposed, adopt a smaller version of 57, defer 20 and reject 2, and they graded 9 STRUCTURAL. The lead's grade below follows the verifier except where stated in "Disagreements and the lead's call".

## Files

| File | Scope | Findings |
| --- | --- | ---: |
| [area-SUR.md](./area-SUR.md) | The public surface: entry points, 6,263 exported declarations, constants, stability | 6 |
| [area-PRO.md](./area-PRO.md) | Constructor props and outputs: a 48-class sample across twelve groups, a props grammar | 7 |
| [area-PRT.md](./area-PRT.md) | Ports, status and contexts; eight producer-to-consumer handoffs written out | 8 |
| [area-FRM.md](./area-FRM.md) | The five forms of an operation, the luma.gl seam, two complete first-run programs | 8 |
| [area-SRC.md](./area-SRC.md) | Source and test trees: fifteen lookup traces, the family import graph, a target tree | 10 |
| [area-DOC.md](./area-DOC.md) | `docs/api` (126 pages), five reader journeys, the governing documents | 8 |
| [area-CAT.md](./area-CAT.md) | The catalog: every record type, facet distributions, a 40-record check against source | 7 |
| [area-VOC.md](./area-VOC.md) | Vocabulary: class-name grammar, a 48-term glossary with twenty ranked conflicts, units | 8 |
| [area-COR.md](./area-COR.md) | `analysis-core`, `computation-record`, `testing`: the kernel builder, parameters, validation | 8 |
| [area-QST.md](./area-QST.md) | Code quality: statistics, regression, weights, points, clustering (592 files) | 9 |
| [area-QGE.md](./area-QGE.md) | Code quality: geometry, joins, cells, trajectories, recipes | 8 |
| [area-QNR.md](./area-QNR.md) | Code quality: network, terrain, raster (514 files) | 7 |
| [area-QDS.md](./area-QDS.md) | Code quality: dataframe, point cloud, splats, geospatial | 8 |
| `verify-<area>.md` | One independent verification per report, with what the report missed | |

Finding IDs below (SUR, PRO, PRT, FRM, SRC, DOC, CAT, VOC, COR, QST, QGE, QNR, QDS) are the IDs in those files; FRM starts at 16 because it continues an earlier series. Each finding there has its lines and its proposed change, and each verification has the count of sites a change would touch.

## Verdict by dimension

| Dimension | What works | The main problem | First move |
| --- | --- | --- | --- |
| API design | One calling convention; named limits; typed formats on every sampled output; discriminated unions where recently adopted | The types describe storage well and say less about which combinations construct, which setting wins, and what the caller holds afterwards (PRO-01, 02, 05) | Encode the modes of three classes; preserve selected outputs through the splat depth handoff |
| Interface design | Caller-owned destinations; separate causes for separate losses; domain contexts that answer different questions | The writable destination stands in for the readable result (PRT-02, 04, 05, 06); forms restate ports (FRM-16) | Producer-owned results at four handoffs; one port plan shared by the two graph forms of an operation |
| Implementation | Chunk planning separate from allocation; numerics kept with their preconditions; independent CPU algorithms | Routes derived by rewriting shader text; snapshots that are not what their type says; descriptors read after declaration | Sections 3.1 to 3.3 |
| Code quality | No `any`, no suppressed errors, comments that state a bound or a compiler workaround; duplication is modest and mostly host setup | 3,086 bare throws; structured errors whose `received` is `false`; packers and shaders that each spell the same word offsets; long orchestration methods | Finish one validation boundary; name word offsets once per layout as layouts are touched |
| Information architecture | Family entry points match implementation owners; producer, operation form and CPU twin sit together; the sidebar is task-grouped | A directory name can mean a subject, an import, a technique or a delivery pass; an operator has no single reference destination | A generated map from export to defining file to tests; one reference target per operator |
| Ontology | Qualified identity; explicit `unknown`; routes and stability kept apart from availability | Facts at the wrong level; kinds too coarse to connect ports; discovery labels for one consumer in the library | Stop inheriting unaudited claims; describe one chain down to the port |

## 1. One contract, many owners

Take one ordinary operator, `GPULocalOutlierFactor` (511 lines). Its five outputs are listed in the output type, again as strings in the snapshot call, again in a validation loop, again in the list checked for disjointness from inputs and again in the list checked for graph membership. Its packer writes `values[0] = threshold; values[1] = densityFloor` and its shader reads words 0 and 1 by number. The catalog names the class in four files and its API page describes the ports once more. An operator that also has an operation form and a CPU twin adds two more hand-written port lists, each with formats and lengths.

Measured across the package:

| Where the contract is restated | Evidence |
| --- | --- |
| GPU operation form | 129 classes; ports, formats and lengths declared by hand; inputs resolved with an unchecked type argument about 1,400 times against 14 checked calls (QST-06, QNR-07) |
| CPU twin | 112 of 129 construct the GPU operation to obtain its port description, three more construct a generic operation whose factory throws "CPU descriptors do not lower a contributor" (FRM-16, QST-05, QNR-02, QDS-08) |
| Snapshot field lists | 413 `snapshotConstructionFields` calls in the geometry scope alone; 15 lists cast with `as never[]` (QGE-04, QST-07, QNR-01, QDS-04) |
| Packer against shader | Scan statistics writes `values[7]` and reads `parameters[parametersOffset + 7u]`; the splat camera's words 16 to 23 are read by number in three other files; raster arithmetic keeps two lists of operation codes (QST-08, QDS-05, QNR-05, QGE-06) |
| Status layout | AZP uses its layout map for sizing, the operation form, the CPU twin and the docs, and its GPU writer spells `statusOffset + 1u` (PRT-08); the predicate join groups its seventeen scalars six at a time in two places and maps names to expressions in a third (QGE-01) |
| Catalog | The splat family's 33 operators occupy 1,124 lines in four files, about 34 per operator, plus limit values copied as numbers (CAT-03, SUR-03) |
| Catalog form contracts | 405 records; 134 of 138 array signatures repeat a signature held elsewhere; 194 say option handling is `unknown` (CAT-04) |
| Docs and website | Twenty operators compared across class comment, API page, catalog and website: purpose agrees, supported modes and outputs drift (DOC-04) |

That these copies disagree is not a prediction. The defects table has the cases: a CPU twin that rejects an input its GPU form accepts, two operation forms that declare an output nobody writes, a catalog record missing a required input, two descriptions of one function that disagree on whether a field is optional, a website card that gives the wrong unit.

**What to do.** Not a descriptor framework. The earlier reviews deferred "sibling descriptor files", and the verifier of the catalog report deferred it again for a good reason: moving records beside the class does not by itself detect an omitted field. The useful unit is smaller: **one function per operation that captures the caller's props once and returns the selected ports (name, format, length)**, consumed by the GPU operation form and the CPU twin. `getClassBreaksOperationPorts` and the time-routing descriptor function already exist as models. Pilot it where two forms demonstrably disagree today (ensemble scores, terrain flow distance, column quantiles, time routing), make the pilot reject unknown output keys and use the checked getter, and count what was deleted. Only then decide whether validation, catalog rows or doc tables should read the same function. Separately, as layouts are touched, give each packed layout one map of named word offsets used by the packer and interpolated into the shader; GWR's `TAIL` map and the k-shortest-paths layout function are the precedents.

## 2. Readable results at handoffs

The area report on ports wrote out the code a caller writes at eight documented handoffs. Three are direct: weights to autocorrelation, predicate join to pair gather, and splat scene to statistic all pass one object the producer published. The others show the pattern to fix:

- **Noding to routing.** The caller passes both `topology: n.topology` and `nodedTopology: n`, and the constructor checks they are the same object (PRT-04). The grouped key lookup does the same with `rightKeys` and `rightTable.keys`.
- **Cost table to map matching.** The caller builds `{offsets, targets, costs, costLimit: builtCostLimit, status: {complete}}` by hand; the horizon captured at build time has a different property name on each side.
- **Point-cloud neighbourhoods to splat statistics.** The splat consumers copy the producer's status bit values (`NEIGHBOR_TRUNCATED = 2`) with the comment "The splat source does not import that family", repeat its capacity of 64, and need a scene-row order that the views alone cannot prove. The search radius is supplied separately to producer and consumer; doubling only the consumer's divides the reported density by eight (PRT-05, QDS-02).
- **Classified points or splats to a DEM and on to terrain.** Two callers rebuild the raster band from values, grid and validity. `makeGPURasterBand` accepts `verticalDatum`, writes it, and returns a type that does not declare it; `snapshotRasterBand` then drops it. The DSM's validity can be 1 in a tile whose candidates were truncated, and the rebuilt band does not carry that flag (PRT-06; roadmap SPL-12).
- **Generated geometry.** The shared port documents `sourceIds` as the input feature row. Rectangle clip writes rows. Line split writes the caller's application identities there and offers `sourceFeatureRows` for rows. Ring assembly writes the shell's group. A generic consumer of the shared type cannot tell which it holds (PRT-03).

The convention to adopt is the one the best producers already follow: a producer whose output a consumer needs exposes a readable result (`outputWeights`, `outputPairs`, `outputTopology`) carrying the views, the row domain, the live extent, the metadata needed to interpret them and the evidence of loss; the consumer takes that object as one input. Storage stays the caller's. This is the contract change with the best return after section 1, and four handoffs are enough to establish it: noded topology as the single routing input, a retained cost-table descriptor, a neighbourhood result that owns its flags, capacity, radius and query order, and an elevation product with band, grid, datum and loss.

## 3. Implementation and code quality

### 3.1 Routes derived by rewriting shader text

`shiftWeightsChunkOffsetsWGSL` finds `offsets[offsetsOffset + <word>` with a regular expression. The tile adapter then calls `.replaceAll` on literal statements such as `'let firstRow = tile * TILE_ROWS;'` and recognises a probe kernel by the presence of `'let probe = index / TILE_COUNT;'`. The global statistics finalizer replaces the whole statement that computes the mean with another. None of the replacements checks that it matched. Eight kernel builders (weights traces, the likelihood models, the GM error model) depend on the first; the default tiled route of global statistics depends on the second.

An ordinary edit to the reference shader (a renamed local, a reformatted line, an extracted expression) leaves the whole-input route correct and silently turns the chunked route back into the unshifted one. The generated WGSL still compiles. The November 19 statistics report lists `chunked-weights-kernels.ts` among the files it did not open. Reviewer and verifier both grade this STRUCTURAL (QST-01). The remedy is explicit parameters: pass the mean, black-count and predecessor expressions into the finalizer, and give the weights kernels named accessors for row offset, tile bounds and partial destination, chosen when the dispatch is constructed. Do the finalizer first; it is under a day.

### 3.2 Snapshots that are not what their type says

Contract section 5 requires a contributor to capture compile-time values at construction. `snapshotConstructionFields(props, fields)` copies the listed fields into a frozen object and returns it typed as the full `Props`. Add an option to a props type, forget the list, and every later read of that option typechecks and yields `undefined`. Network coarsening already carries the repair: its snapshot omits `labelsComplete` and the constructor puts it back (QNR-01).

The opposite failure is also present: classes that validate one value and later read the caller's live object. Terrain derivatives caches `requiredHalo` from the border mode at construction and reads `this.props.borderMode` again when declaring nodes (PRO-04, graded STRUCTURAL by its verifier). Raster texture precomputes bin boundaries and later sizes its histogram from live `props.levels`. The point-cloud features class interpolates a retained `viewpoint` tuple into WGSL. Operation forms close over the original props in their deferred factories. The defects table lists eleven such sites. A census counted 151 producer classes that retain the constructor argument; that is a review queue, not 151 defects.

Make the helper return `Readonly<Pick<Props, Keys[number]>>`, fix the named sites with a mutation fixture each, and move the shared signature only after two families have piloted it.

### 3.3 The kernel builder keeps the caller's descriptors live

`createWGSLKernelNode` is public (Kepler calls it) and takes a `bindings` array. It builds graph resource uses from `binding.view` at declaration, reads `props.constants` and `props.bindings` again in the compile callback, and resolves `binding.view` again at encode. An author who reuses a mutable descriptor across two declarations gets a first node whose declared dependency and dispatched buffer differ (COR-01, confirmed by its verifier). Copy the descriptors once and derive source, layout, resources and the record from the copy. The same change lets the builder attach the published `kernel` metadata that luma.gl's compiler reads, which these nodes currently omit (COR-02).

### 3.4 The adapter to luma.gl depends on an internal method

`GPUContributorOperation.lower` calls `this.commandOperation.lower(context)`. In the installed 10.0.0 declaration that method is tagged `@internal`. The import guard added on 2026-11-30 follows named imports and does not see a member call, so this is outside the 347-site baseline (FRM-17). Every operation form goes through it. Prototype the adapter as a real subclass of the published class, or ask upstream for the hook.

Related, and cheaper: 20 documentation files, contract section 14, the authoring walkthrough, 101 source files and the shared test helper still tell authors to compile with `GPU_CONTRIBUTOR_OPERATION_LOWERING`. Since the upgrade the compiler lowers these operations directly and bypasses that registration; a spec expects the traced list to be empty (FRM-18, COR-08, QST-09). An author who instruments the registration to trace an analysis sees nothing.

### 3.5 Size, duplication and dead code

- **Size.** In the statistics scope, 268 of 4,332 functions exceed 150 lines and 24 exceed 600; the longest `getCommandNodes` is 1,175 lines. Network, terrain and raster have 189 functions over 150 lines. Four reviewers independently proposed a decomposition for each of their four largest classes. Three verifiers deferred all of theirs and the fourth kept one small separation in the nearest-feature join: moving a stage saves no lines and buys nothing until that stage changes. The lead agrees. Do not set a line limit; extract a stage when changing it, and name stages the way scan statistics already does.
- **Duplication.** Less than the size suggests. Identical WGSL function bodies across files: 30 groups in statistics, 51 in geometry, 15 in network, terrain and raster, 18 in dataframe and splats, and nearly all are one-line readers. The repeated code is host setup: capture and validation shared by a CPU and GPU operation pair, study-window binding, piece-output provenance in line clip and line split (222 matched lines), noding provenance. One real shader copy is worth removing now: the 35-line positive-weight elevation sampler in viewshed and sight line, where a numerical fix has already had to land twice (QNR-06).
- **Dead code used as evidence.** `mantel-inference-publication.ts` (144 lines) has no caller. A lens test reads that file by path and checks formula identifiers in it; the contributor calls the residual publisher. The same is true of HDBSCAN: the lens spec searches the older kernel file while the class uses the compact one (QST-02 and its verification). The tests pass against code that does not run.
- **Errors.** `AnalysisValidationError` exists with `code`, `path`, `received` and `expected`, and the convention register (c06) says every refusal is one. In practice 3,086 sites throw a bare `Error`, and the common three-argument `validateRequirement` records `received: false` and takes `path` from the first word of the message (COR-05, PRO-06). A host cannot highlight the failing field without parsing English. Finish one boundary completely (network topology: ten checks, 28 production callers) and assert the fields in its spec.
- **Comments.** The best state a bound, a unit or a compiler behaviour: "Aligned coordinates have at most 24 + 55 = 79 bits"; "Metal otherwise reassociates `(p - anchor) - offset`". The weak ones narrate history ("review C-13", "before 2026-11-10 it listed rows", "retaining the legacy association") or repeat a function name. Each family report quotes five of each.
- **House style.** Each family report names an exemplar to copy: `change-points/gpu-pettitt-test.ts` for a bounded contributor, `cell-topology/gpu-s2-cell-measures.ts` for a chunked one, `spectral-indices/gpu-raster-nbr.ts` for one built on published operations, `pair-statistics/gpu-coregionalization-fit.ts` for one with a fit loop.

## 4. Public surface

- **Admission by `export *`.** The contract says domain entry points export contributors and nothing tagged `@internal`. That rule holds (zero of 40 sampled internal declarations reach a barrel). But `splat-analysis/operations/index.ts` stars `splat-camera`, which exports its two construction validators, and so `validateSplatCamera` is public API. Across the package 1,234 exported declarations are reached only through a star on their defining file, 377 of them in the splat family (SUR-01). Most are legitimate: props, outputs, parameter lengths and status values that a caller who owns the buffers must name. The fix is not removal by count. It is a rule: a barrel may star another barrel, never an implementation file. Apply it to the newest family first, while its importers are few.
- **Limits.** 533 exported constants are named as maxima, minima or limits. Six classes already expose static `limits` and twelve a static `getExecutionPlan` (convention c16). The catalog then copies limit values as numbers into annotations. One source: the constant or the static descriptor, referenced by the catalog (SUR-03).
- **Stability.** Every catalog record is `experimental` by the decision of 2026-11-20. No declaration carries `@experimental` or `@alpha`, and the installed README does not say it. One sentence in the README is enough until the first operator qualifies as stable (SUR-06).
- **Load cost.** `gpu-network` reaches `apache-arrow` because network snapping imports one class from the whole spatial-join barrel, which reaches polygon contiguity preparation. Two import lines fix the demonstrated path; the network entry's static closure is 527 modules against 48 for point cloud (SUR-05).
- **The `GPU` prefix.** 666 `GPU*` classes here, none colliding with a class exported by `@luma.gl/graph` or `@luma.gl/core` at 10.0.0. Keep it.
- **First run.** The two shortest complete GPU programs written from the docs are 49 and 53 lines, 34 of them shared scaffold: unchanged since November 17. luma.gl 10 shortened rendering and capture, not this. The five journeys with a facade (roadmap R19-20) remain the answer and remain scheduled after the alpha.

## 5. Catalog and ontology

The catalog has two scopes: a historical one of 261 operators and an all-entry-point one of 593 operators in 99 families. Its identity model (`{package, exportName}`), its distinction between an unknown status and an audited empty one, and its separation of availability, evidence, stability and route are sound and were hard-won. Four things are not.

- **Family facts asserted per operator.** An operator inherits `coordinateModels` and `outputBound` from its family. 243 historical records and 48 later ones are tier `scale` because the assembly path that added them says so, while 202 records added through another path say `unknown`. `GPUClassBreaks` is recorded as source-sized; its outputs are sized by class count. The two policies reflect insertion history (CAT-02; graded STRUCTURAL by its verifier). Use `unknown` and `unspecified` wherever an operator-level claim has no operator-level evidence.
- **Kinds cannot connect ports.** Successors are found by `inputs.includes(outputKind)` over 21 kinds, of which `attributes` covers masks, labels and any scalar column, and `surface` covers imagery, depth and elevation. That admits 37 percent of all ordered operator pairs. It offers coverage opacity as input to TSDF fusion, which requires camera-z depth; and because `voxel-grid` maps to no website type, the one tested successor of fusion (the mesh extractor) disappears from the website's next steps (CAT-01, VOC-03). Keep kinds for browsing. For connection, describe one chain (frame, depth, fusion, mesh) down to port, quantity and required companions, answer one query from it, and pin one true edge and one false one.
- **Source text as data.** `operation-form-contracts.ts` (8,205 lines) holds entries such as `limits: ["validateCapacity(id, 'cellCount', props.cellCount)"]` and `optionHandling: ['What differs from the GPU contributor:']`: lines of source and a heading with no body, copied into strings and shipped. The file's own header says the expressions "are not executable admission plans". It disagrees with the sibling form table on Max-P's result type. If a consumer needs signatures, generate them at build time; otherwise drop the fields.
- **One consumer's presentation in the library.** `data-kind-vocabulary.ts` maps catalog kinds to website facets and `analysis-website-helper-kinds.ts` holds website exceptions, while the website keeps a second exception table. User questions are assigned to operators by 27 ordered regular expressions over class names with 57 overrides, so a rename can move an operator to a different question (CAT-05, CAT-07). Requirements, scientific defaults and result interpretation are shared by Kepler and the website and belong in the library; display facets do not.

Placement: the catalog for every entry point is published as `@luma-contributors/analysis/gpu-spatial-analysis/ontology`, and its files are named `coverage-expansion-catalog.ts`, `spatiotemporal-review-catalog.ts`, `kepler-analysis-catalog.ts`. The file names can change at no cost. The subpath is a decision for the maintainer (below).

## 6. Information architecture

**Source.** Eleven top-level families, 194 subject directories, two levels deep almost everywhere: a shallow tree with a few very broad shelves. `gpu-spatial-analysis` has 104 sibling directories and no visible grouping; `spatial-regression` holds 151 files; `splat-analysis/operations` holds 86 of the family's 87. The family import graph has 18 edges and no cycle, and the layering spec enforces the order. Fifteen lookup tasks were traced: most succeed, and the failures are specific. Searching file names for `dbscan`, `hdbscan` or `key-lookup` misses the class, because the four renames of 2026-11-20 kept their old file stems; `validateCapacity` is in `kernels/gpu-contributor-utils.ts`, not `contracts/capacity-planning.ts`; CPU network routing is in `analysis-core/operations` though all eleven importers are in `gpu-network`; `analysis-spacing` imports values from the user-advice barrel under `ontology` (SRC-03, the one computation-to-advice value import).

No reviewer and no verifier recommends moving trees. The proposal that survived is a generated map: qualified export, defining file, spec files, reference section. The contract checker already resolves declarations; the map makes historical stems and split test homes harmless. Rename the four files whose class was renamed; that is cheap and removes the commonest wrong turn.

**Tests.** 6,929 files. A family's tests are split by history: 229 specs under `gpu-dataframe` and five under `dataframe-analysis`; 81 specs live in `utils`; 44 specs in `geospatial-expansion` cover raster morphology, watershed, network and spatial statistics. Nine test directories are empty on disk. `gpu-core` and `gpu-graph` qualify published luma.gl. Moving specs would break catalog evidence paths, the slow manifest and the verify chunk boundaries, so start with guidance that names both homes, and move one family only when its selection rules are being edited anyway.

**Docs.** 126 API pages, all in a task-grouped sidebar. Pages are very long (median 1,922 words, the longest 38,170) because a family guide is also the operator reference, a tutorial and a recording collection. 509 of 531 producers have a heading somewhere. In a 40-class sample, 5 have a props table and 5 an output table at their destination (all five are splat), 21 have a generated block, 18 have a `new <Class>` snippet and none has a self-contained GPU example there. The splat page is the template the others lack: question, semantics, props, outputs, status, limits, code, downstream uses.

Three specific problems. First, an operator has no single reference destination: the Markdown catalog distinguishes a prose target from an evidence path, and the website extractor uses the evidence path, so the alternative-routes card links to `expansion` and not to the alternative-routes page (DOC-01). Second, the generated tables are titled "Parameters" but describe only the runtime parameter buffer; 109 of 999 rows have no description. Third, there is no page that explains the model (graph, view, contributor, port, status, context, form) before the first operator, and the glossary linked from the index is luma.gl's.

**Governing documents.** `contributor-contract.md` is 214 lines, 14 sections and 68 rules, dated "Status date: 2026-11-09" though it describes splat directories. Paragraphs on how the checker resolves wildcard export targets sit between rules for authors; `script-gates.md` already owns that subject. `AGENTS.md` spends its first 170 lines on gate mechanics before the rule that matters most (upstream-first). The research index omits two folders (`splat-analysis-2026-11-27`, `test-infrastructure-2026-11-20`). The verifier rejected a proposed 60-line contract as an arbitrary target and the lead agrees; moving the checker paragraphs out during ordinary edits is enough.

**History as structure.** The package is `0.1.0-alpha.0` and unpublished, and the decision of 2026-11-20 was one name per concept and no compatibility aliases before the alpha. The tree still contains 407 uses of "legacy", five "Compatibility URLs" sidebar sections, `GPU_CONTRIBUTOR_OPERATION_TYPE` documented as a "Legacy registration key", a "legacy one-argument input form" of the operation getter, and migration diagnostics for removed prop names. Some of these protect committed lens records and must stay. The rest are compatibility with callers that do not exist.

## 7. Vocabulary

Of 536 producer class names, 122 name a method or statistic, 124 a datum and an action, 45 a task and 235 a result. The rule that fits the good names: use the established method name when the method is the scientific contract (`GPUDBSCAN`); otherwise name the transformation by its real input and action, or the product requested; add a domain modifier only when it constrains the calculation. `Spatial` is a modifier 39 times: sometimes essential (a spatial lag model), sometimes only a family label.

The glossary in [area-VOC.md](./area-VOC.md) gives one meaning for each of 48 nouns and ranks twenty conflicts. Those worth acting on before publication are names that state the wrong collection or extent:

- `pairRows` on two splat ports holds scene rows; `sourceCells` on the mesh output holds extraction-cell ordinals, not voxel samples (VOC-01).
- `compactLabels` in splat clustering has one element per scene row; only its values are dense. Elsewhere "compact" means a reduced row domain read up to `status.count` (VOC-02).
- `candidateOverflow` in TSDF fusion is also set for an invalid cell size, and the mesh extractor forwards approximation and unresolved work into it. The name suggests raising a capacity, which cures neither (VOC-06, the one vocabulary finding its verifier would adopt as proposed).
- A depth statistic is `firstSurface` as an output key and `'first-surface'` as an option value, because one is derived with `keyof` (VOC-05).
- The recorder's capture kind `polygons` draws one ring per polygon; the analysis kind `polygons` has holes. Lens authors already discard holes to make captures drawable (VOC-07).
- `GPUSplatToMesh` takes a voxel field and a grid and no splats; it is marching cubes (VOC-04).
- Three public fields are still `k` after the decision that renamed it elsewhere (`GPUSplatDensitySettings.k`, `GPUSplatOutlierDetectionSettings.k`, the kNN provenance on `GPUSpatialWeights`), and `GPU_JACQUEZ_MAXIMUM_K` kept the letter.

"Contributor" appears 2,108 times in `docs/api`. It is the right word for an author and a poor first word for a caller, who is looking for an analysis and then choosing how to run it.

## Disagreements and the lead's call

- **The package root.** `src/index.ts` is one line that re-exports `computation-record`, so `import … from '@luma-contributors/analysis'` offers 97 recorder names and no analysis. The surface report proposed giving the root the catalog's task search. Its verifier rejected that: the README documents the alias, convention c12 recommended keeping it, nothing in the repository imports from the root, and the search reaches 66 modules against 32. Two other reports would keep it. The lead's view: the evidence does not support the specific replacement, and it does not support the alias either, since a root that no code imports serves nobody. It is the most visible name in the API and it will be fixed by the first publication. A decision for the maintainer, listed below.
- **Descriptors beside the class.** The catalog report proposed a sibling-descriptor pilot for the splat chain; its verifier deferred it because the one demonstrated omission (a conditional input on depth variance) would not have been caught by moving the record. The lead keeps the diagnosis of section 1 and moves the pilot to where two copies are executed and can be tested against each other: the operation forms.
- **Decomposing large classes.** Proposed for sixteen classes, deferred by the verifiers for fifteen. Deferred.
- **A 60-line contract.** Rejected by its verifier as a number without a reason. Agreed; move checker mechanics out as pages are edited.
- **Removing the compatibility lowering callback.** The forms report recommended removal; its verifier noted that the upgrade stream of 2026-11-29 deliberately kept direct invocation and that the no-alias rule of 2026-11-20 governs renames, not this. The teaching material must change either way. Whether the callback survives publication is the maintainer's decision.
- **Parameter layout identity (PRO-03), a fitting entry point (SUR-04), a pre-alpha journey rehearsal (FRM-20), renaming `GPUSplatToMesh` (VOC-04).** Each deferred by its verifier for want of a caller that has been hurt. Accepted, except that the rename is listed below among the names that are cheap only now.

## Defects noticed in passing

Nobody was looking for these. Reviewers and verifiers reported them with lines; the lead executed items 1 and 2 and re-read item 5 and the catalog and documentation items in source. None was run on a device. "Class" refers to sections 1 to 3.

| # | Where | What goes wrong | Class |
| ---: | --- | --- | --- |
| 1 | `getGPURasterConditionalParameterValues`, `getGPURasterArithmeticParameterValues` | The key check uses `in` on a plain object, so `comparison: 'toString'` passes and the operation code is written as NaN. Executed. | packer |
| 2 | `getGPUAffineTransformParameterValues` | `translate: [1e40, 0]` passes `Number.isFinite` and is written as float32 `Infinity`. Executed. | packer |
| 3 | `getGPUClassBreaksParameterValues` | `standardDeviationInterval: 1e39` is written as `Infinity`. Executed by the reviewer. | packer |
| 4 | Point-cloud ground packer | Radii out of order (`[2, 1]`) give a negative packed threshold; the constructor rejects that order, the public packer does not. | packer |
| 5 | Lens formula specs for Mantel and HDBSCAN | They read source files the contributors no longer call (`mantel-inference-publication.ts`, the older HDBSCAN kernel file), so the checks pass against dead code. | dead code |
| 6 | Mantel API guide | Says the CPU twin compares published float32 correlations; it compares float64 and then rounds, which changes exceedance counts. | docs |
| 7 | Neighbourhood summary operation pair | With `uint32` values and no `valuesFormat`, the GPU form accepts and the CPU form rejects. | two forms |
| 8 | Local-frame projection operation pair | The GPU form's format is an unchecked type argument; the CPU form rejects a mismatch the GPU form runs. Both close over the caller's live props. | two forms, snapshot |
| 9 | Points-in-polygons choropleth operation | `Object.entries(output)` declares any extra key as an output; nothing writes it and the CPU form returns `undefined` for it. | two forms |
| 10 | Terrain stream order operation | Declares every key of `output.status`; the GPU factory resolves three. An extra key is declared and never written. | two forms |
| 11 | Population alignment CPU operation | Declares outputs from the construction-time `targetCount`, then tests the caller's live `targetCount` at execution. | snapshot |
| 12 | Network Louvain operation pair | Sizes `objectiveTrace` at construction, then spreads the caller's live props in the deferred factory. | snapshot |
| 13 | `GPUTerrainDerivatives` | `requiredHalo` is cached from the border mode; node declaration reads the live border mode. | snapshot |
| 14 | `GPURasterTexture` | Bin boundaries captured; histogram sized from live `props.levels`. | snapshot |
| 15 | `GPUPointCloudFeatures`, `GPUDatumGridTransform` | A retained `viewpoint` tuple is interpolated into WGSL; grids are copied and then the originals validated. | snapshot |
| 16 | `GPUPointCloudNeighborhoods` | Retains the caller's `grid` and `supportBounds`; lowering rereads them for the unsupported-query bit. | snapshot |
| 17 | Raster HANTS and COLD, packed input | The chunk planner returns the original props; the column count is derived after validation from the live object. | snapshot |
| 18 | Terrain flow distance (contributor and both forms) | Rounds are budgeted from `maximumSteps` at construction and recomputed at lowering; the CPU callback publishes under the live output name. | snapshot |
| 19 | Network snapping capacity helper | Returns 12,582,912 edges for a 192 MiB binding; the leaf count rounds up to a power of two, so the largest that fits is 8,388,608. | limits |
| 20 | Network centrality continuation | The submission helper has no `finally`; an encode failure leaves the encoder undestroyed. | lifetime |
| 21 | `GPUComputationRecorder` | Records a node's annotation before the graph checks for a duplicate ID; a rejected add leaves the second annotation on the first node. | recorder |
| 22 | `createWGSLKernelNode` preflight | An explicit workgroup size above the device's per-workgroup limit is not rejected at declaration; the chunk builder checks it. Device result unverified. | kernel builder |
| 23 | `GPUSplatTSDFFusion` | With `reset: true` and an invalid live `truncation` or `maximumWeight`, the volume is cleared, integration returns early and no status says why. Source trace, unverified. | status |
| 24 | `snapshotRasterBand` | Copies seven properties and omits `verticalDatum`; the drainage recipe calls it on the incoming elevation. | handoff |
| 25 | Catalog records | `GPUSplatDepthVariance` omits its conditional `splat-scene` input; `GPUClassBreaks` is source-sized; every fitting helper lists a `summary` output it does not have; ring assembly is marked proven for `GPUGeneratedGeometryPort` while its `sourceIds` hold groups; `aggregateInteger64OnGpu` cites a Node spec that tests the CPU reference; the two form tables disagree on whether Max-P's `evidence` is optional. | catalog |
| 26 | Website catalog | The alternative-routes card calls `lengths` a hop count (the oracle gives 3 for a two-hop route); NDWI and NBR cards promise `[-1, 1]` though clamping is opt-in; voxel-to-mesh is typed cells to polygons; three operators have `outputs: []`; OPTICS operation forms are omitted by a filename rule. | website |
| 27 | Contributor contract, roadmap STD-11, `CHANGELOG.md` | Promise `recipe.packedStatus` on population alignment; the result has no such property and a spec asserts its absence. | docs |
| 28 | Showcase snippet checker | Accepts any analysis subpath with a `src/<subpath>/index.ts`, so `splat-analysis/operations` passes though the manifest does not export it. | tooling |
| 29 | Four public signatures | `CPUMaximumInscribedCircleOperationProps` and three regression reader status types are used by exported functions and exported from no entry point. | surface |
| 30 | Showcase drive-time catchments scene | Caps the search at 64 rounds, discards the recipe result and publishes a served population without reading convergence; the lens for the same recipe checks it. | consumer |

## Keep

- `getCommandNodes(graph)` on a class, caller-owned views, explicit submission and readback. A class gives a place to validate, expose limits and a plan, and own prepared state; a function would migrate hundreds of callers and settle nothing.
- The adapter as the seam between `GPUCommandGraph` and `GPUGraph`. Making every contributor a logical operation would impose names and planner restrictions on callers who already hold physical views.
- Named scalar status with distinct causes (`overflow`, `candidateOverflow`, `iterationLimitReached`, `complete`), free to alias one allocation.
- Family entry points, the family import order and its spec, and qualified catalog identity.
- Producer, operation form and CPU twin in one directory, and CPU twins that are independent algorithms in float64 with their differences documented.
- One kernel builder; chunk planning separate from allocation; the fixed-point accumulator and Philox registry with their stated preconditions.
- The discriminated unions adopted on 2026-11-20 (geometry orientation, distance-field seeds, derivative outputs, forest inputs) as the model for PRO-05.
- The `GPU` prefix; unit suffixes for fixed units; reference-library names where the reference defines the calculation.
- The splat reference page as the operator template, and the kriging compatibility table as the model for families of variants.
- `testing` as private workspace support, excluded from the package.

## Plan

The rows are in the roadmap as DR-01 to DR-18. Size: S under a day, M days, L weeks.

| Group | What | Size | Breaking |
| --- | --- | --- | --- |
| **A. Correct what is wrong** | DR-01 Stop teaching the bypassed lowering registration; correct `packedStatus` and "one packed chunk" | S | no |
| | DR-02 Fix the defects above, each with a test that fails first | M | no |
| | DR-03 Catalog and website corrections (items 25, 26; unaudited `scale` to `unknown`; the reference destination) | M | query results change |
| | DR-04 Point the lens formula specs at live code; delete the unused Mantel publisher and dead HDBSCAN factories | S | no |
| **B. Remove the silent mechanisms** | DR-05 Shader routes by explicit parameters, not text replacement | S then M | no |
| | DR-06 A snapshot type that states what was copied; mutation fixtures at the named sites | M | no |
| | DR-07 Kernel builder captures its descriptors once and publishes `kernel` metadata | M | no |
| | DR-08 Operation adapter without the upstream internal call | M | no |
| | DR-09 Break the core import cycle; one buffer-identity helper; no value import from computation into advice | S | no |
| **C. One contract, one owner (pilots)** | DR-10 One captured port plan for the two graph forms of four operations; checked input getter; unknown output keys rejected | M | no |
| | DR-11 Readable results at four handoffs; generated-geometry provenance (`sourceFeatureRows` against `sourceFeatureIds`) | M each | provenance rename only |
| | DR-12 A successor query that names ports, for one splat chain | M | no |
| **D. Cheap only before publication** | DR-13 Names: section 7's list | S to M | yes |
| | DR-14 Surface: no star on implementation files (splat first); state the experimental status in the README; the two Arrow import lines | M | withdrawn names |
| | DR-15 Decide the root entry, the catalog subpath, and which "legacy" paths survive | S once decided | yes |
| **E. Finding things** | DR-16 Generated map from export to file, specs and reference; rename the four files whose class was renamed | S to M | no |
| | DR-17 One complete structured-error boundary (network topology) | S | no |
| | DR-18 A model page and glossary; a reference target per operator; label parameter tables; research index rows | M | no |

Order: A and B first, since they change no contract and remove known hazards. DR-10 next, because its result decides how far section 1 should go. D before any publication. E as pages and directories are touched.

**Not now.** A descriptor framework or generated operation forms across all 129 pairs; moving test trees; subdividing `gpu-spatial-analysis` or `splat-analysis/operations`; decomposing large classes ahead of a change to them; a line limit; migrating 247 packers to the schema; converting 3,086 throw sites; per-declaration stability tags; a second catalog hierarchy.

## Decisions for the maintainer

1. **What does the package root export?** Today, the computation recorder. Options: keep it and accept that permanently; export the catalog lookup (find an operation); export nothing useful and document family imports only. Recommended: decide together with question 2, since both ask where the one package-wide thing lives.
2. **Is `@luma-contributors/analysis/gpu-spatial-analysis/ontology` the published address of the catalog for every family?** It was consolidated there on 2026-11-20 (ENT-10, 73 imports migrated). A shorter subpath such as `./catalog` costs the same migration again, and nothing after publication. Recommended: rename before the alpha.
3. **Do compatibility paths with no external caller survive publication?** The lowering callback and its registration key, the one-argument operation getter, migration diagnostics for removed props, "Compatibility URLs". Recommended: keep only what committed lens records and scenario IDs read; remove the rest under the rule of 2026-11-20.
4. **Is catalog compatibility meant to wire operators together, or to suggest plausible analyses?** The docs say hints; the website uses it as next steps. The answer sets the scope of DR-12.
5. **Are default node IDs and node order a compatibility surface?** Specs assert both and lens records store IDs. An explicit answer sets the acceptance test for every private refactor in group B.
6. **For a statistic over a simplified or filtered scene, is the population the retained rows or the original?** That decides which upstream evidence a consumer must carry (PRT-02).
7. **Is authoring contributors outside this repository a goal for the alpha?** If not, `createWGSLKernelNode` and the validators need not carry compatibility commitments beyond lenses and kepler, and `analysis-core` can be described as internal-facing.
8. **Which of the names in section 7 change?** They are small and they are the ones that end up in downstream schemas.

## Limits of this review

- Nothing was compiled, tested or run on a GPU. Item 23 and the device consequences of items 13 to 18 and 22 are source traces.
- Counts are syntactic. Where two reports count the same thing differently (producers 531, 532, 535 or 536; unchecked getters 1,386, 1,423 or 1,446) the difference is in what was included, and each report says.
- No reviewer read all of its scope. Each area file lists what was read in full, sampled and not opened. The four code-quality reports each read at least fourteen files in full, out of several hundred in scope.
- Clone and dead-export measurements are screening results. 541 of 2,628 explicitly exported declarations in the statistics scope have no importer found outside their file; that is a queue to inspect, and public types are legitimately in it.
- Reviewers and verifiers were the same model family and the verifiers shared a brief that asked for the case against. Their conservatism is a property of that brief as much as of the code; the lead's own checks covered the items listed under Method.
- Another session was editing and committing the tree during the review. Line numbers are those of the afternoon of 2026-11-30 and should match `394482bd7` closely, not exactly.
