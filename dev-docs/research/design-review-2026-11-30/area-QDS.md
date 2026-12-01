# Area QDS: Dataframe, point cloud, Gaussian splats and geospatial implementation

## What was read

I reviewed the working tree. The census covers all **288 TypeScript files and 91,325 lines** in the four assigned directories. I ran source-text scans and `ts.createSourceFile` only. I did not run a compiler, test, build, gate, GPU workload or network request. Runtime consequences identified from source are marked **UNVERIFIED**.

The full-file reading set included the following. Filenames below are unique within the four directories unless otherwise qualified.

| Selection | Files |
|---|---|
| Four largest files containing a class declaration | `gpu-key-join.ts`, `gpu-class-breaks.ts`, `gpu-point-pattern-indices.ts`, `gpu-composite-score.ts` |
| Four files around the median of all source files | `cpu-variogram-model-fit-operation.ts`, `splat-contribution-nodes.ts`, `gpu-time-words-relative.ts`, `splat-simplify-publish.ts` |
| Four around the median of class-bearing files | `gpu-pointcloud-features.ts`, `gpu-splat-to-mesh.ts`, `gpu-pointcloud-ground.ts`, `gpu-bivariate-classification.ts` |
| Newest work | `gpu-splat-frame.ts`, `gpu-splat-sky-view-factor.ts`, `gpu-splat-solar-exposure.ts`. `git ls-files --others --exclude-standard -- modules/analysis/src/splat-analysis` lists the entire family. These are three untracked additions, with no defensible Git ordering among them. |
| Three GPU operation and CPU twin pairs | `gpu-class-breaks-operation.ts` and `cpu-class-breaks-operation.ts`, `gpu-column-quantiles-operation.ts` and `cpu-column-quantiles-operation.ts`, `gpu-inequality-operation.ts` and `cpu-inequality-operation.ts` |
| Additional geospatial contributor | `gpu-datum-grid-transform.ts` |

I sampled the remaining implementations by following the calls behind the findings, especially the composite and ray walks, frame and neighbor ports, chunk validation, camera packing, variograms and operation descriptors. I opened five GPU specs, identified under **Keep**. I consulted the supplied repository instructions, contributor contract and walkthrough, November 17 and 19 syntheses, November 20 decisions, convention register and coherence index, especially `f07-dataframe-pointcloud`, `c09-forms-parity`, `c11-types` and `c15-lifecycle-reuse`. I checked the splat design, luma 10 optimal-use review and roadmap against the proposed changes. I did not individually read every shader, catalog record, test or downstream application.

## Census

Here and below, **D**, **P**, **S** and **G** mean `modules/analysis/src/{dataframe-analysis,pointcloud-analysis,splat-analysis,geospatial-analysis}` respectively. Basenames with line numbers identify the source file within those roots.

| Measure | D | P | S | G |
|---|---:|---:|---:|---:|
| Files / physical lines | 162 / 46,815 | 31 / 7,843 | 87 / 35,421 | 8 / 1,246 |
| File lines, min / p25 / median / p75 / max | 6 / 76 / 166 / 379 / 1,419 | 4 / 56 / 115 / 411 / 752 | 5 / 248 / 377 / 541 / 1,559 | 4 / 4 / 7 / 165 / 556 |
| Functions with bodies | 884 | 199 | 552 | 38 |
| Function lines, median / p90 / max | 8 / 100 / 826 | 7 / 102 / 284 | 8 / 124 / 528 | 7 / 77 / 261 |
| Lines in templates containing `fn ` or `@compute` / remaining lines | 2,828 / 43,987 | 105 / 7,738 | 4,088 / 31,333 | 87 / 1,159 |
| Direct `createWGSLKernelNode` call sites, all files | 210 | 2 | 143 | 2 |
| Type assertions, including `as const` / non-null assertions | 292 / 63 | 54 / 13 | 215 / 18 | 12 / 2 |
| `@internal` / whole word `legacy`, case-insensitive | 170 / 46 | 11 / 0 | 134 / 0 | 0 / 0 |
| Constructor validation lines, min / p25 / median / p75 / max | 0 / 11 / 29 / 44 / 107 | 8 / 50 / 88 / 103 / 133 | 11 / 38 / 44 / 61 / 100 | 56 / 56 / 56 / 56 / 92 |

**Counting method.** I enumerated `rg --files modules/analysis/src/{dataframe-analysis,pointcloud-analysis,splat-analysis,geospatial-analysis} -g '*.ts'`. The Node census used the local TypeScript package and this traversal. Percentiles select sorted element `floor((n-1)*p)`. Thus the reported median for two geospatial classes is the lower observation.

```js
const source = ts.createSourceFile(file, text, ts.ScriptTarget.Latest, true);
const line = offset => source.getLineAndCharacterOfPosition(offset).line + 1;
const span = node => line(node.end - 1) - line(node.getStart(source)) + 1;
function visit(node) {
  if (ts.isFunctionLike(node) && node.body) functions.push([file, line(node.getStart()), span(node)]);
  if (ts.isCallExpression(node) && node.expression.getText(source) === 'createWGSLKernelNode') kernels++;
  if (ts.isAsExpression(node) || ts.isTypeAssertionExpression(node)) assertions++;
  if (ts.isNonNullExpression(node)) nonNull++;
  ts.forEachChild(node, visit);
}
```

Physical lines count newline characters. Template counts union the inclusive source lines of qualifying template expressions and no-substitution literals. Validation counts union the source lines of calls inside each constructor whose callee text starts with `validate`, `assert`, `require` or `ensure`. They omit hand-written `if`/`throw` checks and the bodies of delegated validators. File tags use `/@internal\b/g` and `/\blegacy\b/gi`. Nested functions count in their enclosing function’s span and also have their own entry.

**Kernel sites per class file.** The histogram below uses the same AST call predicate, including generic calls. Each cell is `sites × files`. This measures where declaration code lives. A zero can represent an entire GPU pipeline behind a family helper.

| Family | Histogram |
|---|---|
| D | 0×29, 1×2, 2×2, 3×3, 4×2, 5×1, 6×1, 7×4, 9×1, 10×1, 12×1, 13×1 |
| P | 0×11, 1×1 |
| S | 0×24, 1×4, 2×1, 3×3, 4×1 |
| G | 1×2 |

The requested WGSL heuristic particularly undercounts point cloud. Its wrapper accepts bodies starting directly with `let`, `if` or `write…`. Adding templates marked `/* wgsl */` and literal template properties named `body`, `declarations`, `initialize`, `visit` or `finish` increases the counts to **8,494 / 444 / 9,297 / 144**. Neither measure separates every shader line from TypeScript. Similarly, `rg -o '\bas const\b'` accounts for **198 / 24 / 183 / 7** of the assertion spellings. Counting every assertion as a loss of type safety would misidentify the newest family.

**Exports without an observed importer.** I parsed static named imports, including type imports and aliases, and direct `namespace.member` accesses in the files selected by `rg --files -g '*.ts' -g '*.tsx' -g '*.js' -g '*.mjs' -g '*.cjs'`. I followed relative source modules, family package entries and barrel re-exports to declarations. A barrel re-export itself earns no use. Public totals use the lead’s `census.cjs` and `exports.json`.

| Family | Directly exported declarations with no observed import / all | Public entry names with no observed import / all | Public capitals with no observed import |
|---|---:|---:|---:|
| D | 104 / 676 | 65 / 448 | 14 |
| P | 42 / 174 | 42 / 147 | 13 |
| S | 90 / 570 | 80 / 425 | 15 |
| G | 4 / 15 | 4 / 15 | 1 |

These are static import counts. Computed lookups, namespace enumeration, documentation, dynamic imports and uses through unrecognized forwarding modules can escape the scan. A defining module can use its own exported constant extensively. **Whether a zero-import name is disposable is UNVERIFIED.**

**Twenty longest functions and methods**, sorted by the `span` function above. `commands` denotes `getCommandNodes`.

| File and first line | Function | Lines | File and first line | Function | Lines |
|---|---|---:|---|---|---:|
| `natural-breaks-nodes:594` | `getRefinementNodes` | 826 | `splat-clustering-nodes:66` | `getSplatClusteringNodes` | 478 |
| `gpu-key-join:598` | commands | 771 | `column-quantiles-nodes:104` | `getColumnQuantileNodes` | 464 |
| `gpu-point-pattern-indices:482` | commands | 663 | `gpu-spatial-correlogram:387` | commands | 462 |
| `gpu-composite-score:286` | commands | 584 | `gpu-temporal-reduction:338` | commands | 447 |
| `gpu-class-breaks:408` | commands | 564 | `variogram-model-fit-nodes:87` | `getParallelVariogramModelFitNodes` | 441 |
| `space-time-k-function-nodes:351` | `createSpaceTimeKNodes` | 541 | `splat-voxel-merge-nodes:369` | `getMergeFitNodes` | 403 |
| `group-statistics-moments:137` | `getColumnReductionNodes` | 532 | `gpu-group-statistics:390` | constructor | 400 |
| `splat-outlier-nodes:113` | `getSplatOutlierNodes` | 528 | `natural-breaks-nodes:182` | `getNaturalBreaksNodes` | 394 |
| `gpu-ripley-distance-functions:293` | commands | 514 | `monotone-natural-breaks-nodes:43` | `getMonotoneNaturalBreaksNodes` | 390 |
| `gpu-ripley-envelope:303` | commands | 481 | `gpu-splat-to-point-cloud-nodes:116` | `getSplatToPointCloudNodes` | 376 |

The same predicate found **114 functions over 150 lines**. For reproducibility, these are all remaining occurrences as `basename first-line/length`. This includes constructors, local functions and node factories.

```text
gpu-calendar-buckets 256/177         class-breaks-kernels 182/206
class-breaks-planning 198/252        cpu-class-breaks-operation 144/178
exact-natural-breaks-nodes 40/262    gpu-bivariate-classification 248/210
gpu-class-breaks 1068/195            gpu-color-scale 281/195
natural-breaks-nodes 240/318         column-profile-kernels 381/363 948/159
gpu-column-profile 175/168           gpu-inequality 317/341
inequality-gini-gaps 39/227          inequality-lorenz-prefix 49/164
inequality-parallel-statistics 37/257  inequality-wgsl 110/182
forest-model 326/151                 gpu-forest-inference 153/233 404/279
gpu-group-statistics 877/228         group-statistics-order 70/309
group-statistics-sort 110/341        group-statistics-tiled 27/333
gpu-key-join 226/370                 coregionalization-fit-nodes 22/311
cpu-coregionalization-fit-operation 59/187   cpu-space-time-diggle-test-operation 126/204
empirical-variogram-nodes 43/278     gpu-marked-point-statistics 405/271
gpu-ripley 248/285                   gpu-space-time-diggle-test 426/373
gpu-variogram 365/295                pair-histogram 162/205
pair-statistics-grid 380/310         space-time-variogram-model 634/237
gpu-period-index 304/172             gpu-temporal-reduction 177/159
gpu-time-window-filter 210/269       time-window-classify-node 80/153
gpu-value-cube 258/283               gpu-variable-standardization 143/197
gpu-datum-grid-transform 295/261     gpu-point-buffer 221/183
gpu-pointcloud-change 315/170 485/267    gpu-pointcloud-icp 291/163 460/283
gpu-pointcloud-neighborhoods 191/161 352/279    gpu-pointcloud-normal-scale 314/178
gpu-pointcloud-smrf 169/166 335/284  gpu-pointcloud-statistical-filter 196/167
gpu-pointcloud-voxel-merge 111/275 386/197    pointcloud-chunk-kernel-nodes 57/189
gpu-splat-attribute-raster 226/342   gpu-splat-change-detection 299/176
gpu-splat-contribution 194/201       gpu-splat-cross-section 346/198
gpu-splat-density 374/290            gpu-splat-depth-to-point-cloud-nodes 212/254
gpu-splat-depth-to-point-cloud 275/306   gpu-splat-depth-variance 295/159
gpu-splat-depth 261/237              gpu-splat-elevation-profile 449/292
gpu-splat-normals 331/202            gpu-splat-principal-axes 423/210
gpu-splat-selection 372/216          gpu-splat-shape-statistics 394/236
gpu-splat-simplify 329/238           gpu-splat-to-dsm 224/166
gpu-splat-to-mesh 216/151            gpu-splat-tsdf-fusion-nodes 94/291
gpu-splat-tsdf-fusion 237/196        gpu-splat-viewshed 260/210 472/271
gpu-splat-voxel-merge 267/168        splat-composite-nodes 383/329
splat-depth-variance-nodes 128/316   splat-direction-transmittance-nodes 175/244 424/286
splat-outlier-nodes 642/178          splat-overlap-nodes 54/267
splat-ray-walk-nodes 324/232 558/283 1369/165   splat-simplify-fit 49/323
splat-simplify-keys 69/180           splat-simplify-nodes 49/178
splat-simplify-publish 25/223        splat-voxel-merge-nodes 71/297
splat-voxel-nodes 173/323
```

## Assessment

Keep caller-owned views, `getCommandNodes(graph)`, named limits, pure CPU twins and independent numerical references. The strongest contributors state what a row means, what changes between submissions and which status certifies the result. The newest family generally does this better than the older dataframe files. It also reuses core substantially: `rg -l '../../analysis-core/' modules/analysis/src/splat-analysis -g '*.ts' | wc -l` gives **78 of 87 files**.

The most important change is to **give each shared physical contract one owner**. Today a point-cloud producer owns neighbor status bits while splat consumers transcribe them. A camera packer and several shaders own the same offsets independently. Some contributors reconstruct fake graph vectors to express a validation rule that core already supports. Others forbid sharing an allocation even when two outputs are published separately. These issues reach callers and maintainers through ordinary, supported operations.

File size alone is a poor guide. The largest splat file contains one ray traversal with identifiable numerical stages. A much shorter CPU operation constructs a GPU operation solely to validate names. I would fix that dependency before splitting the ray walk. I would also preserve the shader oracles and generated-source pins while refactoring. Nothing in this read-only review establishes numerical equivalence after a change.

## Findings

### QDS-01 Output aliasing has several implementations and several caller contracts

- **Dimension** — Interface design. **Weight** — STRUCTURAL. **Who pays** — Caller and contributor author.
- **Evidence** — `S/operations/gpu-splat-frame.ts:275` keys a map by backing buffer and rejects a second output with the message “must use a separate output buffer”. The list at line 363 includes individual status words. `splat-composite-nodes.ts:480` repeats the backing-buffer test. By comparison, `gpu-splat-to-mesh.ts:347` checks all logical destinations, then checks the subsets actually bound together. `analysis-core/kernels/graph-chunk-dispatch.ts:158` documents the difference between logical ranges and aligned co-bound ranges. Older dataframe code at `D/pair-statistics/gpu-variogram.ts:314`, `gpu-spatial-correlogram.ts:333` and `D/column-profile/gpu-column-profile.ts:294` manufactures word views and a synthetic `GraphVectorView` to express separate publication passes.
- **Why it matters** — A caller allocating a status arena cannot assume that nonoverlapping views will be accepted. Frame rejects even different offsets in the same allocation. Mesh can accept some disjoint destinations and applies stricter rules to status views bound together. The lead’s “unless the caller packs them” qualification therefore depends on the contributor. A scalar view alone also does not establish a required number of CPU readbacks.
- **Proposal** — Start with the three dataframe validators. Use `validateDisjointWritableViews(..., {separateDispatches: true})` for logical destinations, then check each actual publication group. Preserve the existing byte-stride, empty-view and graph-identity cases. For frame, normals and composite, inventory co-bound outputs before relaxing any restriction. Add acceptance cases for independently aligned subviews and refusal cases for overlapping binding windows. **M**, nonbreaking for current valid callers. Tests that intentionally pin whole-buffer rejection would migrate only where the admissible domain expands. Estimated **90–160 net host lines removed**, principally synthetic views and repeated buffer maps. No common physical status layout is needed.
- **Known** — **NEW** for the coexistence of these implementations. The previous status review explicitly favored preserving different physical layouts. The luma 10 review’s defect 15 about wrappers sharing a native handle is a separate identity issue.

### QDS-02 Point-cloud neighborhoods should own the interface that splats consume

- **Dimension** — Interface design. **Weight** — STRUCTURAL. **Who pays** — Downstream package and maintainer.
- **Evidence** — `P/operations/gpu-pointcloud-neighborhoods.ts:115` accepts optional `queryRows`. Its status definitions at lines 149–154 distinguish invalid, truncated and unsupported queries. `S/operations/splat-neighbors-port.ts:14` repeats the capacity of 64 from `P/operations/pointcloud-limits.ts:15`. Its documentation correctly requires scene-row order and explains that the output views alone cannot prove it. `gpu-splat-density.ts:68` says “The splat source does not import that family” before defining the producer’s bits again. `splat-outlier-nodes.ts:62` and `splat-clustering-nodes.ts:39` do the same.
- **Why it matters** — Moving a query, changing a status bit or adding a loss cause changes the meaning of an otherwise well-typed buffer. Each splat product currently needs knowledge of the producer to interpret it. A caller who passes only indices, counts and capacity can discard the very information needed to tell whether scene-row order holds.
- **Proposal** — First give the existing capacity and producer flag values one definition in an analysis-owned cross-family contract. Keep current public names and literal types. Then provide a producer-owned accessor carrying the resolved capacity, views, status and row-order declaration. An explicit query map remains a separate case, including an identity map whose contents construction cannot certify. Migrate the splat bridge examples and direct-composition specs to the accessor. **S** for shared constants, **M** for the additive port. Estimated **10–30 duplicated lines removed**. Keep the point-cloud grid and search implementation where they are.
- **Known** — **KNOWN(UDF-03, SPL-10, SPL-12)**. The new evidence is a real cross-family consumer, with careful documentation but independent copies of the producer’s binary contract.

### QDS-03 Separate the composite walk’s validated inputs from its product-specific shader

- **Dimension** — Implementation. **Weight** — STRUCTURAL. **Who pays** — Contributor author.
- **Evidence** — `S/operations/splat-composite-nodes.ts:5` documents a shader-hook language. `visit` can `break` before inclusion or set `stop` after inclusion. Some variables exist only with precise compositing or an ordered walk. At line 148, a single props type combines dispatch kind, walk order, parameter layout, named bindings, additional unbound outputs, atomic outputs and four shader fragments. `gpu-splat-cross-section.ts:315` constructs a `validationPlan` with `finish: ''`. At line 417 it prepares another plan after creating scratch. `gpu-splat-elevation-profile.ts:807` also prepares a plan around graph-owned temporary views. In contrast, `gpu-splat-solar-exposure.ts:348` can emit its stored direction plan directly.
- **Why it matters** — A maintainer adding a depth product needs to know which names are in WGSL scope, which control transfer consumes a candidate and which validation must be repeated after scratch exists. A misspelling in a hook can pass TypeScript. Splitting each caller into a separate traversal would multiply the risk around transparency, early stopping and truncation.
- **Proposal** — Keep one tile walk. Separate constructor-time frame, destination and walk validation from graph-time scratch binding. Give ordered-only capabilities a discriminated plan shape. Start with cross-section and coverage as contrasting clients. Test the hook with an early stop, a break-before-inclusion and a truncated tile. Preserve generated WGSL and existing oracles in the first change. **M**, internal, with an estimated **20–60 lines removed** initially. The larger gain is deleting the empty validation-only product.
- **Known** — **NEW**. SPL-01 deliberately shares the traversal. The issue is how authors extend it now that actual products need temporary outputs.

### QDS-04 Snapshotting is a contract, but the shared helper cannot prove it happened

- **Dimension** — Code quality. **Weight** — SIGNIFICANT. **Who pays** — Caller and maintainer.
- **Evidence** — `analysis-core/kernels/construction-snapshot.ts:8` accepts a subset of keys and returns `Props`, so the return type claims even omitted keys exist. Its copy is shallow by design. `P/operations/gpu-pointcloud-features.ts:163` validates ports before snapshotting at line 175, retains the `viewpoint` tuple through the spread at line 194 and interpolates it into WGSL at line 341. `G/datum-grid-transform/gpu-datum-grid-transform.ts:175` copies grid records and tuples but then validates the original `props.grids` at line 224. A different approach, `D/calendar-buckets/dataframe-constructor-contracts.ts:43`, maintains a recursively interpreted table in which calendar fields, forest predictions and raster bands share metadata keyed by ordinary property names.
- **Why it matters** — Adding a compile-time prop can compile successfully even if capture omits it. A mutable numeric tuple can survive a frozen outer object. Conversely, a forest author has to inspect a calendar module to discover which inherited or non-enumerable fields the forest snapshot preserves. The two problems arise from making the snapshot operation less specific than its callers.
- **Proposal** — Fix the concrete viewpoint and grid cases first. Capture once, copy value tuples, retain GPU view identities and validate the captured object. Pilot a `Pick<Props, Keys[number]>` return type on a narrow internal capture helper. Move nested key lists to the owners of the respective shapes while preserving inherited accessors, proxy behavior and unknown-prop rejection. **S** for the concrete cases, **M** for the helper pilot. Nonbreaking for supported callers. Expect little initial line reduction. Migrate constructor internals and mutation fixtures.
- **Known** — **KNOWN(CORE-08, LIF-04)**. The specific retained tuple, validation order and type-level omission are current evidence. The new splat code generally makes the capture boundary more explicit.

### QDS-05 The camera layout has a writer and many independent readers

- **Dimension** — Implementation. **Weight** — SIGNIFICANT. **Who pays** — Contributor author and maintainer.
- **Evidence** — `S/operations/splat-camera.ts:301` writes scale to words 16–17, principal point to 18–19, clipping to 20–21 and nadir information to 22–23. `gpu-splat-viewshed.ts:615`, `splat-elevation-profile-nodes.ts:207` and `splat-to-dsm-nodes.ts:275` interpret those integers directly. The neighboring frame-record layout already does better: `splat-frame-port.ts:45` names radius word 7 and `splat-composite-nodes.ts:595` interpolates that symbol. The same issue appears in older code. `D/composite-indicators/cpu-inequality-operation.ts:212` explicitly says “no slot constants exist.”
- **Why it matters** — Changing a packer and its closest shader can leave another product compiling and reading a different valid float. A reader investigating a nadir elevation has to reconstruct what `readCamera(23u)` means from another file.
- **Proposal** — Put the camera offsets beside the packer and use those names to generate numeric literals in readers. Keep matrix indexing mathematical. Preserve the existing packed bytes, public length and camera-specific validation. The core parameter schema at `analysis-core/contracts/parameter-schema.ts:27` suits homogeneous scalar parameters, while the camera still needs its transform and precision logic. **S**, nonbreaking. Migrate the named shader readers and check a distinguishing asymmetric camera fixture. Net change likely **0–15 lines added**.
- **Known** — **NEW** for this replicated layout. Earlier packer findings concerned accepted domains, rounding and binding-offset units.

### QDS-06 The four largest classes have identifiable stage boundaries

- **Dimension** — Implementation. **Weight** — SIGNIFICANT. **Who pays** — Maintainer.
- **Evidence and smallest useful changes** — File size, method size and template coverage below come from the census. “Template lines” includes all template literals, even IDs and error messages, so it is an upper estimate of inline shader-template coverage.

| File | What makes it long | First extraction |
|---|---|---|
| `D/key-join/gpu-key-join.ts`, 1,369 lines, 326 template lines | A 370-line constructor captures and checks a configurable lookup. A 771-line method builds stable ordering, unique-key runs, probes, gathers, aggregates and compaction. Local `node()` at 677 hides much of this from a kernel-call grep. | Extract right-key preparation through the probe at 863. Leave left-row publication explicit. Move aggregate publication at 990 separately. Preserve generated node IDs. |
| `D/column-classification/gpu-class-breaks.ts`, 1,302 / 394 | One method orchestrates ten numbered steps. Natural-breaks planners already live outside it. The maximum-breaks implementation at 1068 is a distinct sort-and-gap algorithm. | Move maximum breaks beside the existing natural-breaks and quantile factories. Keep the shared scratch plan, method gating and final edge publication visible in the class. |
| `D/pair-statistics/gpu-point-pattern-indices.ts`, 1,145 / 463 | The branch at 546 computes nearest-neighbor/Clark–Evans products. The branch at 844 computes quadrat products. The chi-square WGSL generator starts at 123. | Share the grid preparation and extract those two product stages. Keep the historical source pin on the small-degrees-of-freedom path during the move. |
| `D/composite-indicators/gpu-composite-score.ts`, 1,130 / 512 | Stable means and moments, covariance, rank sorts and principal-component scoring use different scratch lifetimes. Named variants already identify them at 425, 628, 739 and 773. | Extract rank preparation first, then the PCA branch. Keep the shared validity decision, column order and score publication together. |

- **Why it matters** — A change to a rank scaler currently needs a review of covariance bindings and precision-sensitive mean reductions in the same method. The existing node variant names already provide an organizational unit that maps to recorded graphs.
- **Proposal** — Each extraction is **M**, internal, with approximately **zero net lines removed**. Migrate source-path assertions, imports and audit references only when a defining file moves. The public `GPUKeyLookup` rename was carried out, but the filename, family barrel and default graph ID still say `key-join` (`gpu-key-join.ts:157,242`). Renaming the file is cheap. Changing recorded node IDs is a separate compatibility decision.
- **Known** — **NEW** for the decompositions. **KNOWN(UDF-14)** for the lookup name. No scoped class file reaches 1,500 lines. `S/operations/splat-ray-walk-nodes.ts` reaches 1,559, including 757 template lines, but already separates planning, response, initialization, traversal, cell walking and ordered insertion at lines 324, 984, 1152, 1286, 1369 and 1535.

### QDS-07 The largest copies are mostly host setup, not duplicate scientific kernels

- **Dimension** — Code quality. **Weight** — SIGNIFICANT. **Who pays** — Maintainer.
- **Evidence** — I indexed eight consecutive trimmed source lines, required at least 120 characters per seed, excluded seeds containing `import `, extended matches exactly, and ranked file pairs by the union of matched physical lines in the second file. These are the five largest pairs. The counts overlap across pairs and must not be added as a deletion estimate.

| File pair | Matched lines | Example starts | Candidate shared implementation |
|---|---:|---|---|
| Spatial correlogram / variogram | 126 | `gpu-spatial-correlogram.ts:331`, `gpu-variogram.ts:312` | Writable-range and publication validation, then shared pair preflight |
| Ripley distance functions / Ripley | 86 | `gpu-ripley-distance-functions.ts:315`, `gpu-ripley.ts:266` | Resolve and validate study-window bindings |
| Ripley / variogram | 71 | `gpu-ripley.ts:265`, `gpu-variogram.ts:389` | The same study-window preparation, with product-specific outputs left local |
| Bivariate classification / color scale | 58 | `gpu-bivariate-classification.ts:279`, `gpu-color-scale.ts:318` | Counter initialization and chunk binding |
| Space-time Diggle / space-time K | 56 | `gpu-space-time-diggle-test.ts:401`, `gpu-space-time-k-function.ts:317` | Packed terminal format/length checks with per-product requirements |

- **Shader comparison** — I balanced braces around literal WGSL `fn` bodies, stripped line comments and whitespace, normalized parameter and local names by declaration order and hashed with SHA-256. Among **599 matched definitions**, **18** hash groups crossed files. The largest was a six-site finite-vector predicate. Three-site groups included wide-word conversion, lexicographic comparison and `readCamera`. A separate hash of **448 literal `body:` initializers** found just two cross-file groups: the single-line count reset in classification/color scale and the ten-to-eleven-line body in `splat-simplify-nodes.ts:349` / `splat-voxel-merge-nodes.ts:352`. Generated expressions, composed strings and algebraically equivalent rewrites escape this test. Some normalized matches have distinct domain meanings.
- **Why it matters** — Changing study-window ownership currently requires finding repeated view lists and the repeated `graph as unknown as GPUCommandGraph<unknown>` bridge. Conversely, unifying algorithms because both contain a two-word comparison would obscure their semantics.
- **Proposal** — After QDS-01, extract the study-window resolver and its graph-identity check. Preserve per-product capacity and loss semantics. Start with the two Ripley files. **S–M**, internal, estimated **40–90 further lines removed** across the family. Leave exact and approximate classification routes separate. The scan provides no evidence for a broad kernel merger.
- **Known** — **NEW** for these measured clusters. **KNOWN(DUP-01)** already covers the shared indexed cross-variogram route.

### QDS-08 CPU twins sometimes instantiate their GPU counterparts to validate a declaration

- **Dimension** — Implementation. **Weight** — SIGNIFICANT. **Who pays** — Contributor author.
- **Evidence** — `D/column-classification/cpu-column-quantiles-operation.ts:146` executes `new GPUColumnQuantilesOperation(props)` and discards it. It then declares the ports again. `D/pair-statistics/cpu-variogram-model-fit-operation.ts:207` does likewise. The three selected pairs show how much sharing is appropriate; measurements use `wc -l` and the AST function spans above.

| Pair | GPU wrapper / CPU file | CPU mathematics and descriptor evidence |
|---|---:|---|
| Class breaks | 75 / 387 lines | Main computation 178 lines, plus a 50-line natural-edges function. Both wrappers already consume `getClassBreaksOperationPorts`. The CPU uses exact float64 partitions and publishes its own provenance. |
| Column quantiles | 128 / 197 | Main computation 87 lines. GPU lines 65–96 and CPU lines 149–167 independently declare substantially the same port names and shapes. Sorting ordinary arrays and computing exact integer ranks are legitimate CPU work. |
| Inequality | 108 / 331 | Main computation 78 lines plus 132 for income indices. Both wrappers share output selection. CPU lines 283–295 repeat capacity checks performed by `getInequalityOperationOutputs` at GPU lines 35–42. |

- **Why it matters** — A future GPU-only capacity check placed in the quantiles operation constructor could narrow CPU admission. The discarded constructor also makes it harder to tell which validation is intrinsic to quantiles and which belongs to graph lowering.
- **Proposal** — Follow the class-breaks precedent: one internal quantile port declaration plus name validation, used by both wrappers. Keep view checking on GPU resolution and typed-array checking in the CPU function. Apply the same split to variogram fit and remove the duplicate inequality checks. **S–M**, nonbreaking, estimated **35–65 lines removed**. Existing public props, packers, computation functions and CPU/GPU differences remain useful. A general wrapper generator has little demonstrated benefit here.
- **Known** — **KNOWN(c09, November 17 output-layout recommendation)**. The discarded GPU constructor is new implementation evidence.

## Keep

**House style as practised.** Copy gpu-coregionalization-fit.ts (`modules/analysis/src/dataframe-analysis/pair-statistics/gpu-coregionalization-fit.ts:60`). Its public types explain matrix order and status. Its class documentation distinguishes construction-time shape from per-frame contents, names the reference bound and describes the result at budget exhaustion. It snapshots, validates and estimates before declaration. The node factory has a separate numerical responsibility. The walkthrough and real implementation agree on that division.

Across the scope, imports and named limits usually precede settings, packer, output, props and class. The significant variation is what happens after the constructor. `gpu-splat-solar-exposure.ts:270` expresses a product over a reusable directional walk. `gpu-key-join.ts:598` owns the entire sorting, probing, gathering and publication pipeline. Both implement the same contributor interface. The former shares traversal because the ray semantics recur. The latter should retain ownership of stable lookup semantics while delegating its stages.

Construction work in the sampled producers follows dimensions, configured outputs, radii, grids or **chunks**. For example, forest inference iterates `this.chunkPlan.chunks` at `gpu-forest-inference.ts:266`; datum transform copies grid metadata at line 178 and checks each grid at 224. Many tiny chunks can therefore make host work scale with row count indirectly. I found no constructor in the reading set downloading and validating GPU data row by row. The CPU twins’ typed-array loops belong to execution.

**Keep type information through planning.** Upstream `graph-data-view-utils.ts:38` can narrow a view by format. Local `analysis-core/kernels/graph-chunk-dispatch.ts:45` stores each chunk’s views as `Readonly<Record<string, GraphDataView>>`. `P/operations/gpu-pointcloud-ground.ts:345` and `gpu-pointcloud-features.ts:297` consequently reconstruct known formats with assertions. This loss is local. A compatible generic return type for the chunk plan could retain literal keys and formats at these sites. Runtime checks still serve JavaScript and physical-layout validation.

**Keep real public constants.** Grouping the lead’s 164 splat constants by first matching name pattern `PARAMETER_LENGTH`, `STATUS|FLAGS`, `MAXIMUM`, `DEFAULT`, `RECORD`, then remainder yields **33 lengths, 36 status/flag names, 55 maxima, 9 defaults, 9 record names and 22 others**. Caller allocation, interpretation and named refusal limits explain much of the count. Review names by what they promise. One older exceptional export, `GPU_COMPOSITE_SCORE_POWER_ITERATIONS`, describes an explicitly retired algorithm (`composite-score-parameters.ts:29`). The earlier numerical review expressly kept it. The current static scan finds no importer. Retiring that one symbol would be breaking, with a barrel and any export inventory to migrate; it merits an explicit maintainer decision.

**Keep the Gaussian/point distinction.** Center-neighbor indexing and registration already reuse point-cloud work. Ellipsoid support, opacity and covariance genuinely belong to splats. `GPUSplatToMesh` is the clearest boundary case: its public inputs are a scalar field, voxel grid and optional weights (`gpu-splat-to-mesh.ts:98`), and the single-cube spec constructs it directly from them. Describe it in discovery as voxel-field isosurface extraction. Moving or renaming its public class would migrate the catalog, website, tests and packer references. A second independent consumer would justify that decision better than naming symmetry alone.

**Comments worth copying**, quoted from the working tree:

| Explains a choice | Less useful without its historical context |
|---|---|
| `gpu-class-breaks.ts:539` — “One buffer keeps the finish kernel within the default limit of 8 storage buffers per stage.” | `gpu-class-breaks.ts:1211` — “no legacy subtract-first midpoint is evaluated.” |
| `cpu-inequality-operation.ts:55` — “totalWeight - cumulativeWeight can erase a small final weight.” | `gpu-class-breaks.ts:546` — “once the run is done, so the remaining rounds launch nothing (rule 13).” The current contributor-contract section 13 is public surface. |
| `gpu-datum-grid-transform.ts:406` — “The first residual is the grid shift at the input, not an error of the estimate”. | `splat-frame-port.ts:66` — “the named producer tallies used by the reviewed handoffs.” Name the handoffs. |
| `splat-contribution-nodes.ts:92` — “Fixed-point words occupy a dense prefix for the shared adder.” | `time-window-float-range-nodes.ts:17` — “The fingerprinted legacy serial search stays unchanged.” Point to the fixture and the property being protected. |
| `gpu-splat-sky-view-factor.ts:315` — “Rationalize 1 + n.z to retain the grazing cap of a nearly downward surface.” | `gpu-point-pattern-indices.ts:128` — “It stays so that the shader text of that kernel does not change.” The source pin deserves a named owner and test. |

The no-abbreviations rule is strongest at public props. Inside shaders, `df`, `m`, `n`, `a` and `x` occur in probability formulas. Keep conventional mathematical symbols beside their definitions. Prefer `activeQuadratCount` to `m` where a quantity crosses stages (`gpu-point-pattern-indices.ts:1027`). Replacing WGSL intrinsics or documented scientific names would make the code harder to recognize.

**Tests as examples.** I opened these five files under `modules/analysis/test`. Three import the contributor through its public package entry. All expose an actual constructor call. The rigs vary for identifiable reasons.

| Spec | What a second maintainer learns |
|---|---|
| `gpu-pointcloud/gpu-pointcloud-ground-threshold.spec.ts:48` | Public import, shared spatial fixture, hand-worked bumps on either side of a threshold. The best short calling example in the sample. |
| `gpu-splat/gpu-splat-frame.spec.ts:74` | Public import and shared spatial fixture; local fixture constructs parameter buffers and frame destinations, then compares against a CPU reference. |
| `gpu-splat/gpu-splat-solar-exposure.spec.ts:38` | Public import, shared raycast upload utilities and independent ray reference. Shows both a supplied grid and a produced grid. |
| `gpu-dataframe/key-join/gpu-key-join.spec.ts:193` | Source-barrel import, shared low-level helpers and a local graph/scene builder. Useful for variants and two submissions; less direct as an installed-consumer example. |
| `gpu-project/gpu-datum-grid-transform-chunks.spec.ts:112` | Source-barrel import and explicit graph/buffer setup. Especially useful for seeing how split coordinate words and chunked views compose. |

## Top five, in order

Ranked by value relative to migration and regression risk. Line savings are estimates, not measurements of an implemented patch.

1. **Unify writable-range checks in the three dataframe sites**, then examine splat co-binding groups. QDS-01, **M**, 90–160 host lines.
2. **Give point-cloud neighbor status and capacity one definition.** QDS-02, **S** for the first step, 10–30 lines. Add the producer port afterward.
3. **Fix snapshot order and ownership at the demonstrated sites.** QDS-04, **S**, roughly line-neutral. It directly protects validated bindings and generated source.
4. **Remove CPU-to-GPU validation construction.** QDS-08, **S–M**, 35–65 lines. The class-breaks pair is a working model.
5. **Name the packed camera offsets once.** QDS-05, **S**, roughly line-neutral. It reduces change risk in multiple independent readers.

Mechanical checks with a narrow, reviewable scope: flag a discarded `new GPU…Operation` in a CPU twin; detect the synthetic `writable-ranges` vector pattern; flag literal camera-reader offsets after named offsets are introduced; check producer filenames against class names with explicit exceptions for persisted IDs; and add a mutation probe for a statically captured tuple. Report long stage methods and exact clone clusters for review. A hard line limit would penalize an inline shader and an unstructured planner equally.

## Questions for the maintainer

- Should producer-owned ports be the preferred way to cross families when row order or status interpretation depends on producer configuration?
- Are default graph node IDs a persisted compatibility surface? The answer determines whether completing the `GPUKeyLookup` source rename should touch `'key-join'` in traces.
- For splat outputs documented as requiring distinct buffers, is that allocation policy intentional even when publication stages have disjoint bindings?

## Appendix: defects noticed in passing

- **KNOWN(CORE-08, LIF-04), new site, source-confirmed alias; runtime result UNVERIFIED.** `P/operations/gpu-pointcloud-features.ts:194` retains the caller’s `viewpoint` tuple, and line 341 reads it when generating WGSL without a parameter view. Mutating the original tuple after construction can change the generated literal after its values were validated. Copying the tuple before validation addresses the specific departure.