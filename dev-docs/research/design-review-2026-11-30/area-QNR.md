# Area QNR: Network, terrain and raster implementation design

## What was read

I reviewed the working tree on disk. The most valuable change is to **give each operation one owner for its captured settings and port layout**. The CPU and GPU algorithms often deserve separate implementations. Their adapters currently repeat decisions about which fields exist, when they are captured, what a graph port is called, and how many rows it has. The repetition is measurable, and the terrain flow-distance pair shows what happens when one of those decisions is missed.

I parsed all **514 source files** and read the following **17 complete files** for the requested sample. Paths below are relative to `modules/analysis/src`. I use **N** for `gpu-network`, **T** for `gpu-terrain`, and **R** for `raster-analysis`.

| Selection | Files |
|---|---|
| Four largest files containing a class | `N/map-matching/gpu-map-matching.ts`, `T/terrain-illumination/gpu-terrain-horizon.ts`, `R/isolines/gpu-isolines.ts`, `N/network-coarsening/gpu-network-coarsening.ts` |
| Four near the 219-line file median | `N/network-accessibility/network-accessibility-passes.ts` (212), `R/fractional-coverage/raster-fractional-tile-kernel.ts` (219), `R/raster-algebra/local-operations-parameters.ts` (219), `R/remote-sensing/gpu-raster-texture.ts` (217) |
| Three from the newest addition commit | `N/network-coarsening/network-coarsening-publication.ts`, `T/terrain-illumination/terrain-output-selection.ts`, `R/raster-grid/raster-construction-snapshot.ts` |
| Three GPU operation and CPU twin pairs | Both `gpu-` and `cpu-` versions of `N/network-time-geography/network-travel-time-percentiles-operation.ts`, `T/hydrology/terrain-flow-distance-operation.ts`, and `R/cost-distance/cost-distance-path-operation.ts` |

`git ls-files --others --exclude-standard --` on the three directories returned no untracked files. `git log --diff-filter=A --format='%ad %h' --date=short --name-only --` on the same paths placed the newest additions together at `ad6721bf9`, November 21. I chose one per family. The oldest addition commit was `58dd86d85`, November 7, which includes raster texture. These are dates of entry at these paths. They do not date the algorithms.

I also opened five execution specs, the spectral-index contributor and base, the raster time-series planners, and the implementations cited below. I sampled the contributor contract, walkthrough, November 17 and 19 reviews, decision register, coherence reports, luma.gl 10 optimal-use review and implementation record, and roadmap for prior decisions. The remaining 497 files outside the selected full-read set received syntactic coverage, with targeted source reads where cited. I did not audit every shader expression or inspect every consumer. No build, test suite, compiler program, or network request ran. One pure packer was evaluated in memory for the appendix.

## Census

### Size and composition

| Working-tree measure | Network | Terrain | Raster |
|---|---:|---:|---:|
| Files / physical lines | 170 / 56,759 | 123 / 41,115 | 221 / 60,077 |
| File lines, min / Q1 / median / Q3 / p95 / max | 14 / 66 / 192 / 481 / 1,018 / 1,607 | 8 / 114 / 266 / 447 / 888 / 1,577 | 5 / 83 / 196 / 371 / 826 / 1,426 |
| Functions and methods with bodies | 972 | 706 | 1,161 |
| Function lines, min / Q1 / median / Q3 / p95 / max | 1 / 3 / 15 / 51 / 187 / 1,008 | 1 / 3 / 14 / 42 / 184 / 737 | 1 / 3 / 12 / 45 / 164 / 704 |
| Lines in template literals containing `fn` plus whitespace or `@compute` | 1,558 | 2,993 | 3,287 |
| Remaining physical lines | 55,201 | 38,122 | 56,790 |
| Direct `createWGSLKernelNode` calls | 280 | 189 | 278 |
| Type assertions / non-null assertions | 373 / 88 | 269 / 35 | 388 / 149 |
| Literal `@internal` occurrences / whole-word `legacy`, case-insensitive | 247 / 13 | 217 / 1 | 210 / 71 |
| Directly exported declarations / without a detected outside import | 726 / 165 | 625 / 117 | 973 / 276 |

The requested shader measure substantially understates shader authorship. **Network coarsening scores zero WGSL lines by that rule**, yet its class file contains 13 kernel-construction calls and extensive executable shader bodies. The common builder supplies `fn main`. A broader diagnostic counting multiline literals with WGSL functions, scalar types, shader-style declarations or indexed writes found 7,279 / 6,884 / 9,261 lines. That second measure is heuristic. Neither residual is a count of pure host TypeScript.

I used `rg --files modules/analysis/src/{gpu-network,gpu-terrain,raster-analysis} -g '*.ts'` for inventory and a stdin Node script using only `ts.createSourceFile` for syntax. The core counting rules were:

```js
const line = position => source.getLineAndCharacterOfPosition(position).line + 1;
const span = node => line(node.end) - line(node.getStart(source)) + 1;

function visit(node) {
  if (ts.isFunctionLike(node) && node.body) sizes.push(span(node));
  if (ts.isAsExpression(node) || ts.isTypeAssertionExpression(node)) assertions++;
  if (ts.isNonNullExpression(node)) nonNull++;
  if (ts.isCallExpression(node) &&
      node.expression.getText(source) === 'createWGSLKernelNode') kernels++;
  if ((ts.isTemplateExpression(node) || ts.isNoSubstitutionTemplateLiteral(node)) &&
      /\bfn\s+|@compute/.test(node.getText(source))) {
    for (let i = line(node.getStart(source)); i <= line(node.end); i++) shaderLines.add(i);
  }
  ts.forEachChild(node, visit);
}
```

File length was the count of `\n`. Quantiles index sorted values at `floor((n-1)*p)`. Function spans include signatures, comments inside bodies, embedded shaders and nested callbacks. They are unsuitable for summing into total source lines. Text counts used `/@internal\b/g` and `/\blegacy\b/gi`.

For import reach, a separate stdin script scanned the 13,524 files returned by `rg --files` for TS, TSX, JS, JSX, MJS, CJS, MTS and CTS extensions. It followed named aliases, relative modules, analysis package subpaths and barrel re-exports to the defining declaration. It counted named imports and `namespace.member` access from a different file. Forwarding a barrel alone did not count. Dynamic lookup, namespace destructuring, `require`, inline import types and documentation may use additional names. **These are candidates for inspection, not a deletion list.** For example, inferred return types can usefully have an exported name without another source file importing it.

The lead’s public-entry census, produced by `census.cjs`, gives 443 / 424 / 680 public names, including 70 / 93 / 172 capitalized constants and 12 / 27 / 49 `get…ParameterValues` functions. These are different populations from direct source exports. The package maps the three family names at `modules/analysis/package.json:39`, `:44` and `:54`. Raster’s tests use `gpu-raster`; network and terrain retain their source-family names.

### Directory inventory

Each entry is `directory files/lines`, grouped by the parent of every `.ts` file using the inventory and newline count above. `.` denotes files directly in the family root.

```text
Network
. 6/1366; adjacency-matrix 3/844; alternative-routes 4/852; edge-bundling 3/1371
flow-aggregation 12/4283; k-shortest-paths 7/1594; map-matching 7/3509
network-accessibility 11/3563; network-analysis 13/4584; network-centrality 8/3567
network-coarsening 5/1720; network-cost-table 4/1056; network-cost-weights 2/680
network-isochrones 4/2089; network-k-function 3/1271; network-line-graph 3/1000
network-noding 2/962; network-optimization 37/9824; network-point-process 1/14
network-reachability 8/2945; network-statistics 3/1101; network-structure 7/2400
network-subgraph-filter 3/1257; network-time-geography 6/1333; recipes 4/2523
visibility-graph 4/1051

Terrain
. 1/27; geomorphons 2/527; hydrology 28/9605; point-horizon 5/2425
relief-visualization 6/2072; terrain-analysis 8/3037; terrain-curvature 3/993
terrain-decode 3/1370; terrain-features 12/4167; terrain-flow-field 2/256
terrain-illumination 16/7139; terrain-processing 31/7146; topographic-position 6/2351

Raster
. 17/7151; change-detection 4/1049; cost-distance 12/4686; distance-field 4/1620
flow-texture 9/2590; focal-pairs 3/446; fractional-coverage 3/814; isolines 11/3829
lagrangian-diagnostics 5/1350; particle-advection 3/675; polygon-rasterization 4/1461
raster-algebra 13/2772; raster-contrast-equalization 4/673; raster-embeddings 18/4694
raster-grid 7/827; raster-morphology 6/771; raster-patches 5/1526; raster-pyramid 2/731
raster-sampling 6/1861; raster-stretch 3/1095; raster-time-series 38/9136
raster-watershed 3/524; raster-zonal-statistics 13/3404; remote-sensing 18/5293
spectral-filter 3/476; spectral-indices 6/480; vector-field-common 1/143
```

`KNOWN(LR-17)` The current root counts include each family’s barrel and confirm the previously recorded five loose network files and sixteen loose raster files.

### Kernel and validation distribution

Direct kernel calls **per file containing a class that declares `getCommandNodes`** are below, as `calls:number of files`. This counts declaration sites. A loop can schedule a site many times; a class can delegate all its kernels to helpers.

```text
Network  0:6  1:5   2:10  3:6  4:3  6:4  7:2  9:2  10:1  13:3
Terrain  0:4  1:15  2:8   3:8  4:4  6:2  7:1  8:1   9:1  11:1  12:1
Raster   0:33 1:14  2:9   3:3  4:4  5:4  6:2  7:3   8:2   9:2  10:1  11:2  12:1
```

The script selected class declarations by member name, then applied the call counter above to the containing file. In the 42 / 46 / 80 selected files, only 8 / 23 / 27 define an exported `get…ParameterValues` locally. A same-file packer is therefore a weak description of the house style.

For each class declaring `getCommandNodes` with an explicit constructor, I counted the **union of constructor lines** occupied by calls whose callee matched `/^(validate|assert|require)[A-Z]/`. Min / Q1 / median / Q3 / max were **0/25/47/66/156** for 42 network classes, **3/13/20/34/97** for 46 terrain classes and **8/33/47/62/152** for 83 raster classes. This measures visible call text. It excludes hand-written `if`/`throw` checks and the bodies of extracted validators. A low number can mean good delegation.

### Twenty longest functions and methods

The same AST walk, sorted by descending inclusive span, produces this ranking. File stems are unique within the indicated family. `nodes` here means `getCommandNodes`.

| Rank | Function or method | Start | Lines |
|---:|---|---:|---:|
| 1 | N `drive-time-catchment-recipe` · `declareDriveTimeCatchmentRecipe` | 540 | 1,008 |
| 2 | N `gpu-network-coarsening` · nodes | 518 | 879 |
| 3 | N `network-louvain-sparse` · `getSparseNetworkLouvainNodes` | 135 | 861 |
| 4 | N `gpu-map-matching` · nodes | 696 | 792 |
| 5 | N `gpu-network-structure-resilience` · nodes | 80 | 747 |
| 6 | T `terrain-flow-spill-fill` · `createTerrainFlowSpillFillNodes` | 152 | 737 |
| 7 | R `gpu-streamlines` · nodes | 351 | 704 |
| 8 | N `gpu-network-k-function` · nodes | 488 | 687 |
| 9 | N `gpu-network-subgraph-filter` · nodes | 381 | 670 |
| 10 | T `gpu-terrain-spike-repair` · nodes | 323 | 648 |
| 11 | R `gpu-raster-profile` · nodes | 305 | 590 |
| 12 | N `gpu-network-statistics` · nodes | 422 | 584 |
| 13 | N `network-centrality-continuation` · `createCentralityContinuationGraphs` | 103 | 581 |
| 14 | N `gpu-flow-aggregation` · nodes | 680 | 525 |
| 15 | R `gpu-raster-stretch` · nodes | 310 | 519 |
| 16 | T `gpu-profile-peaks` · nodes | 467 | 505 |
| 17 | N `network-flow-push-relabel` · `getNetworkFlowPushRelabelNodes` | 42 | 501 |
| 18 | T `terrain-tiled-boundary` · `createTerrainBoundaryTileNodes` | 42 | 489 |
| 19 | R `gpu-isolines` · `getStitchNodes` | 820 | 488 |
| 20 | N `gpu-network-snapping` · nodes | 389 | 486 |

## Assessment

Network has the clearest named phases and the longest orchestration methods. Terrain puts more of its numerical reasoning beside its shaders. Raster spans the widest range, from small compositions of published luma.gl operations to contributors that implement their own chunk lowering. A second maintainer can usually find the algorithm. Discovering every other place that must change with it is harder.

The typical contributor imports upstream graph types and local validation or kernel helpers, declares limits and port types, resolves and checks construction settings, then declares graph resources and nodes. WGSL enters as declarations, per-invocation bodies and interpolated specialization text. At the small end, raster NBR selects two bands and delegates normalized difference. At the large end, map matching owns candidate search, route lookup, track inference and optional route publication. Their difference in size is justified by the work they perform.

The most important design boundary lies between **the agreement shared by all forms** and **the implementation particular to one form**. Capture of graph names, selected outputs and layout belongs on the shared side. Routing precision, pointer doubling, workgroup reduction and CPU traversal belong with their respective implementations. The current directory structure often groups these correctly. The types and constructors enforce that division less reliably.

## Findings

### QNR-01 A construction snapshot can claim fields it never captured

- **Dimension** — Interface design. **Weight** — STRUCTURAL. **Who pays** — Contributor author and maintainer.
- **Evidence** — `analysis-core/kernels/construction-snapshot.ts:9` accepts `fields: readonly (keyof Props)[]` and returns `Props`. Its implementation freezes `Object.fromEntries(entries)`. `N/network-coarsening/network-coarsening-construction.ts:8` likewise promises complete contributor props. Its input and output field lists omit `labelsComplete`. The outer constructor reads both fields and puts them back at `N/network-coarsening/gpu-network-coarsening.ts:320`. The current writer gets its fields. The helper signature gives the next author no way to discover why the repair exists.
- **Why it matters** — An author adding an optional status field can use it in lowering, see it present in the props type, and overlook its absence from the snapshot. Optional fields make omission particularly easy to compile. The opposite failure also exists. `R/remote-sensing/gpu-raster-texture.ts:89` retains `readonly props`; `:117` captures bin boundaries, while `:177` sizes the shader histogram from live `props.levels`. Changing levels after construction separates the quantizer from its histogram. In the AST walk, 5 / 5 / 26 producer classes have a `readonly props` constructor parameter property. That is a review queue, not a count of demonstrated failures.
- **Proposal** — Pilot a field picker returning `Readonly<Pick<Props, SelectedKey>>` internally. Where the caller promises a **complete** construction snapshot, require a per-field capture policy checked against `keyof Props`, including optional fields. Distinguish graph-view identity, copied metadata and copied arrays. Start with coarsening and texture. Preserve selected getters and discriminated branches. **M**, public signatures preserved. Deletes the outer coarsening repair and makes omission visible at the implementation boundary. Texture callers relying on post-construction mutation would observe the documented construction-time behavior.
- **Known** — `KNOWN(CORE-08, LIF-04)`. Mutable props were already diagnosed. The new evidence is the full-props return type of a partial picker and the compensating code in a reviewed contributor.

### QNR-02 CPU and GPU adapters have three different ways to own one port contract

- **Dimension** — Implementation. **Weight** — STRUCTURAL. **Who pays** — Contributor author and downstream package.
- **Evidence** — The percentile pair shares a descriptor, then copies its settings and nested output list in both constructors. The CPU adapter even constructs a `GPUContributorOperation` whose creation callback throws, solely to obtain validated descriptors. Terrain flow distance constructs the GPU operation inside the CPU constructor and borrows its declarations. Its CPU execute callback still closes over the caller’s `props` for options and destination names. Raster cost-distance path independently snapshots, declares, resolves and republishes the same optional status words. See `N/network-time-geography/{gpu,cpu}-network-travel-time-percentiles-operation.ts:99` and `:159` respectively, `T/hydrology/cpu-terrain-flow-distance-operation.ts:184` and `:196`, and `R/cost-distance/cpu-cost-distance-path-operation.ts:118` and `:169`.
- **Measurement** — Inclusive source spans from the AST walk give the following distinction. The pure CPU spans include validation and output construction, so they are upper bounds on numerical algorithm text.

| Pair | GPU file / CPU file | Pure CPU function | Specifically identifiable adapter work |
|---|---:|---:|---|
| Travel-time percentiles | 192 / 243 | 61 lines, CPU `:90–150` | Two 28-line captures, GPU `:99–126` and CPU `:159–186`. Shared descriptors already occupy GPU `:49–88`. |
| Terrain flow distance | 55 / 215 | 108 lines, CPU `:59–166` | GPU `:29–51` names and binds ports. CPU `:189–195` converts output declarations and `:207–211` rekeys results. |
| Cost-distance path | 107 / 184 | 54 lines, CPU `:38–91` | GPU `:59–78` and CPU `:148–161` describe output lengths and formats. CPU `:169–180` spells out optional publication again. |

- **Why it matters** — Adding a status output requires different knowledge in each family. In terrain, changing `props.output.distance` after construction can change the key returned by the CPU callback while the graph still expects the original name. The actual CPU algorithms merit their own code. Flow distance memoizes downstream paths in float64; the GPU seeds and pointer-doubles at `T/hydrology/gpu-terrain-flow-distance.ts:177` and `:225`. Percentiles reuse the float64 router and the same rank helper. Cost-distance path follows integer predecessors directly.
- **Proposal** — Extract an operation-local pure function that captures options and returns selected ports with logical name, format and length. Consume it from both constructors. Give CPU adapters a small conversion from these descriptors to published `gpuGraph.vector` declarations. Keep explicit callbacks for CPU-only outputs, failure policy and GPU-only caps. **M**, nonbreaking for documented callers. Estimate **70–120 net lines removed across the three pairs**, with migration limited to their implementation and mutation/port-parity fixtures.
- **Known** — `KNOWN(TYP-07, FRM-04; November 17 output-layout proposal)`. The three competing implementations and the CPU placeholder operation narrow the earlier proposal to a concrete pilot.

### QNR-03 Raster time-series chunking loses the type of the object it just constructed

- **Dimension** — Implementation. **Weight** — SIGNIFICANT. **Who pays** — Contributor author.
- **Evidence** — `R/raster-time-series/raster-time-series-chunks.ts:50` takes string paths and widths. `:250` reads paths through `Record<string, unknown>`; `:258` rewrites fields. The COLD monitor describes its rows with keys such as `'output.segmentStatistics'` at `R/raster-time-series/gpu-raster-cold-monitor.ts:319`, then casts the rewritten chunk through `unknown` at `:358`. HANTS repeats that crossing at `R/raster-time-series/gpu-raster-hants.ts:263`. All **nine** `as unknown as` expressions in the three-family AST walk occur in raster time-series files.
- **Why it matters** — A contributor author can rename a nested output without changing its dotted path. The shared planner has the evidence that a chunk is packed, but returns the original props type. Bounds checks and casts then have to be interpreted together to establish what the kernel receives. This is local design debt. Upstream’s graph command operation does use string port names (`node_modules/@luma.gl/graph/dist/gpu-core/gpu-command-operation.d.ts:16`), but it does not require rewriting application props through string paths.
- **Proposal** — Pilot COLD and HANTS with typed selection of cell views and an explicit builder for packed chunk props. Retain the shared topology calculation and the distinction between per-cell fields and shared tables. The other planner already calls the same topology helper at `raster-time-series-chunks-b.ts:87`. **M**, nonbreaking. Remove the two pilot double assertions first. Net line savings are **UNVERIFIED** and could be zero; making the packed type true is the payoff.
- **Known** — `KNOWN(RT-14, RT-112)`. The topology calculation has converged. The remaining casts identify precisely where the implementation still loses the distinction.

### QNR-04 Four large contributors have different natural boundaries

- **Dimension** — Code quality. **Weight** — SIGNIFICANT. **Who pays** — Maintainer.
- **Evidence and proposal** — Each row describes a separate **M**, nonbreaking internal extraction. Existing public names, node IDs, stage order, dispatch geometry and scratch lifetimes should survive each move.

| Class file | What makes it long | Smallest useful extraction |
|---|---|---|
| `N/map-matching/gpu-map-matching.ts`, 1,607 lines | Limits and packer precede the class. A 200-line constructor checks topology, capacity and optional destinations. The 792-line declaration method includes a spatial index, candidate selection, optional cost-table lookup, forward/backward inference and traversed-edge publication. | Extract **candidate indexing and selection**, returning the candidate rows and loss evidence together. The route-table protocol at `:860` and route publication at `:1333` already identify later boundaries. Keep Viterbi body generators with their existing module. |
| `T/terrain-illumination/gpu-terrain-horizon.ts`, 1,577 | Public encoding, direction and sampling helpers; march and sweep; fused and single-sector dispatch; derived sky and openness writers. `getCommandNodes` is 383 lines. Several stages already have names. | Move the march implementation beginning at `:1182` into a sibling. Keep fused and single-sector paths beside the same sampling declarations. Leave route selection and the packed odd-sector restriction at `:760` visible in the coordinator. |
| `R/isolines/gpu-isolines.ts`, 1,426 | A 194-line CPU readback decoder, marching squares, and an optional 488-line polyline stitcher. The latter contains linking, pointer jumping, scans and duplicate compaction. | Move the decoder at `:158` first, re-exporting its current name. Then move stitching at `:820` with its link helpers. Keep the rule about zero-length bridge segments at `:713` visible to both halves. |
| `N/network-coarsening/gpu-network-coarsening.ts`, 1,397 | A single 879-line method plans fixed-point scales, reduces vertices, classifies slots, sorts superedges, accumulates weights and publishes. Kernel bodies, binding lists and feature branches are interleaved. | Extract slot classification at `:948` and sorted segment accumulation at `:1080` as consecutive stages. Pass explicit scratch views and scale words. The existing publication module at `N/network-coarsening/network-coarsening-publication.ts:14` demonstrates the boundary. |

- **Why it matters** — A change to candidate overflow should be reviewable against the candidate-producing stage and its consumers. Today the reviewer follows shared variables across several hundred lines. Just moving WGSL strings out leaves that problem intact.
- **Cost and deletion** — Begin with the independent isolines decoder. Estimate **roughly zero net lines removed** for these moves. Savings would come later from demonstrated duplication. A line ceiling would encourage much less useful edits.
- **Known** — `NEW` for this decomposition. `KNOWN(L10-18)` applies to preserving observable declared work when moving stages.

### QNR-05 The packer and shader can disagree about a word while each remains locally readable

- **Dimension** — Interface design. **Weight** — STRUCTURAL. **Who pays** — Maintainer and callers supplying parameter buffers.
- **Evidence** — `R/raster-algebra/local-operations-parameters.ts:144` assigns operation codes, and `:210` writes the eight parameter slots. `R/raster-algebra/gpu-raster-arithmetic.ts:193` reads the slots, `:204` begins an independent numeric switch, and `:226` reads clamp bounds from offsets six and seven. Conditional has the same split between `local-operations-parameters.ts:114` and `gpu-raster-conditional.ts:231`. Coarsening supplies a useful counterexample with the named summary and scale-word tables in `N/network-coarsening/gpu-network-coarsening.ts:86` and `:253`.
- **Why it matters** — Adding a unary operation can require edits to the code table, shader case, unary threshold and tests. Changing two matching literals can produce a plausible result for one operation while breaking hand-written parameter buffers elsewhere. An independent byte-layout test is valuable precisely because callers can write these buffers without the packer.
- **Proposal** — Reuse the existing arithmetic operation-code map in the shader template and define private named indices for parameter slots. Preserve the byte representation and public constants. Include an independently hand-packed fixture for each operation family touched. **S** for arithmetic, nonbreaking, no caller migration. Deletes the second hand-maintained list of operation numbers. Estimate **zero to ten net lines removed**.
- **Known** — `NEW` for this specific host/shader maintenance issue. The November decisions on public layout names do not require a second definition of their numeric values.

### QNR-06 The largest actionable copies are mostly captures and small domain stages

- **Dimension** — Code quality. **Weight** — SIGNIFICANT. **Who pays** — Maintainer.
- **Evidence** — I compared source lines after trimming, collapsing whitespace and discarding comment-only, punctuation-only and import/export opening lines. A stdin script indexed windows of seven remaining lines across files, extended matching windows in both files, then sorted maximal runs by length. I excluded matches consisting of import members when ranking actionable clusters. The five longest remaining distinct clusters were:

| Matching substantive lines | Physical source spans | Shared core |
|---:|---|---|
| 43 | `R/cost-distance/{cpu,gpu}-raster-walking-cost-operation.ts`, CPU `:242–295`, GPU `:42–95` | Capture geometry, bands, model and status once; validate graph names from the capture. |
| 36 | `T/terrain-analysis/gpu-terrain-viewshed.ts:498–543`, `terrain-sight-line.ts:284–329` | One WGSL snippet for positive-weight bilinear elevation and validity. |
| 28 | `R/raster-watershed/{cpu,gpu}-raster-watershed-segmentation-operation.ts`, CPU `:326–359`, GPU `:32–65` | One watershed operation capture and selected graph-name map. |
| 27 | `N/network-time-geography/{cpu,gpu}-network-travel-time-percentiles-operation.ts`, CPU `:158–187`, GPU `:98–127` | One capture of percentile settings and output names, before backend-specific limits. |
| 27 | `T/terrain-analysis/gpu-terrain-derivatives.ts:302–334`, `T/terrain-illumination/gpu-relief-shading.ts:557–589` | One stage declaring the two published Sobel gradients over the prepared band, including padded border handling. |

- **Shader check** — A second script extracted brace-balanced `fn` bodies and literal `body:` values, stripped comments and whitespace, discarded bodies under 60 normalized characters, and grouped SHA-256 hashes across files. **37 of 535** eligible function occurrences fell in **15** exact cross-file clusters. **6 of 716** literal body occurrences fell in **3** clusters. Renaming identifiers by order of first occurrence while retaining literals and common WGSL operators/built-ins gave **50 in 19** and **24 in 11**, respectively. Those last figures are screening matches. They cannot establish equivalent bindings or behavior. Generated and concatenated bodies are underrepresented.
- **Largest clusters** — Exact matches included `getElevation` in four files, ordered float-key conversion in three, map point loading in three, and `isValidPixel` in three. The longest substantial exact match near the top was the 35-line `sampleElevation` body in two files. The largest identifier-normalized function cluster was nine position-reader occurrences in six files. Sharing every three-line accessor would buy little.
- **Why it matters** — The positive-weight sight-line fix can diverge again if a numerical corner case is repaired in only one copy. Conversely, `R/spectral-indices/raster-spectral-index.ts:48` already over-shares: a generic field list treats every entry except `'method'` and `'soilAdjustment'` as a band. A new scalar setting silently acquires band semantics unless the shared helper knows its name.
- **Proposal** — Extract the visibility sampler first, then capture functions when touching the named pairs. For spectral indices, take an explicit list of band fields separate from scalar settings. **S** per extraction, **M** for the set, nonbreaking. Estimate **130–175 net lines removed** across the five clusters, overlapping QNR-02. Preserve independent CPU algorithms and test oracles.
- **Known** — `KNOWN(URT-02)` for sampling semantics. The matching implementation spans and the other four ranked clusters are new evidence.

### QNR-07 A checked view resolver exists, but these operation files still use the unchecked spelling

- **Dimension** — Interface design. **Weight** — SIGNIFICANT. **Who pays** — Contributor author.
- **Evidence** — `analysis-core/operations/gpu-contributor-operation.ts:81` documents the checked overload and the unchecked one-argument input form. In `gpu-*-operation.ts`, the AST count of `getView` calls with one argument and explicit type arguments was **244 network, 89 terrain and 136 raster**. The count with an explicit second argument was **zero in every family**. There were six additional one-argument calls with inferred types in raster. Examples are `T/hydrology/gpu-terrain-flow-distance-operation.ts:43` and `R/cost-distance/gpu-cost-distance-path-operation.ts:83`. Declared outputs already receive format checks in the bridge; the important migration is inputs.
- **Why it matters** — `getView<'uint32'>('flowDirections')` lets the author state a format independently of the resolved input. A contributor constructor may catch a mistake later. `getView('flowDirections', 'uint32')` makes the local expression’s type follow the runtime check. The installed luma.gl 10 declaration does have a generic string-keyed resolver at `node_modules/@luma.gl/graph/dist/gpu-core/gpu-command-operation.d.ts:11`, but the analysis bridge already supplies the stronger operation.
- **Proposal** — Convert input bindings as the pairs migrate to shared descriptors. Have the checker flag new explicitly typed, one-argument **input** resolutions in family operation files. **S** for the rule and pilot, **M** for all wrappers. No public overload removal or caller migration is necessary. Roughly line-neutral.
- **Known** — `KNOWN(TYP-07)`. The overload landed; adoption in these operation files is the outstanding work.

## Keep

**House style as practised.** Copy `gpu-raster-nbr.ts` (`modules/analysis/src/raster-analysis/spectral-indices/gpu-raster-nbr.ts`) for a contributor expressible through published operations. The props name the physical bands, the constructor captures them, and `addIndexNodes` lets the reader see the operand order and normalized-difference operation together. For a custom kernel, `N/network-accessibility/network-accessibility-passes.ts:126` is the complementary exemplar. Bindings, row domain, workgroup size, declarations and body sit together. Its barrier comment at `:181` explains why an apparently simpler early return would be unsafe.

**Keep construction work proportional to the declaration where possible.** Texture precomputes at most `levels - 1` exact bin boundaries at `R/remote-sensing/gpu-raster-texture.ts:55`; the limit on levels bounds host work. Time-series topology visits fields and chunks at `R/raster-time-series/raster-time-series-cell-topology.ts:63` and `:107`. Terrain horizon is a genuine shape-dependent exception. At `T/terrain-illumination/gpu-terrain-horizon.ts:545`, march builds a schedule bounded by the grid diagonal, radius and growth; sweep uses an empty schedule. `KNOWN(RT-13)` The current limit is visible and materially narrower than constructing the full requested march schedule for both routes. I found no CPU scan of GPU input rows in the selected constructors.

**Keep comments that preserve a decision.** Five examples worth copying are “Unreached entries are +Infinity; an infinite threshold must still reject them” (`N/network-accessibility/network-accessibility-passes.ts:28`); “the first ceiling cannot skip a representable boundary” (`R/remote-sensing/gpu-raster-texture.ts:65`); “An odd sector count with packed unorm16 codes shares words between neighbouring pixels” (`T/terrain-illumination/gpu-terrain-horizon.ts:762`); “it is the bridge that links the neighbouring cells’ chains” (`R/isolines/gpu-isolines.ts:713`); and “together with the scale word of the weights they would bind more storage buffers than a device allows” (`N/network-coarsening/gpu-network-coarsening.ts:1211`).

Five weaker fragments are “review C-13” (`T/geomorphons/gpu-geomorphons.ts:445`), “review C-17” (`T/terrain-features/gpu-terrain-summits.ts:732`), “review C-14” (`T/terrain-illumination/gpu-texture-shading.ts:202`), “review B-09, library rule 11” (`N/network-coarsening/gpu-network-coarsening.ts:654`) and “Unmasked bands previously copied” (`R/raster-zonal-statistics/gpu-raster-zonal-statistics.ts:1255`). Retain the surrounding explanations of current behavior. Historical IDs alone give the reader little leverage. In host code the clearest unnecessary abbreviation is `const {id, props: p} = {id: this.id, props}` followed by `void p` at `N/map-matching/gpu-map-matching.ts:494` and `:654`. Delete the unused alias. The hydrologic rename **was** carried through: the output is `descentTangent`, and the old key gets a migration diagnostic at `T/hydrology/gpu-terrain-hydrologic-indices.ts:97` and `:176`. I found no verified stale public behavior-name mismatch from that rename.

**Keep the independent fixtures; improve the import a reader copies.** All five selected specs construct the actual class. None imports that class through its public package entry. The following line references and counts come from opening the five files under `modules/analysis/test`.

| Spec | What the reader gets |
|---|---|
| `gpu-network/map-matching/gpu-map-matching.spec.ts:20,246,271` | Family sub-barrel import; realistic track setup, optional table, graph compilation and readback; shared GPU utilities plus a substantial local fixture. |
| `gpu-network/network-coarsening/gpu-network-coarsening.spec.ts:14,31,170` | Sub-barrel import, reusable optimization harness and a second local coarsening harness; independent result oracle. |
| `gpu-terrain/terrain-illumination/gpu-terrain-horizon.spec.ts:26,46,572` | Implementation import for horizon, public entry for raster metadata, shared graph utilities and local scenario setup. |
| `gpu-raster/isolines/gpu-isolines.spec.ts:14,45,83` | Direct implementation import and a local harness that shows parameter upload, explicit output allocation and compilation. |
| `gpu-raster/remote-sensing/b7-texture-boundaries.spec.ts:7,10,17` | Direct implementation import; the shared remote-sensing harness makes the input, offset and asserted boundary easy to see. |

Changing the **class import** in a representative execution fixture per family is **S**, nonbreaking and line-neutral. Keep private oracle imports. The public path matters most in the fixture a contributor is likely to copy.

**Newest against oldest.** There is convergence in representing construction intent. The November 21 terrain output-selection type states “at least one selected” in eight lines, and raster’s new snapshot module distinguishes copied coordinate arrays from retained resource identities. Coarsening publication now has a named stage, though its function still takes separate exponent expressions, flags and views. The November 7 raster texture class has excellent numerical comments and still retains mutable props. Age is a poor proxy for numerical care. The newer work more consistently identifies ownership; QNR-01 shows why the types still need to enforce it.

## Top five, in order

| Rank | Refactor by value over risk | Estimated net deletion | Mechanical check |
|---:|---|---:|---|
| 1 | Make capture complete and accurately typed in coarsening and texture | Small, roughly 0–15 lines | Type fixture rejects reads of uncaptured keys. Mutation fixture changes nested metadata while retaining graph-view identity. |
| 2 | Share operation declarations and captures in the three measured pairs | 70–120 lines | Compare declared, resolved and returned selected ports, including CPU-only outputs. |
| 3 | Extract the identical visibility sampler | 35–45 lines | Compare the generated function or exercise both consumers with the same positive-weight fixture. |
| 4 | Use checked input resolution in operation wrappers | Roughly zero | Flag new one-argument generic input resolutions. |
| 5 | Separate isolines readback, then stage the larger contributors one boundary at a time | Roughly zero | Preserve node IDs, ordering, binding access and existing capture signatures through extraction. |

Deletion figures are implementation estimates, **UNVERIFIED** until patches exist. They overlap the clone findings. I would use long-function and clone reports as review aids. A hard line-count gate would penalize a readable shader and could reward moving an opaque body behind an equally opaque helper.

## Questions for the maintainer

1. May a caller depend on the numeric packing of every public parameter buffer? I assumed yes for the arithmetic pilot and would preserve every existing word and operation code.
2. Should all operation forms inherit construction-time capture semantics, including the names used by a CPU callback to publish its result? The contributor contract and the better implementations support that reading.
3. Which existing execution fixture should a contributor copy for each family? Choosing one would give public-entry imports and concise setup a clear home without reorganizing the oracle suites.

## Appendix: defects noticed in passing

**NEW — A prototype property passes raster conditional’s comparison check.** `R/raster-algebra/local-operations-parameters.ts:106` uses `comparison in COMPARISON_CODES`; `:114` assigns the lookup to a float32 slot. I extracted the actual packer body, code-map initializer and `validateParameterTarget` body with `ts.createSourceFile` and evaluated the pure function in memory. With `comparison: 'toString'`, it returned eight words and word zero was `NaN`. This concerns untyped or configuration-driven callers. An own-property check fixes the observed case.

### Complete inventory of functions over 150 lines

There were **189**, from `sizes.filter(item => item.span > 150)` in the AST census. Each entry is the `.ts` file stem followed by **start line / inclusive span**. Multiple entries on a line identify distinct functions, including nested callbacks.

```text
NETWORK
gpu-adjacency-matrix 311/344; gpu-alternative-routes 171/202; gpu-edge-bundling 371/160
gpu-flow-aggregation 344/331,680/525; gpu-kernel-flow-smoothing 193/178,372/258
gpu-map-matched-edge-volumes 128/173,302/159; gpu-network-inhomogeneous-k 235/250
gpu-network-kernel-density 245/236; cpu-k-shortest-paths-operation 72/191
gpu-k-shortest-paths 223/465; cpu-map-matching-operation 281/390
gpu-map-matching-operation 62/171; gpu-map-matching 490/200,696/792
map-matching-search-wgsl 32/203; gpu-network-accessibility 62/182,576/177
gpu-network-cost-matrix 218/250,474/392; gpu-network-snapping 223/159,389/486
cpu-network-path-extraction-operation 104/173; cpu-network-service-areas-operation 75/167
gpu-network-path-extraction-operation 152/155; gpu-network-path-extraction 382/264
gpu-network-service-areas 220/156,381/185; cpu-network-centrality-operation 76/209
gpu-network-centrality 364/296,784/224; network-centrality-continuation 103/581
gpu-network-coarsening 320/163,518/879; network-coarsening-publication 14/173
gpu-network-cost-table 321/278; gpu-network-cost-weights 396/224
gpu-network-isochrones 376/369,751/361; network-isochrones-passes 148/155
gpu-network-k-function 488/687; gpu-network-line-graph 273/443
gpu-network-noding 248/239,489/457; cpu-network-flow-operation 94/270
cpu-network-louvain-operation 64/155; cpu-network-rational-access-operation 70/178
gpu-network-facility-optimization 268/287; gpu-network-flow 377/255
gpu-network-louvain 266/166; network-flow-parallel 149/464
network-flow-push-relabel 42/501; network-louvain-sparse-cpu 21/187
network-louvain-sparse 135/861; network-point-routing-scalable 21/334
prepare-flow-demands 31/159; gpu-network-reachability 321/173,502/289
gpu-network-statistics 422/584; cpu-network-structure-operation 67/164
gpu-network-strongly-connected-components 148/302; gpu-network-structure-resilience 80/747
gpu-network-structure 252/286; gpu-network-subgraph-filter 381/670
gpu-network-potential-path-area 217/206; gpu-network-travel-time-percentiles 222/182
drive-time-catchment-recipe 540/1008; network-scenarios-recipe 83/363
track-quality-recipe 98/226; visibility-graph-integration 22/159
visibility-graph 215/326,542/245

TERRAIN
cpu-terrain-flow-operation 138/191; gpu-terrain-flow 493/174,669/221
gpu-terrain-height-above-drainage 299/155; gpu-terrain-stream-network 187/260
gpu-terrain-stream-order 224/332; terrain-flow-flats 60/412
terrain-flow-routing 61/198,281/173; terrain-flow-spill-fill 152/737
terrain-flow-spill-tree 56/253; terrain-flow-tracing 201/155; terrain-fractional-hand 38/260
gpu-point-horizon-profile 222/167; gpu-point-horizon-visibility 172/178
point-horizon-march 884/384; gpu-terrain-cumulative-viewshed 296/234
gpu-terrain-viewshed 433/184; terrain-sight-line 148/260; gpu-terrain-curvature 531/184
gpu-terrain-spike-repair 323/648; gpu-profile-peaks 467/505
gpu-terrain-peak-snap 326/335; gpu-terrain-summits 318/217,620/208
gpu-relief-shading 486/274,803/164; gpu-solar-irradiance 489/225
gpu-terrain-horizon 468/176,664/383,1221/216; gpu-texture-shading 334/265
terrain-horizon-sweep 575/183; cpu-terrain-breach-operation 71/171
cpu-terrain-catchment-summary-operation 80/195; gpu-terrain-branching-flow 197/185
gpu-terrain-catchment-summary 228/211; gpu-terrain-dem-coregistration 185/366
gpu-terrain-depression-hierarchy 211/201; gpu-terrain-tiled-flow 152/191
terrain-breach-search 23/207; terrain-catchment-reductions 81/165
terrain-depression-activation 18/271; terrain-tiled-boundary 42/489,156/212
terrain-tiled-resident 23/168; gpu-terrain-topographic-position 237/175
gpu-terrain-vector-ruggedness 227/242; gpu-terrain-weiss-landforms 332/194
terrain-summed-area-table 192/194

RASTER
gpu-change-detection 403/471; cpu-cost-distance-operation 92/278
gpu-cost-distance-path 313/159; gpu-cost-distance 341/183,526/419,1010/170
raster-relaxation 775/318; distance-field-kernels 528/244,805/158
gpu-distance-field 275/168; cpu-streamlines-operation 90/258
gpu-line-integral-convolution 203/196; gpu-streamlines 187/162,351/704
raster-fractional-coverage-index 138/357; gpu-raster-fractional-categorical-statistics 441/359
gpu-raster-fractional-coverage 371/169,741/188
gpu-raster-fractional-zonal-distribution 161/164,326/429; gpu-raster-reprojection 368/154
gpu-raster-skeleton 110/182; gpu-raster-walking-cost 322/257
gpu-raster-watershed-segmentation 205/182; cpu-isolines-operation 73/188
gpu-isoband-rings 156/206; gpu-isobands 292/286; gpu-isolines 158/194,550/269,820/488
isobands-wgsl 26/393; gpu-lagrangian-flow-map 382/259; gpu-particle-advection 272/203
gpu-polygon-rasterization 263/474; gpu-raster-join 321/270
gpu-raster-cell-statistics 179/198; gpu-raster-reclassify 178/171; gpu-weighted-overlay 210/218
gpu-raster-contrast-equalization 218/304; gpu-raster-embedding-covariance 133/225
gpu-raster-embedding-zone-mean 237/217; raster-embedding-chunks 241/169
gpu-raster-patch-metrics 236/395; gpu-raster-sieve 160/260; gpu-raster-extrema-pyramid 442/233
gpu-raster-profile 305/590; gpu-raster-stretch 310/519; gpu-raster-cold-monitor 362/276
gpu-raster-phenology-metrics 279/164; gpu-raster-whittaker-smoother 237/212
raster-watershed-forest 30/253; cpu-raster-fractional-zonal-distribution-operation 96/236
gpu-raster-zonal-statistics 471/283,756/429; raster-zonal-fused-statistics 28/174
raster-zonal-reductions 90/305; cpu-raster-region-graph-operation 54/176
gpu-raster-region-graph 269/169,498/245; gpu-raster-registration 266/289
gpu-raster-seasonal-break 107/177; raster-masked-registration 144/272
raster-region-tiles 49/224; seasonal-break-extended 18/182; gpu-raster-spectral-filter 236/159
```