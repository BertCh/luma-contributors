# Is this repository using luma.gl 10.0.0 optimally? (2026-11-30)

A review of the three packages and the two example applications against the published
luma.gl 10.0.0 packages, asking four questions of every area:

- **A.** What local code re-implements something luma.gl publishes, and can it be removed?
- **B.** Where is a published API used at more cost than needed (commands, buffers, shader
  source, compiles, readbacks)?
- **C.** What local code is not geospatial or analytical and belongs upstream?
- **D.** Which local wrappers add nothing over the published API?

## Method and limits

Ten areas were each reviewed by one `gpt-6.2-astra` reviewer and then attacked by a second,
which had to produce a breaking input for every proposed removal or say what it tried. Both
rounds were read-only. The reviewers read source and ran in-memory probes against the installed
public entry points (null-device graph declarations, a CPU interpreter for selected WGSL,
type-level consumer probes under both module formats).

**Nothing in this folder was executed on a GPU, and no suite was run for it.** Node counts are
declared command nodes, byte counts are declared allocations, and shader sizes are generated
source bytes. Speed, driver compile time and physical peak memory are unmeasured. The lead read
both rounds, set the grouping below, and checked three claims directly (the orphan chart kit, the
internal-tagged imports, the published declarations). This file is the review as written; what
was then done about it is in [implementation.md](./implementation.md).

| Area | Scope | Lines reviewed |
| --- | --- | ---: |
| 01 | `analysis-core` and `testing` | 31,847 |
| 02 | `computation-record` and the lenses package | 116,759 |
| 03 | Dataframes, joins, aggregation | 136,254 |
| 04 | `gpu-network` | 56,840 |
| 05 | `raster-analysis` | 60,022 |
| 06 | Terrain, point clouds, splats | 84,352 |
| 07 | Geometry, cells, indexing (51 families) | 147,413 |
| 08 | Spatial statistics (53 directories) | 238,838 |
| 09 | The kepler package and example | 300,614 |
| 10 | Cross-cutting WGSL libraries | spans all of the above |

## Answer

**The packages are not carrying a second copy of luma.gl.** Across about 1.17 million lines, the
removals that survived refutation and that a published API makes possible come to roughly
**380 to 460 lines**, plus **about 5,200 lines of dead code** that no published API is needed
for. No contributor class in any family was found replaceable by a published class. Where a
reviewer proposed a whole-class or whole-file substitution, the refutation produced an input on
which the published operation returns a different result, rejects a graph the local one accepts,
or exceeds a budget the local one meets (see [kept local](#kept-local-with-a-counterexample)).

The larger findings are of three other kinds:

1. **The repository leans on luma.gl exports that upstream marks `@internal`** (nine names, about
   310 import sites). The upstream-first checker does not see this.
2. **Published operations are composed at more cost than needed** in a number of contributors:
   repeated sorts, unneeded gathers and copies, and whole shader modules included for one or two
   functions.
3. **Sixteen defects** turned up while comparing local code with the published behaviour.

## 1. Imports of exports tagged `@internal` upstream

[internal-tagged-imports.txt](./internal-tagged-imports.txt) is the output of
[scripts/internal-census.cjs](./scripts/internal-census.cjs). The names are exported from public
entry points, so `yarn check-upstream-first` passes, but their published declarations carry
`@internal`. They were tagged the same way in alpha.16; this is a standing exposure, not something
the upgrade introduced.

| Name (all from `@luma.gl/graph/gpu-core` except the last) | Importing files | In `modules/*/src` |
| --- | ---: | ---: |
| `getBoundedDispatchLayout` | 95 | 71 |
| `getViewBindingRange` | 65 | 65 |
| `validatePackedUint32View` | 50 | 50 |
| `validatePackedView` | 41 | 40 |
| `getBoundedInvocationIndexSource` | 31 | 7 |
| `doGraphDataViewsOverlap` | 21 | 21 |
| `createTransientVectorView` | 4 | 2 |
| `GPUBoundedDispatchLayout` (type) | 2 | 1 |
| `GPUExpression` (type, `gpu-dataframe`) | 2 | 2 |

`AGENTS.md` forbids `_internal` paths, not `@internal` tags, so no rule is broken as written. The
risk is that upstream removes or changes these in a patch release under the `~10.0.0` peer range.
The reviewers also found the two refutations that depend on it: a proposed "use the public
dispatch helpers" (area 05, finding 12) and "use `GPUScalarFormat`" (area 09, D) were both
refuted because the replacement is tagged internal. Options, in the order `AGENTS.md` gives:

- Use the untagged public equivalent where one exists: `getViewBinding` plus
  `getViewElementOffset` cover part of `getViewBindingRange` (they need a buffer resolver; seven
  handle-only callers have no public route), and `GPUDataFrameAnalyticScalarFormat` is the
  supported spelling of the scalar-format union.
- Ask upstream to drop the tag on the dispatch-layout and packed-view validation helpers, which
  are the building blocks every external kernel author needs. This is one proposal covering six
  names.
- Extend `scripts/check-upstream-first.mjs` to report tagged names against a baseline, so that
  the count can only fall.

## 2. Remove now: dead or duplicated local code

| Item | Lines | Area | Condition |
| --- | ---: | --- | --- |
| Lens chart kit under `modules/lenses/src/computation-views/charts` | 5,060 | 02 | No importer outside its own folder (checked by the lead); the showcase has its own `shell/charts`. One test-selection fixture names `timeline.ts` and needs another path. |
| `pair-histogram-mask.ts` in the lens scenarios | 32 | 02 | No importer and no package entry. |
| Serial time-router kernel that is built and discarded | 98 to 102 | 04 | Removes a construction, not a dispatch. The last-created lookup for the bare node ID changes; pin returned IDs first. |
| `submitTimedLensGraph` forwarder | 12 to 13 | 02 | Five callers already import the analysis helper it forwards to. |
| Second pass of the duplicate physical-buffer check in six network contributors | 8 to 18 | 04 | Both passes give the same indexed diagnostic. |
| `readAllBuffers` in the kepler package | 9 to 13 | 09 | No production reference; only its own test. |
| Duplicate record workload and publication shapes | 3 to 7 | 02 | Keep `GPUComputationWorkload` as a type alias of the published type. |

## 3. Replace with a published API

Ordered by lines removed. "Conditional" means a named test must pass on a GPU first.

| Local code | Published replacement | Lines | Area | Qualification |
| --- | --- | ---: | --- | --- |
| Kepler wide (two-word) sort program | One GPU SQL query, `ORDER BY hi ASC NULLS LAST, lo ASC` | 130 to 160 | 09 | Conditional on row-ID parity in a headless run. At 300,000 rows: 192 nodes in four graphs become 178 in one; physical transient bytes 26.4 MB to 13.2 MB. |
| H3 integer face walk | The published `dggs` face adjustment | 60 to 74 | 07, 10 | Found independently by two areas. Agreed on 7,560 and 2,160 synthetic vertices in a CPU interpreter. |
| Kepler dictionary rank remap kernel | `GPUUint32Gather` over the chunked codes vector | 50 to 60 | 09 | Holds for the one-chunk rank table that exists today. |
| Test WGSL comment stripper | `maskWGSLComments` | 21 to 22 | 01, 10 | Output differs on CR-terminated comments (a storage binding after `//x\r` is counted) and in excerpt text. Accept the published semantics or keep it. |
| Kepler rectangular grid keys | The `GPUGridBinning` coordinate formula | about 13 | 10 | Also a defect: see section 5. |
| Eight kepler picking-colour encoders | deck.gl's exported `picking` module | 10 to 20 | 09, 10 | Local wraps at ID `0x1000000`; deck.gl returns zero. |
| `createParameterArray` format switch | The `@luma.gl/core` typed-array lookup | 11 to 12 | 01 | Same constructors and values for the three declared formats. |
| Fifteen backing-buffer resolvers in the kepler example | The published resolver | 8 to 12 | 09 | Only the four that match exactly. The others return the backing buffer for a `DynamicBuffer` from the other module format, which the published resolver does not. |
| H3 hex-plane and rectangle-corner leaf functions | Functions already in the `dggs` module the shader includes | 11 | 07, 10 | Bodies match after renaming. |
| High-word gather after a wide-key sort | The sorted primary keys the sort already returns | 8 to 10 | 03 | Saves one gather per wide group structure, including every padded tile. |
| Kriging extent copies | Published reduction finalizers writing into the parameter words | 7 to 10 | 08 | |
| `GPUVectorLayerBatch` in the kepler example | `GPUVectorModelBatch<GPUData>` | 5 to 6 | 09 | |
| Run-head count for `uniqueCounts` | Published count aggregation | 5 to 15 | 03 | Unique-only requests; the combined mode route stays. |
| Sampler rank scatter, regionalization offset add | `GPUScatter`, published add | 8 to 11 | 08 | Reported invocations rise from 3 to 256 for three rows; needs the workload contract to accept padded dispatch. |
| Second FFT scratch check | The stats of the successful support query | about 3 | 05 | Keep both uniform checks. |
| Private BigInt splitter | `getDggsUint64Words` | 3 | 03 | Keep the exported `splitBigIntToWords` name. |
| Binding-relative word-offset arithmetic (five uses) | `getViewElementOffset` | 0 to 2 | 04 | |
| Internal type aliases (`GPUGridBinningBounds`, `GPUScalarRows`) | Published types | about 6 | 07 | Internal only. Retiring exported aliases (`GPUUint32Rows`, `GPUCellWordOrder`, `GPUFloat32OrUint32Values` and others) is an API change with no runtime saving. |

Two local consolidations came out of the same reading and remove more than most rows above
without involving luma.gl: the cell-row dispatch code shared by three cell-measure families
(**about 110 lines**; an in-memory prototype removed 111) and a shared input sort for the two
class-break methods (**30 to 50 lines**).

## 4. Published operations composed at more cost than needed

None of these removes much source. They reduce what is declared, compiled or submitted.

**Shader source assembled and never called**

| Where | Saving | Area |
| --- | --- | --- |
| Quadbin routes of `GPUCellGridPath` and `GPUCellMeasures` include the whole `dggs` module | 74,722 bytes per affected shader; no remaining reference to any DGGS declaration | 07, 10 |
| Point-cloud norm refinement includes the full fp64 text | 23,491 bytes (44,661 to 21,170) | 10 |
| H3 and S2 double-single measures include integer fp64 arithmetic | 6,880 bytes and 11 functions each, using the assembler's existing define | 07, 10 |
| Standalone single-precision S2 measures include the covering library | 2,604 bytes and 7 functions | 10 |

**Declared command nodes**

| Where | Saving at the stated size | Area |
| --- | --- | --- |
| Network visibility recomputes distances centrality already has | 538 of 2,224 nodes at 64 vertices, 64 pivots, 8 lanes | 04 |
| Network percentiles solve absolute arrivals to obtain elapsed times | 122 to 62 nodes at 60 departures; 61,440 declared bytes | 04 |
| Nearest-query ordering sorts chunks that hold one row each | 51 nodes | 07 |
| Spatial regrouping sorts when one chunk is populated | 25 nodes; 16 declared bytes per row | 03, 07 |
| Class breaks sorts the input once per method | 25 to 41 nodes | 03 |
| Network resilience copies between depth tables instead of alternating them | 34 nodes at 1,024 vertices; 1.7 MB of reads and writes | 04 |
| Phase-correlation registration runs two forward FFTs separately | 54 to 36 nodes at 256², only where the submission budget admits the batch | 05 |
| Make-valid and segment-BVH always use radix sort | 24 nodes to 1 at 128 rows with the published automatic sort; a caller-owned node ID can collide | 07 |
| Showcase quake tables use full group statistics to count | 13 to 2 nodes per table | 03 |
| Zonal variance prepares the feature order two or three times | 5 or 10 nodes | 03 |
| Exact-key neighbour grid builds offsets in three passes | 5 to 2 nodes (7 to 4 at 257 rows) | 01 |
| Splat frame and ray-grid pair scans use the 64-bit scan where the total fits 32 bits | 21 to 14 nodes at 65,537 rows | 06 |
| Lens recipes copy final outputs before capture | 196 copy nodes in 24 archived graphs. Byte parity after removal is **undecidable without a GPU**: the refutation showed a case where removing the copy changes captured bytes. | 02 |

**Work per run**

- Kernel records are resolved at compile time even with recording off (one record and three
  arrays per node; area 01).
- `readPackedBuffer` copies the mapped range twice on WebGPU; `mapAndReadAsync` removes one copy
  (area 01).
- Raster and terrain lens harnesses upload zero-filled arrays to create 276 output buffers; the
  public `{byteLength, usage}` form needs no host array (area 02).
- Centrality continuation submits carry and phase separately; one encoder serves both
  (`W − P` fewer submissions; area 04).
- The Sinkhorn error partial is declared once per iteration: 999 redundant handles at 1,000
  rounds (area 08).
- The kepler all-row sort still reads the selected count: one submit and map per page (area 09).
- Summit and profile-peak compaction declare 12 bytes of scratch per input row that a bounded
  scatter does not need (area 06).

## 5. Defects found on the way

Each was reproduced by the refutation round in memory unless marked otherwise. None was run on a
GPU. Fourteen have since been fixed: see [implementation.md](./implementation.md).

| # | Defect | Where | Area |
| ---: | --- | --- | --- |
| 1 | Resident SQL passes bind the whole backing buffer and index from zero, so a view at a nonzero offset reads other rows (word 0 instead of word 65 for a view at byte 260). Applies to values and validity; direct callers are join, composite key, derived, distinct and the probe passes. | kepler example, `resident-join-gpu-kernels.ts:99` and others | 09 |
| 2 | Weighted rectangular grid keys put points on interior cell boundaries one column lower than the count route (`x = 0, 1, 3` give columns 0, 1, 3 against 1, 2, 4). The test that claims parity checks only that a function name appears in the shader. | `aggregation-statistics-gpu.ts:187` | 10 |
| 3 | `SELECT *` over a nullable column `x` and a column named `x-validity` throws a resource-ID collision. | `resident-sql-gpu-runtime.ts:1070` | 09 |
| 4 | Column-profile packing of a strided vector packs padding (`[1,99]` instead of `[1,2]`). | `gpu-column-statistics.ts:70` | 09 |
| 5 | The owned attribute-buffer meter reports 0 bytes for a layer that owns a 40-byte buffer. | `memory-layer-buffers.ts:24` | 09 |
| 6 | The recorder's texture dependency edges ignore mip and layer ranges and attachment reads; all six recorder harnesses and the DOT and graph views inherit it. | `describe-command-graph.ts:208` | 02 |
| 7 | A rejected compile or a failed tap attachment leaks the snapshot staging buffer in three lens runners, and the capture name stays registered. | `lens-view-snapshot.ts:120` | 02 |
| 8 | The lens snapshot helper mis-reads a `GraphDataView` from the other module format (`instanceof`). | `lens-view-snapshot.ts:125` | 02 |
| 9 | A resource-ID collision in the crossfilter selection backend leaves the borrowed graph unretryable (the second call fails on a duplicate node). | `gpu-crossfilter-selection-backend.ts:270` | 02 |
| 10 | Host-array detection for parameter uploads uses `instanceof`; a typed array from another realm is treated as a graph view and no upload node is emitted. | `spatial-statistics-parameter-nodes.ts:31` | 01 |
| 11 | The segmented-sum alias exclusion compares graph handles, so one physical buffer imported under two IDs selects the route that requires a separate output. | `sorted-segment-sums.ts:394` | 01 |
| 12 | A pipeline-construction failure after the uniform is allocated leaves the uniform undestroyed (group statistics, raster time-series builder). | the group-statistics runtime-uniform kernel and the raster runtime-bounded node builder | 03, 05 |
| 13 | Raster band canonicalization is priced at eight nodes and emits one, so a reconstruction with two band inputs is rejected at 26,200 iterations that would fit. | reconstruction band inputs | 05 |
| 14 | An anonymous workload (`{commandCount: 1}`) is recorded as absent; the skeleton view then shows nodes where invocations are unknown. | `describe-command-graph.ts:226` | 02 |
| 15 | The local physical-output validators accept two distinct core buffer wrappers that share one native handle. | statistics output validation | 08 |
| 16 | `getPointCloudComponentCount` returns 1 for a JavaScript caller passing `vertex-list<float32x3>`, which is outside its declared type (upstream returns 3). | point-cloud contracts | 06 |

## 6. Domain-neutral code that could move upstream

Nothing here can be removed on 10.0.0. Gross line counts are ceilings; each needs a published API
that passes the local tests first. These extend [the proposals register](../../../upstream-proposals.md).

| Local code | Gross lines | Area | What upstream would have to provide |
| --- | ---: | --- | --- |
| WGSL memory and binding auditor (`testing/wgsl-memory-usage.ts`, `wgsl-expression-type.ts`) | about 1,060 | 01 | Workgroup, private and function-local memory from a module and its pipeline constants |
| Portable diagnostic exporters (Chrome trace, Graphviz DOT, Model Explorer) | about 300 | 02 | A serializer over the compiled graph description |
| Fixed-repeat command composition | 227 | 07 | A repeater that does not read back at each batch boundary |
| Generated-identifier validation | 180 to 188 | 01 | A public WGSL identifier and reserved-word predicate |
| Transient vector packing (`graph-chunk-gather.ts`) | 158 | 01 | Copy planning; the node cap and diagnostics stay local |
| Wide dyadic arithmetic | 140 to 153 | 06 | Significand and exponent arithmetic with bit-120 normalization |
| Deterministic argmax with eligibility | 127 | 05 | Lowest-index ties, a no-winner value, two dispatches |
| Pointer jumping with carried values | 115 to 125 | 07 | Round-level and whole-pass interfaces, add/min/replace payloads |
| Runtime-uniform kernel builders | 104 and 112 | 03, 05 | A public bounded-dispatch builder (today's helpers are tagged internal) |
| Physical-alias output validation | 103 | 08 | A predicate on native buffer identity |
| Fused workgroup counters | 97 | 04 | A row-body hook with several reductions |
| Embedded compute schedule | 75 to 90 | 06 | A child schedule compiled once and encoded many times |
| Host word-pair and typed lane readers | 65 and 45 to 50 | 03, 06 | A borrowing typed reader over readback bytes |
| Fixed-order pairwise sum generator | 65 | 08 | The carry order and the smallest-block-first fold |
| CPU binary heaps | 60 to 70 | 04 | A size-aware public queue |
| Vector chunk alignment | about 60 | 09 | A structural (not `instanceof`) chunk aligner |
| Full-width multiply, lowbias32, Morton spread | 40 to 60 | 10 | Binding-free WGSL functions |

## Kept local, with a counterexample

Each of these was proposed for replacement or checked as a candidate, and the published operation
gave a different answer on the input shown. Full rows are in the area files.

- **Network:** turn-table CSR (`[0,1,2]` locally, `[0,2,2]` published); zero-weight flow smoothing
  (`0 × NaN`).
- **Raster:** normalized difference (`(3,2)` gives 0.20000000298 locally, 0.19999997318
  published); mosaic against tile halo fill; ridge stencil; streamlines; LIC; reconstruction
  against `GPUIterationBatch`.
- **Terrain, point clouds, splats:** radius membership at `1 + 2⁻²⁶`; splat covariance axis order;
  depth statistics (the proposed public symbol does not exist); bilinear sight line; support
  grids; isosurface normals; point grid against octree.
- **Geometry and cells:** feature-box filter; polygon tessellation of multipolygons; ordered keys
  and binary searches on `−0/+0`; ratio sort; degree trigonometry; S2 corner orientation.
- **Statistics:** equilibrated kriging solve; probit prediction; applicability distance and
  k-means seeding; trajectory time; Philox sampler; 64-word rounding (`alignTo(65, 64)` is 68
  upstream).
- **Dataframes:** full outer cell-table comparison; finite count against valid count; time-window
  classification; the hash index as a general join replacement.
- **Recording and lenses:** mask transfer against scatter or group aggregation; `GPUSnapshotArena`
  copies (an existing regression test requires them); semantic execution, trace, SQL and
  inspector substitutions; `LensCommandGraph`.
- **Kepler:** crossfilter range mask (float rounding of the bound); value-only distinct; label
  collision convergence; native deck.gl layers; the metered graph and sessions.
- **Analysis core:** physical buffer identity across module formats; prepared Arrow time uploads;
  the device-limit request profile.

## Proposals refuted outright

- Returning `readAsync()` bytes from the snapshot arena without a copy (area 02): a Node `Buffer`
  subview aliases, and an existing test requires isolation.
- Deleting the embedding pipeline-factory override (area 05): `destroy()` then throws when ESM and
  CommonJS share a device.
- A three-node extreme-rank envelope (area 08): it loops over all bins in one invocation, which
  the constant-work publication rule forbids. A parallel form gives 14 to 7 nodes.
- `GPUFlagOffsets` as a drop-in for restriction compaction and splat cluster ranks (areas 06,
  08): its derived node IDs collide with names a caller can already own.
- Retiring the two-stage aggregate tail in kepler SQL (area 09, 160 to 200 lines): two queries
  succeed today and fail on the single-stage path (an alias in `ORDER BY`, dictionary order).

A recurring cause of narrowed findings: published operations reserve derived node and resource
names in the caller's graph, report padded invocation counts, and omit workload annotations. A
substitution that preserves values can still make a graph collide, exceed a submission budget, or
change a computation record.

## Suggested order

1. Delete the two orphans (5,092 lines) and decide the `@internal` exposure (section 1).
2. Fix defects 1 to 5 in the kepler example and 6 to 9 in recording; they are wrong results or
   leaks in ordinary use.
3. Drop the unused shader modules (section 4, first table): four small edits, about 108 KB of
   WGSL across the affected kernels.
4. Take the replacements in section 3 from the top, each behind the test its area file names.
5. Take the node-count items where the contributor is on a hot path (visibility, percentiles,
   nearest ordering, regrouping).
6. File the upstream proposals in section 6 that have the smallest contract first: identifier
   predicate, un-tagging the dispatch helpers, binding-free hash and multiply.

## Contents

| Path | What it is |
| --- | --- |
| [implementation.md](./implementation.md) | What was implemented, skipped and left open, with the checks that were run |
| [areas](./areas) | `review-NN.md` (first round) and `refutation-NN.md` (second round) for the ten areas |
| [brief.md](./brief.md), [refutation-brief.md](./refutation-brief.md) | The instructions both rounds worked from |
| [internal-tagged-imports.txt](./internal-tagged-imports.txt) | Census of imported exports that upstream tags `@internal` |
| [scripts/internal-census.cjs](./scripts/internal-census.cjs) | The script that produced it (run from the checkout root) |
