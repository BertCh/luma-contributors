# Area COR: Implementation and code quality of analysis-core, computation-record and testing

## What was read

I reviewed the working tree on disk. The primary full-text reading set was the 12 requested files, totaling 6,057 lines. This included both kernel builders in `wgsl-kernel-nodes.ts` and `graph-chunk-groups.ts`, the dispatch and gather planners, contributor utilities and operation bridge, parameter schema, capacity planner, spatial context, validation error, fixed-point accumulator and Philox generator. The count is reproducible with `wc -l` over the 12 paths in the brief.

I opened all 153 in-scope TypeScript files for syntax and import inspection. The other 141 were sampled, without an end-to-end implementation review of each file. The closer reads included the public barrels, physical-buffer identity, construction snapshots, kernel namespace, Arrow assertions, both geometry implementations, recorder installation, compiled graph description, capture codec, snapshot arena and WGSL test utilities. No in-scope TypeScript file was omitted from the syntactic census.

Outside that set I inspected family consumers, ten complete packer bodies, the installed luma.gl `Kernel`, command-node factory and preflight collector, and selected tests and packed-consumer assertions. I checked the contributor contract and walkthrough, both prior review syntheses, the November 20 decisions, the coherence register and its validation, type and entry-point findings, the luma.gl 10 review and implementation follow-up, and relevant roadmap rows. I did not inspect built artifacts, archived capture contents or downstream applications end to end.

No files were written. No network, build, compiler program, test runner or gate was used. The only execution of library logic was an isolated CPU packer in the appendix. GPU behavior and performance were **UNVERIFIED**.

Paths beginning with `contracts/`, `kernels/`, `operations/`, `graph-support/`, `polygon-triangulation/` or `ring-assembly/` are relative to `modules/analysis/src/analysis-core/`. Other source-family paths are relative to `modules/analysis/src/`.

## Census

| Working-tree measure | Result |
|---|---:|
| `analysis-core` | 123 files, 30,259 lines |
| `computation-record` | 23 files, 4,627 lines |
| `testing` | 7 files, 1,609 lines |
| Direct syntactic calls to `createWGSLKernelNode` in analysis source | 3,145 |
| Function definitions named `getGPU*ParameterValues` with bodies | 247, occupying 6,827 lines |
| Direct calls to `defineGPUSpatialParameterSchema` / `packGPUSpatialParameterValues` | 7 / 4, all in `gpu-spatial-analysis` |
| Core `validateRequirement` calls with three / four arguments | 132 / 5 |
| Core explicit `throw new Error` / `throw new AnalysisValidationError` sites | 179 / 27 |
| Core non-null expressions / double assertions through `unknown` | 30 / 3 |

File and line counts use `rg --files modules/analysis/src/{analysis-core,computation-record,testing} -g '*.ts'` and newline counts per file. For reproducibility, this is the essential syntax-census script used with `node` on stdin. Function spans include their signatures and closing braces. Counts of call sites omit aliases and indirect calls. Throw counts include implementation errors as well as caller refusals.

```js
const fs = require('node:fs');
const path = require('node:path');
const ts = require('./node_modules/typescript');
const counts = {};
const add = (key, value = 1) => { counts[key] = (counts[key] ?? 0) + value; };

function scan(dir) {
  for (const entry of fs.readdirSync(dir, {withFileTypes: true})) {
    const file = path.join(dir, entry.name);
    if (entry.isDirectory()) { scan(file); continue; }
    if (!file.endsWith('.ts')) continue;
    const source = ts.createSourceFile(file, fs.readFileSync(file, 'utf8'),
      ts.ScriptTarget.Latest, true);
    const core = file.includes('/analysis-core/');
    const line = position => source.getLineAndCharacterOfPosition(position).line;
    function visit(n) {
      if (ts.isCallExpression(n)) {
        const name = n.expression.getText(source);
        add(`call ${name}`);
        if (core && name === 'validateRequirement') add(`requirement ${n.arguments.length}`);
      }
      if (ts.isFunctionDeclaration(n) && n.body && /^getGPU.*ParameterValues$/.test(n.name?.text)) {
        add('packers');
        add('packer lines', line(n.end) - line(n.getStart(source)) + 1);
      }
      if (core && ts.isThrowStatement(n) && ts.isNewExpression(n.expression))
        add(`throw ${n.expression.expression.getText(source)}`);
      if (core && ts.isNonNullExpression(n)) add('non-null');
      if (core && ts.isAsExpression(n) && ts.isAsExpression(n.expression) &&
          n.expression.type.kind === ts.SyntaxKind.UnknownKeyword) add('through unknown');
      ts.forEachChild(n, visit);
    }
    visit(source);
  }
}
scan('modules/analysis/src');
```

The lead’s barrel census gives `./analysis-core` 336 public names and the root and `./computation-record` the same 97. The forwarding statement is at `modules/analysis/src/index.ts:5`. The package README explicitly calls the root an alias at `modules/analysis/README.md:39`. This implements the earlier entry-point recommendation. **KNOWN(ENT-09)**.

## Assessment

The core earns its place where it translates an analysis promise into graph behavior. The chunk planner preserves logical row identity across physical buffers. The fixed-point accumulator describes its error bound and the scale needed to decode it. The recorder can distinguish a shader that was constructed from one actually selected for compilation. These are valuable contracts for every family that uses them.

The most important change is to **capture one immutable kernel description at declaration and derive the shader, graph resources, compile layout, encode bindings and diagnostic metadata from it**. Today these facts are produced at different times from a mixture of captured text and caller-owned objects. The public builder is used directly by Kepler as well as thousands of times within analysis. Strengthening that boundary buys more than reorganizing the largest folders.

The clearest ownership error is smaller and cheaper to fix. General graph-view validation depends on the network-topology contract for physical-buffer identity, while network topology depends on the same validation module. By contrast, triangulation and ring assembly have real cross-family consumers. Moving all substantial algorithms out of core would weaken the repository’s dependency design.

## Findings

### COR-01 The kernel builder captures the shader and keeps the caller’s binding descriptors live

- **Dimension** — Interface design
- **Weight** — STRUCTURAL
- **Who pays** — Contributor author, downstream package
- **Evidence** — `analysis-core/index.ts:7` publicly exports `createWGSLKernelNode`. Kepler calls it directly at `modules/kepler/src/curated/bindings/curated-network-disruption-binding.ts:718`. `kernels/wgsl-kernel-nodes.ts:445` assigns binding locations and generates source. Around line 503 it constructs graph resource uses from the supplied views. At line 522 the record entry retains `props`. The compile callback reads `props.constants` and `props.bindings` again around line 543. Encode resolves the views in `props.bindings` again around line 592.
- **Why it matters** — An author can reuse a mutable binding descriptor while declaring successive nodes. Replacing its `view` after the first declaration leaves the first node’s graph resource pointing at the original view while encode resolves the replacement. Changing its `name` can put the generated shader and compiled layout out of agreement. A TypeScript `readonly` array parameter permits a caller to pass a mutable array, and the individual binding fields are mutable. The different reads are verified in source. The resulting device failure or output is **UNVERIFIED**.
- **Proposal** — Copy binding and texture records, constants, dispatch settings and relevant condition/resource descriptors once. Preserve the identities of graph views and buffers. Build source, layout, resource uses and records from that snapshot. Start with the standard builder, keeping its public signature. One discriminating regression is to change the original descriptor between declaration and compile and compare the graph resource, resolved encode view and recorded binding. **M, nonbreaking for documented use.** Kepler and family authors keep their calls. This deletes repeated derivation and the need for consumers to know precisely when each field is read.
- **Known** — **KNOWN(CORE-08)**. Frozen construction snapshots now exist for contributor metadata at `kernels/construction-snapshot.ts:23`. The public kernel factory remains a separate, heavily used boundary at which the earlier fix does not hold.

### COR-02 Keep the kernel abstraction, share binding construction, and make its metadata visible to luma.gl

- **Dimension** — Implementation
- **Weight** — STRUCTURAL
- **Who pays** — Contributor author, maintainer
- **Evidence** — `kernels/wgsl-kernel-nodes.ts:378` delegates to preflight and assembly. Preflight checks generated binding names, storage binding count and aligned byte range, sampled texture count and bounded dispatch layout. Assembly assigns storage locations before textures, emits per-view offset constants, keeps conditional bindings statically live, flattens a bounded three-dimensional dispatch and optionally inserts an index guard. `kernels/graph-chunk-groups.ts:258` builds a second kind of node. It puts offsets and row counts in a uniform so different chunks can reuse fixed shader source and pipeline settings. The standard assembly function spans 185 lines and the chunk builder 186, using the function-span calculation in the census.
- **Why it matters** — These are genuinely different dispatch strategies. Combining them behind more optional props would make a barrier-using author’s job harder. Yet both independently translate the same binding into WGSL, a graph resource use, a shader layout entry, workload accounting and a recording fact. Neither builder supplies the standard compute node’s `kernel` description at construction. Consequently a consumer using only upstream `compile({kernelMetadata: 'layout'})` cannot get these nodes’ declared layouts through that facility. The installed compiler specifically reads `node.kernel` at `node_modules/@luma.gl/graph/src/gpu-core/gpu-command-graph-compiler.ts:436`.
- **Proposal** — From the COR-01 snapshot, generate a binding’s declaration, location, resource use and upstream metadata together. Attach `kernel` to the published node. Keep the uniform-backed chunk strategy and pipeline-override strategy distinct. Keep typed resource links, specialization constants and semantic annotations in analysis. Preserve deliberate raw-word bindings while guiding ordinary authors toward `getWGSLKernelBinding`, which checks word format and atomic compatibility at `kernels/wgsl-kernel-nodes.ts:961`. **M, additive** for graph inspectors and transparent to existing authors. Migrate the two core builders first, then the custom point-cloud and dataframe builders that already publish their own records.
- **Known** — **KNOWN(L10-02, L10-14, upstream proposal 14)** for the available upstream metadata and unsupported-helper exposure. The additional finding is on the producer side. Analysis already *reads* upstream kernel descriptions at `computation-record/describe-command-graph.ts:195` but its central builder omits the same description when *producing* a node.

**What an author still has to know.** A raw `type: 'u32'` binding is a word interpretation. It does not establish the domain view’s format. A cooperative body with barriers needs `guardIndex: false` and must guard its own memory accesses while all lanes reach the barriers. A nonaligned slice changes the generated offset literal and can change shader identity. A condition may need a separate indirect resource declaration. The safe examples are the barrier pattern at `kernels/fixed-point-accumulator.ts:378` and the gate returning its condition and resource together at `kernels/wgsl-kernel-nodes.ts:204`.

The wrapper uses the published `Kernel`, shader factory, pipeline factory and graph dispatch layout. It adds analysis-specific binding offsets, row semantics, budgets and observability. The per-compiled-node cache near `wgsl-kernel-nodes.ts:588` reuses JavaScript binding records when resolved resources retain identity. Encode still maps the binding arrays. The shader assembler is shared near line 649. Shader and pipeline reuse belong to luma.gl’s factories at `node_modules/@luma.gl/graph/src/execution/compute/kernel.ts:96`. The local comment about WebGPU bind-group creation cites alpha.13. Current backend allocation behavior was **UNVERIFIED** and should not be used to justify this refactor.

### COR-03 Physical-buffer identity creates a real import cycle in the lowest shared layer

- **Dimension** — Information architecture
- **Weight** — STRUCTURAL
- **Who pays** — Maintainer, contributor author
- **Evidence** — `contracts/network-topology.ts:9` imports `validateSinglePackedView` from `kernels/gpu-contributor-utils.ts`. That module imports `getCoreDefaultBuffer` back from network topology at line 21. Its alias check calls the helper at line 389. The helper itself unwraps a published dynamic buffer and contains no network logic at `contracts/network-topology.ts:175`. Chunk dispatch also imports it at `kernels/graph-chunk-dispatch.ts:23`. By comparison, the reverse dependency on status types at `contracts/status.ts:5` is erased at runtime.
- **Why it matters** — A contributor validating two writable views pulls in a network module that also constructs GPU vectors. An author working on network validation can inadvertently make general validation depend on network initialization. The present cycle links functions. I found no current initialization failure.
- **Proposal** — Move physical-buffer identity to a small graph-support leaf with only upstream type dependencies. Put status scalar, cardinality, overflow and compact-output shapes together under `contracts`. Move `AnalysisValidationError` and the basic numeric validators into a leaf that contracts can import directly. Retain all public barrel names. Then split `gpu-contributor-utils.ts` along its actual responsibilities: graph-view checks, parameter-buffer ownership, limit calculations and command-node capture. **S** for the cycle, **M** for the largely mechanical import migration. No public break. This removes the circular edge and the need for general graph code to know where network topology lives.
- **Known** — **KNOWN(STD-09)** for core ownership. The concrete runtime cycle and its minimal cut are **NEW** evidence.

The import direction is more informative than the folder names. I resolved relative static imports and re-exports to `path.ts` or `path/index.ts`, classified type-only declarations separately, and searched value-capable edges for paths returning to their starting file. The counts below are **module declarations**, including re-exports, rather than individual symbols.

| Source directory | Cross-directory destinations, value-capable / type-only |
|---|---|
| `contracts` | `kernels` 18 / 5, `graph-support` 0 / 1 |
| `graph-support` | `kernels` 2 / 0, `contracts` 1 / 0 |
| `kernels` | `contracts` 5 / 4 |
| `operations` | `kernels` 4 / 0 |
| `polygon-triangulation` | `contracts` 2 / 1, `operations` 3 / 0, `kernels` 16 / 0 |
| `ring-assembly` | `contracts` 1 / 2, `kernels` 19 / 0 |

The script used `source.statements`, `statement.moduleSpecifier?.text`, `statement.isTypeOnly`, `statement.importClause?.isTypeOnly` and type-only named imports. It excluded intra-directory edges and the root barrel from the table. A depth-first walk of the resolved value-capable file edges found only the network-topology/utilities cycle. No relative static edge from core led into a domain family. This is a syntactic result, independent of runtime module loading.

### COR-04 A schema helps with scalar words, but the current packer makes the reusable-target path expensive to author

- **Dimension** — API design
- **Weight** — SIGNIFICANT
- **Who pays** — Contributor author, caller
- **Evidence** — `GPUParameterBuffer` at `kernels/gpu-contributor-utils.ts:214` owns a device allocation, checks typed-array representation and range, and imports it into graphs. A schema at `contracts/parameter-schema.ts:27` describes how settings become words. These are complementary responsibilities. The competing implementations are the schema encoder and the hand-written word writers. `defineGPUSpatialParameterSchema` validates and freezes a schema at line 47. Every generic pack then validates the schema again, constructs a field-name map and allocates a fresh array at line 100. Even the line-segmentize wrapper with a reusable target allocates through `target.set(packGPUSpatialParameterValues(...))`.
- **Why it matters** — A new splat author writing a simple settings buffer gets a shorter implementation by listing values, validating them in a loop and repeating their names or ordering. An author adopting the schema still has to implement destination checks, transformations and caller-facing diagnostics. The result is visible in the census. All schema packing calls are in one family. The splat family contains 34 `getGPU*ParameterValues` definitions, obtained by grouping the census predicate by top-level directory.
- **Proposal** — Give a schema returned by `defineGPUSpatialParameterSchema` a reusable validated packing path that accepts a caller target. Check the entire record before the first destination write. Preserve the existing public function, named settings types, record lengths, sentinels, padding and target identity. Continue validating arbitrary caller-created schema objects. Start with splat change detection or calendar buckets. Leave grid transformations, variable-length layouts, enum interpretation and cross-field policies with their family owners. **M** for the shared implementation and first migration, **S** per simple layout thereafter. Nonbreaking if existing acceptance boundaries and errors are preserved. Delete duplicated field order, defaults and individual scalar-range loops where the schema describes them exactly.
- **Known** — **KNOWN(STD-05, CORE-04, PCK-10, PCK-16)**. Encoded-float checks and several atomic-write fixes landed. The missing reusable-target path and its adoption cost remain visible in current code.

**Ten-packer sample.** The table uses the AST function-span calculation above, applied to the named definitions. It is a purposive sample across layouts, not an estimate of the proportion that should migrate.

| Definition and source line | Lines | What the writer owns |
|---|---:|---|
| `getGPUAdamStepParameterValues`, `kernels/adam-step-parameters.ts:20` | 28 | Creates float32 words first, then checks positive rate, open beta bounds and an epsilon floor. |
| `getGPUFittingMinibatchOrderParameterValues`, `kernels/gpu-fitting-minibatch-order.ts:41` | 13 | Validates two seed words and epoch as uint32, then repeats their order when constructing the array. |
| `getGPUCalendarBucketsParameterValues`, `dataframe-analysis/calendar-buckets/calendar-buckets-parameters.ts:45` | 25 | Checks destination length and two integer intervals, then writes two positions. |
| `getGPUClassBreaksParameterValues`, `dataframe-analysis/column-classification/class-breaks-parameters.ts:91` | 77 | Owns method selection, aliased custom edges, rounded comparisons, variable data and padding. Keep a specialized writer. |
| `getGPUPointBufferParameterValues`, `geospatial-analysis/point-buffer/gpu-point-buffer.ts:63` | 22 | Checks finite rounded value, positive host value and positive encoded radius, then writes padding. |
| `getGPUAdjacencyMatrixParameterValues`, `gpu-network/adjacency-matrix/gpu-adjacency-matrix.ts:68` | 16 | Checks uint32 bounds and an extent-times-resolution relationship before packing four words. |
| `getGPULineSegmentizeParameterValues`, `gpu-spatial-analysis/line-segmentize/line-segmentize-parameters.ts:105` | 18 | Uses the schema, converts infinity to its disabled sentinel, checks the target and issues a spatial-resolution warning. |
| `getGPUGeomorphonsParameterValues`, `gpu-terrain/geomorphons/gpu-geomorphons.ts:105` | 17 | Validates grid and destination, delegates common terrain settings and writes its own tail. |
| `getGPUDistanceFieldParameterValues`, `raster-analysis/distance-field/distance-field-parameters.ts:58` | 37 | Derives cell corners, local origin, rounded cell sizes and reciprocals from the affine. |
| `getGPUSplatChangeDetectionParameterValues`, `splat-analysis/operations/gpu-splat-change-detection.ts:171` | 27 | Lists scalar defaults, validation bounds and output ordering separately. A good first migration. |

The migration unit is one layout and its readers. An apparently harmless generalization can change which side of a float32 boundary is accepted. The schema checks both host and encoded bounds at `parameter-schema.ts:153`. `validateFiniteNumber` checks the encoded value at `gpu-contributor-utils.ts:904`. Each migrated layout needs a boundary case that distinguishes those policies.

### COR-05 Structured errors exist, but a caller cannot reliably identify the field that failed

- **Dimension** — Interface design
- **Weight** — SIGNIFICANT
- **Who pays** — Caller, downstream package
- **Evidence** — `kernels/analysis-validation-error.ts:27` carries the agreed code, contributor, instance ID, path, received value and expectation. `validateRequirement` falls back to `path: requirement.split(' ')[0]` and `received: isSatisfied` at line 88. The common three-argument call therefore typically records `false` as the received value. `contracts/spatial-context.ts:121` uses that helper for units and throws ordinary errors for metric, datum and frame failures in the same validator. `validateSinglePackedView` supports explicit identity and path but falls back to the literal path `view` for an opaque combined label at `gpu-contributor-utils.ts:463`.
- **Why it matters** — A host editing a network definition can get an `AnalysisValidationError` for offsets format and an ordinary `Error` for offsets length from adjacent checks in `contracts/network-topology.ts:119`. It can highlight the correct form field for only one of those edits without parsing English.
- **Proposal** — Migrate one complete public boundary at a time, starting with network topology or spatial context. Use `(identity, path, value, bounds)` for named scalars, explicit path and details for relationships, and the separate-identity packed-view overload internally. Preserve messages pinned by callers. `validateCapacity` and `validateMaximumCount` justify separate names: the former proves integrality and both bounds, the latter only an upper bound. `validateExtent(id, extent, name)` and `validateGPUStorageBindingByteLength(device, id, name, …)` can retain public signatures while calling common internal primitives. **M**, nonbreaking if existing messages remain. Delete message-derived paths as each boundary finishes migration.
- **Known** — **KNOWN(VAL-12)**. The error class and port descriptors shipped. The census measures the remaining gap without treating every ordinary internal exception as a public API failure.

### COR-06 Put the observation hooks behind one owner and tell the inspector when observation selects another implementation

- **Dimension** — Implementation
- **Weight** — STRUCTURAL
- **Who pays** — Maintainer, downstream package
- **Evidence** — `kernels/wgsl-kernel-nodes.ts:850` replaces `graph.addComputePass` and wraps compile callbacks. `computation-record/computation-recorder.ts:72` also wraps `compile` and `compileAsync` to establish ownership of a specific compilation. Independently, `kernels/gpu-contributor-utils.ts:769` temporarily replaces compute, render and copy registration to collect nodes emitted through upstream `addToGraph`, restoring property descriptors in `finally`. Candidate records and selected-compile records have distinct lookup semantics. The test at `modules/analysis/test/analysis-core/review-round-one-w3.node.spec.ts:239` specifically exercises that distinction.
- **Why it matters** — Recording can also affect what is observed. `kernels/sorted-segment-sums.ts:402` makes `!isRecordingWGSLKernelNodes(graph)` a condition for the published segmented reducer. An otherwise eligible recorded sum takes the local kernel route. A timing or source inspection from that run describes the selected recorded implementation. Treating it as a trace of the ordinary run would be misleading.
- **Proposal** — Put graph interception, candidate publication and successful-compile publication behind one internal recording adapter, preserving the versioned cross-module registry and exact compiled-object checks. Record which reduction implementation was selected. Preserve the existing recording route until the upstream node can supply the required provenance, then compare the ordinary and recorded graph descriptions before retiring the special case. **M**, additive for records and nonbreaking for existing recorder callers. Remove the duplicated snapshot logic in the registration functions and the requirement for each custom builder to understand callback identity.
- **Known** — **KNOWN(ENT-03, TYP-14, luma-10 optimal-use area 01 finding 8)**. Cross-module lookup and successful-selection tracking now exist. The discarded-construction optimization landed. The observer-dependent routing condition remains.

The recording feature belongs in the package. A contributor is the first place that knows its operation, variant, typed views and domain provenance. `computation-record/describe-command-graph.ts:189` merges public preflight information with local facts and explicit annotations. `create-computation-record.ts:63` assembles plain records and reconciles shared source references. The distinction between a record, its captures and its optional source text supports consumers beyond lenses. Keep the documented root alias and use `/computation-record` in examples where the explicit import explains the dependency.

### COR-07 Assign algorithms by their consumers and give fitting a recognizable home within core

- **Dimension** — Information architecture
- **Weight** — SIGNIFICANT
- **Who pays** — Contributor author, maintainer
- **Evidence** — Triangulation has direct module references from 13 spatial files and two raster files. Ring assembly has references from 12 spatial files, one raster file and one network file. In contrast, all 11 direct family references to `operations/cpu-network-routing.ts` come from `gpu-network`, including `gpu-network/alternative-routes/cpu-alternative-routes-operation.ts:13` and `gpu-network/network-cost-table/gpu-network-cost-table-operation.ts:10`. These counts use the census file traversal, inspecting `source.statements` for relative `moduleSpecifier.text` containing `/analysis-core/polygon-triangulation/`, `/analysis-core/ring-assembly/` or `/analysis-core/operations/cpu-network-routing`, then taking distinct files per family.
- **Why it matters** — Moving triangulation into `gpu-spatial-analysis` would make a lower raster layer import a higher family for fractional coverage. The allowed order is explicit in `modules/analysis/test/analysis-core/analysis-layering.node.spec.ts:31`. Conversely, an author looking for CPU routing has to know to search the shared operation-adapter directory. Fitting classes are public and cataloged, but live beside dispatch, lexical and numerical helpers in `kernels`. The roadmap deliberately placed shared fitting in core and already records the lack of a contributor consumer.
- **Proposal** — Move CPU network routing to the network family, updating direct imports, deep-importing tests and any source-path fixtures. Keep ring assembly and triangulation as named core algorithm modules. Group the fitting classes, settings and private numerical support under `analysis-core/fitting`, preserving their public names through `analysis-core/index.ts:79`. **S** for routing, **M** for fitting and its fixtures, both mechanical and nonbreaking at package entry points. Keep the public `GPUCapacityPlan` and `GPUContributorCapacityPlan` types. The generic capacity estimators and recovery policy are private to the package surface and have direct test consumers, so “no production caller” alone is insufficient grounds to delete them. Their implementation and tests can move together if the maintainer retires that policy.
- **Known** — **KNOWN(STD-09, LRN-02)** for shared geometry and fitting. The current import census supplies a narrow move that follows the existing ownership rule.

### COR-08 The authoring guides still prescribe a bypassed lowering registration

- **Dimension** — Interface design
- **Weight** — SIGNIFICANT
- **Who pays** — Contributor author
- **Evidence** — `operations/gpu-contributor-operation.ts:225` constructs the published `GPUCommandOperation`. The local facade validates names and output descriptors, resolves single chunks and owns contributor teardown. The compatibility callback is still callable at line 396, and the packed-consumer script deliberately calls it at `scripts/check-packed-consumer.mjs:713`. Yet `dev-docs/contributor-contract.md:194` and `dev-docs/authoring-walkthrough.md:158` tell new authors to compile with `GPU_CONTRIBUTOR_OPERATION_LOWERING`.
- **Why it matters** — Following the documented path gives an author a custom registration that the current operation type bypasses. Instrumenting that registration will miss ordinary operation execution. The code already names the working instrumentation points.
- **Proposal** — Change the walkthrough, contract and active API examples to show ordinary compilation and the checked getter, for example `getView('weights', 'float32')`. Retain the decided direct-call compatibility behavior and its packed-consumer check. Existing wrappers using `getView<'float32'>('weights')`, such as `gpu-network/network-cost-table/gpu-network-cost-table-operation.ts:127`, can migrate mechanically when touched. **S** for the authoring path, nonbreaking. Delete obsolete registration instructions from new-contributor examples.
- **Known** — **KNOWN(L10-02, TYP-07)**. The upstream adoption and checked overload landed. The normative authoring instructions still teach the previous protocol.

## Keep

**Keep chunk planning separate from allocation.** `kernels/graph-chunk-dispatch.ts:67` computes ordered row bases and retains empty chunks. Its writable-range check at line 173 distinguishes overlap within one dispatch from logical overlap across dispatches. `kernels/graph-chunk-gather.ts:54` makes ownership visible by borrowing a packed view or returning copy nodes and graph-owned scratch. The comments explain which alignment prefix can overlap and why. Those distinctions belong in the API.

**Keep numerical code with its preconditions.** `kernels/fixed-point-accumulator.ts:20` explains the unit, headroom, error bound and shared-scale limitation. `kernels/philox-random.ts:18` explains why stream identifiers occupy particular words. The splat implementation uses that registry at `splat-analysis/operations/gpu-splat-to-point-cloud-nodes.ts:314` and `gpu-splat-simulate-lidar.ts:296`. The short names in the Philox rounds correspond to algorithm words. They are easier to audit than similarly abbreviated names in application code would be.

**Keep the selective shader-module decision.** Ordinary declarations are concatenated into one WGSL namespace at `kernels/wgsl-kernel-nodes.ts:478`. `kernel-namespace.ts:7` checks reserved generated names, bindings and offset names. It does not inspect arbitrary author declarations. Two snippets defining the same helper leave duplicate WGSL declarations for the shader toolchain to reject. The dependency is sometimes only prose: `kernels/symmetric-eigen-wgsl.ts:28` requires `isFiniteValue`, and `raster-analysis/raster-time-series/gpu-raster-standardized-index-calibration.ts:378` explicitly orders fixed-point dependencies. The `modules` path uses upstream dependency resolution and `WGSLShaderAssembler`, with specific restrictions on bound resources and fp64 uniform readers. **KNOWN(LUM-21)**. Use that path for dependency-carrying, binding-free snippets selectively. Keep binding-specific generators local.

**Keep status views composable.** `GPUStatusScalar` is `GraphDataView<'uint32'>` at `kernels/gpu-contributor-types.ts:16`. Status contracts expose named views, and the compact publisher binds each supplied word separately at `kernels/wgsl-kernel-nodes.ts:1082`. A six-field status therefore costs six view references and can consume six binding locations. Six physical allocations or host readbacks do **not** follow from the type. The snapshot arena already supports multiple copied slots and a single contiguous `readAsync` at `computation-record/gpu-snapshot-arena.ts:226`. Binding pressure is the stronger design concern.

**Keep test support private.** I found direct import matches in 700 analysis test files, 100 lenses test files, 37 Kepler test files and one showcase spec. The command was `rg -l --glob '*.{ts,tsx,js,mjs,cjs}' "from ['\"][^'\"]*(/src/testing|analysis/testing|\.\./testing)" modules examples website test scripts`, grouping distinct paths by their first three components. `testing/gpu-contributor-test-utils.ts:13` imports the null device and WGSL reflection. `testing/require-test-device.ts:5` imports Vitest. `tsconfig.test.json:19` supplies the private alias, and `modules/analysis/package.json:82` excludes the test output from packaging. **KNOWN(R19-05)**. A workspace test-support directory is a cleaner eventual home, but moving it separately would create broad path churn for little benefit. The practical first step is to use the existing alias for new cross-package test imports.

### Assertion audit

The census visited syntax nodes, so `descriptor!.get!` counts twice and assertions inside WGSL strings never count. File names below are relative to their named core subdirectories.

| Site | Judgment |
|---|---|
| `contracts/spatial-frame-crs.ts:79`, `kernels/construction-snapshot.ts:69` | Both `as unknown as` casts present a frozen origin as a mutable tuple. Runtime ownership is sound, the public type promise is inaccurate. A readonly `GPUSpatialFrame.origin` at `contracts/spatial-context.ts:95` would remove both. That type change breaks callers that assign through the returned tuple. |
| `polygon-triangulation/polygon-triangulation-monotone.ts:287` | Erases `WGSLKernelProps<Parameters>` to `WGSLKernelProps<unknown>` for recording. The shader facts are inspectable, but the full type includes a parameter-dependent condition. Record the fields actually inspected or carry the generic through the callback. |
| `graph-support/arrow-analytics-normalization.ts:189,190,257,263,350` | Float policy has a preceding presence check. Time-column and dictionary keys come from the corresponding maps or an empty fallback. Reasonable for stable options, but repeated reads of caller properties weaken the proof. Capture the checked policy and maps once. |
| Same file, `:660,681,765,768` | The field was found and uniqueness checked at 660. Batch child lookups rely on Arrow’s table/batch schema agreement. The source field at 768 was checked earlier. Reasonable for a valid table. Retaining the established field avoids the repeated search. |
| `kernels/gpu-contributor-utils.ts:185`, `kernels/packed-readback.ts:50` | Two assertions at each site retrieve the standard typed-array tag descriptor and getter. Justified intrinsic assumptions. Reuse one implementation. |
| `kernels/gpu-fitting-coordinate-encoder.ts:371`, `kernels/polygon-edge-slabs.ts:355,411,537` | The mask is derived from the same prop that guards its use. Feature offsets have an explicit owner-layout check at `polygon-edge-slabs.ts:321`. Justified for the captured values. A discriminated owner type would express the latter relationship directly. |
| `kernels/stable-lexicographic-index-sort.ts:195,206,216` | Four assertions, two at 206. The integer/range check establishes the packed width and the grouping algorithm uses that precondition. A type predicate for a packable key would transmit the proof. |
| `kernels/wgsl-kernel-nodes.ts:607,611` | Each indexes a result array mapped from the corresponding binding list. Locally justified under the stable-descriptor assumption addressed in COR-01. |
| `operations/cpu-network-routing.ts:195,352` | The heap pop follows a nonempty check. The map lookup relies on the prior pass over eligible parallel edges and the tie list containing such edges. Justified, with a less local proof for the latter. |
| `polygon-triangulation/cpu-monotone-triangulation.ts:538,556`, `polygon-triangulation/cpu-polygon-triangulation-operation.ts:417,601,604` | Stack initialization or a length check establishes the pops. The hole queue’s `best` index is set only for a populated candidate and read before that slot is cleared. Justified local algorithm invariants. |

In the adjacent areas, `computation-record/capture-value-validation.ts:6` repeats the two intrinsic assertions. `computation-metrics.ts:88,89` checks the timestamp pair first. `describe-command-graph.ts:625` relies on its own pass constructor initializing `derivedFrom`. The codec’s double assertion at `computation-capture-codec.ts:67` follows envelope, metadata, element and component checks. A typed decoded-object constructor would make that boundary easier to maintain. In testing, the three assertions at `wgsl-expression-type.ts:130,132,134` follow successful matrix matches, and `wgsl-memory-usage.ts:392` checks `Map.has` before `get`. None warrants a blanket assertion-removal pass.

## Top five, in order

| Rank | Refactor and intended module responsibility | Value over risk |
|---|---|---|
| 1 | **Kernel declaration.** Keep `createWGSLKernelNode`, `WGSLKernelProps` and `WGSLKernelBinding` as the public authoring interface. Make one private immutable description drive all phases. | Highest leverage. M, behavioral hardening, no caller migration. |
| 2 | **Contracts and graph support.** Contracts own `GPUStatusScalar`, status ports, spatial context, capacity plan shapes and `AnalysisValidationError`. Graph support owns view checks and physical identity. | S for the cycle. Mechanical, with clear ownership and immediate benefit. |
| 3 | **Kernel compilation and observation.** The builders own dispatch strategy. A shared binding description supplies public luma.gl metadata. `/computation-record` owns `GPUComputationRecorder`, `describeGPUCommandGraph`, record creation and capture interpretation. | M. Improves ordinary inspection and reduces duplicated custom-builder code. |
| 4 | **Parameters.** `GPUParameterBuffer` owns storage and uploads. `defineGPUSpatialParameterSchema` and `packGPUSpatialParameterValues` own simple layouts. Family `getGPU*ParameterValues` functions own domain interpretation. | M. Migrate a layout at a time, preserving its encoded boundary behavior. |
| 5 | **Operations and algorithms.** `GPUContributorOperation` owns logical-port adaptation and teardown. Network owns CPU routing. Shared geometry and fitting have named modules beneath core. Correct the lowering examples alongside the first mechanical move. | S to M. Clearer contributor navigation with stable package imports. |

## Questions for the maintainer

1. Should an inspector be able to request a trace of the exact ordinary execution route even when that leaves some shader provenance unavailable? The segmented-sum implementation gives this question a concrete acceptance case.
2. Is `GPUSpatialFrame.origin` intended to be writable by a consumer after resolution? Both constructors freeze it today. That answer determines whether to narrow the public tuple type before alpha.
3. Is there an intended production consumer for the private generic capacity-recovery policy? Its public plan shapes have clear owners. The recovery behavior is currently most visible in tests.

## Appendix: defects noticed in passing

- **Host result confirmed, GPU consequence UNVERIFIED.** `dataframe-analysis/column-classification/class-breaks-parameters.ts:125` checks method settings with `Number.isFinite` before writing them to float32 lanes around line 147. I ran the checked-out pure packer in memory with `{method: 'standard-deviation', standardDeviationInterval: 1e39}` and `maximumClassCount = 5`. It returned `Infinity` in lane 2. The probe stripped types from the on-disk declarations and used the actual `validateCapacity` body. This is another instance of the host-to-float32 boundary class already covered by the earlier packer review.