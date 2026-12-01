# Area FRM: Operation forms and the seam with luma.gl

**Keep the contributor as the primary GPU implementation and the pure function as the primary CPU implementation. Derive the two graph adapters from a shared port declaration.** The clearest reason is in network routing. A CPU operation constructs a GPU operation solely to discover its ports. One CPU routing class even supplies a GPU factory whose entire body throws because a CPU descriptor should never lower a contributor. The library already has the right execution boundaries. Its most valuable pre-alpha change is to give the two backends an independent source of their common contract.

## What was read

I reviewed the working tree against the installed `10.0.0` declarations. `S/` below means `modules/analysis/src/`, `T/` means `modules/analysis/test/`, and `G/` means `node_modules/@luma.gl/graph/dist/gpu-core/`. Finding numbers start at FRM-16 to avoid collisions with the previous review’s FRM-01 through FRM-15.

| Coverage | Material |
|---|---|
| In full | `S/analysis-core/operations/gpu-contributor-operation.ts`, `cpu-operation-rows.ts`, `compact-host-offsets.ts`, and the operations barrel. The upstream declarations for `GPUCommandOperation`, `GPUGraph`, `GPUOperation`, `GPUOperationContract`, `GPUCPUOperation`, `CompiledGPUGraph`, `GPUBufferCapture`, and `GPURenderInputs`. |
| Syntactic census | The lead’s export inventory points to 1,194 distinct source paths. I parsed their top-level declarations and inspected the bodies of the 129 GPU and 129 CPU wrapper classes by syntax. These occupy 258 distinct files. Counts below distinguish a syntax query from a semantic reading. |
| Sampled in detail | Ten operators across spatial, network, terrain, dataframe and raster. The recipe builder, preparation machinery, population alignment, hot spots, landscape metrics and stop-value cube. Spatial-join, study-window, Gaussian simulation, raster and centrality lifecycles. Chunk dispatch, gather, validation, parameter buffers, gates and snapshot taps. |
| Documentation and upstream | The repository rules, contributor contract, authoring walkthrough, previous review summaries, c09/c10/c13/c15 material, November 20 decisions, roadmap and luma.gl upgrade review. I read the form-selection, variogram and point-density walkthroughs and the network first-run instructions. I sampled the command-graph, vector, Arrow, core `Device`/`Buffer`, and shaders `ShaderModule` declarations at the relevant interfaces. |
| Not opened exhaustively | Operator shader bodies, every overload and recipe branch, downstream application lifecycles, and unrelated upstream declarations. No compiler, gate, GPU execution, or network access. The example programs and proposed migrations are **UNVERIFIED at runtime**. |

The source inventory for `analysis-core/operations` is seven files and 1,093 lines by `wc -l modules/analysis/src/analysis-core/operations/*.ts`. Of those, 380 lines belong to `cpu-network-routing.ts`. Its shortest-path and predecessor algorithms are domain logic. Its location establishes little about the size of the generic adapter. Operations barrel (`modules/analysis/src/analysis-core/operations/index.ts:7`) · Routing implementation (`modules/analysis/src/analysis-core/operations/cpu-network-routing.ts:73`)

## Census

### One-page model of the forms

```text
Application owns a device, graph views and submission
    └─ GPU<Name>(bound views, settings)
         └─ getCommandNodes(graph) → nodes in GPUCommandGraph
              ↑
    add<Name>Recipe(graph, props) wires stages and returns outputs,
    intermediates and stage diagnostics at declaration time.

Application owns a logical program with named values
    └─ GPUGraph.add(operation)
         ├─ GPU<Name>Operation(names, settings)
         │    └─ built-in GPUCommandOperation lowering → resolved views
         │         └─ same GPU<Name> contributor as above
         └─ CPU<Name>Operation(names, settings)
              └─ GPUCPUOperation.execute → packed callback arrays
                   └─ compute<Name>OnCPU → named graph results

Application already has host arrays
    └─ compute<Name>OnCPU(arrays, options) → host result, no device
```

| Public form | Count | Who uses it and what it buys | Recommendation |
|---|---:|---|---|
| Contributor exposing `getCommandNodes` | 532 | Application or recipe author with resident data, explicit buffers, placement and submission. Includes infrastructure producers such as observation taps. | **Keep primary on GPU.** It has the broadest resource model and makes allocation and execution ownership visible. |
| Domain `GPU*Operation` | 129 | Logical-graph author who wants named inputs, planned intermediates or composition with CPU stages. | **Keep the public class; derive its binding code.** Handwrite domain decisions, exceptional empty cases and shape equations. |
| `CPU*Operation` | 129 | Same graph author, selecting CPU execution and accepting transfer costs. | **Keep the public class; derive the common port projection.** Keep the callback’s algorithm-specific conversion explicit. |
| `compute*OnCPU` | 138 | Host-array application, independent oracle harness, or CPU graph adapter. Kepler directly calls the trajectory functions. | **Keep primary on CPU.** Preserve device-free access and the documented numerical differences. |
| `add*Recipe` | 45 entry-qualified exports, 44 spellings | Application composing a named workflow and inspecting intermediate results and completeness. Spatial and network each export an `addVisibilityGraphRecipe`. | **Keep for workflows.** A recipe is an orchestration interface. There is no reason to create one for every contributor. |

The producer totals by entry are spatial 272, network 41, terrain 46, dataframe 34, raster 86, point cloud 12, splat 33, geospatial 2, analysis-core 4 and computation-record 2. The aliasing package root is counted once. All 33 splat producers are direct forms in this census. This is compatible with the CPU suitability rule. A family of data-parallel GPU stages incurs no obligation to grow an equal number of mixed-graph wrappers.

**Counting method.** From the supplied `exports.json`, I excluded `.`, selected `kind === 'function'` with `/^compute.*OnCPU$/` and `/^add.*Recipe$/`, and matched classes by their `extends` clause to `GPUContributorOperation` and `GPUCPUOperation`. For producers I followed class inheritance to a `getCommandNodes` member, including `raster-analysis/spectral-indices/raster-spectral-index.ts:81`, the non-public base of four exported raster producers. Merely counting `GPU*` classes also includes an arena, recorder, readback helper and parameter buffer. The nine additional host functions include join, counting, predictive-score and prepared-contiguity routes. Nine more functions do not imply nine missing pairs.

### Maintenance cost on ten operators

Numbers are physical **declaration lines**, including method bodies and embedded code, excluding leading declaration comments, sibling helpers, imports, tests and docs. A dash means no public recipe with that exact stem. It does not mean the operator is absent from recipes. These are attributable lines, not estimates of implementation effort.

| Operator | Contributor | GPU wrapper | CPU wrapper | Pure CPU function | Same-name recipe |
|---|---:|---:|---:|---:|---:|
| PointToCell | 180 | 59 | 44 | 58 | — |
| PopulationSupportAlignment | 201 | 39 | 36 | 53 | 89 |
| MultipleTestingAdjustment | 422 | 61 | 65 | 26 | — |
| NetworkReachability | 489 | 104 | 103 | 116 | — |
| NetworkCostMatrix | 694 | 118 | 81 | 62 | — |
| TerrainFlow | 404 | 90 | 67 | 191 | — |
| ClassBreaks | 1,006 | 33 | 60 | 178 | — |
| ColumnQuantiles | 136 | 71 | 58 | 87 | — |
| RasterRegionGraph | 481 | 63 | 61 | 176 | — |
| RasterFillHoles | 135 | 54 | 70 | 49 | — |
| **Total** | **4,148** | **692** | **645** | **996** | **89** |

The two wrappers span 1,337 lines in this sample. The 692 GPU-wrapper lines are an upper bound on the sample available for simplification. They include validation, snapshots and exceptional paths that must survive. For example, `GPUPointToCellOperation` explicitly accepts an empty batch and produces no commands for it. A template which always constructs the direct contributor would change the contract. Point-to-cell wrapper (`modules/analysis/src/gpu-spatial-analysis/cell-indexing/gpu-point-to-cell-operation.ts:60`)

The reproducible measurement, using the lead’s mapping to locate each named class or function, was:

```js
const source = ts.createSourceFile(file, fs.readFileSync(file, 'utf8'),
  ts.ScriptTarget.Latest, true);
const declaration = source.statements.find(node => node.name?.text === name && (
  ts.isClassDeclaration(node) || (ts.isFunctionDeclaration(node) && node.body)
));
const line = position => source.getLineAndCharacterOfPosition(position).line;
const length = line(declaration.end) - line(declaration.getStart()) + 1;
```

## Assessment

The direct producer is a sound primary interface for resident GPU work. A raster operation can include another producer, a recipe can inspect a stage boundary, and a renderer can consume a result without inserting a readback. The pure CPU entry is equally valuable for a different caller. The library already demonstrates both in real consumers.

The costly design decision is making a **GPU wrapper the effective definition of a logical operation’s ports**. The resulting dependencies point the wrong way. CPU wrappers construct GPU wrappers, authors repeat input formats and output paths, documentation teaches a compatibility hook, and the compiler-facing object is less expressive than the installed upstream contract. The GPU algorithm itself need not change to fix any of this.

I would spend the pre-alpha API budget on one family-owned port declaration and one real journey that exercises it. Keep the agreed five-journey scope and the caller-owned graph. Move one design rehearsal ahead of publication so the first external callers are not the first people to discover which parts of that journey need a stable public interface.

## Findings

### FRM-16 Give both graph backends a common port declaration

- **Dimension** — API design. **Weight** — STRUCTURAL. **Who pays** — Contributor author and maintainer.
- **Evidence** — Of 129 CPU wrapper classes, 109 directly construct a domain GPU operation, three construct the generic `GPUContributorOperation`, and 17 do neither. I counted `NewExpression` nodes in each CPU class body with `ts.forEachChild`, matching `/^GPU.+Operation$/` and distinguishing the exact generic base name. Reachability resolves CPU precision, then calls `new GPUNetworkReachabilityOperation({...props, costPrecision: undefined})` to obtain its maps. CPU time routing already has a descriptor function, yet supplies a `createContributor` callback that throws `"CPU descriptors do not lower a contributor"`. Reachability (`modules/analysis/src/gpu-network/network-reachability/cpu-network-reachability-operation.ts:223`) · Time routing (`modules/analysis/src/gpu-network/network-optimization/cpu-network-time-routing-operation.ts:267`)
- **Why it matters** — A maintainer adding an output or tightening GPU constructor validation must understand the impact on CPU-only declarations. The precision workaround is correct for its present purpose. Its necessity shows how easily a GPU restriction can become a CPU restriction during an otherwise routine edit. Constructing these wrappers does not dispatch GPU work. The cost here is coupling.
- **Proposal** — Start with time routing. Return a validated snapshot of selected input names, output descriptors and row relationships from the existing descriptor function. Let `GPUCPUOperation` and `GPUCommandOperation` each consume that snapshot. Next migrate reachability, where GPU-only precision validation belongs after the common projection. Generate the repetitive binding maps and CPU return keys from this executable declaration. The ontology’s signature and limit strings explicitly describe themselves as unsuitable for execution. **M** for the pilot, **L** across the pairs. Nonbreaking if constructors, output names and validation semantics are preserved. Delete the throwing factories and the shape-only GPU constructions. Ontology contract (`modules/analysis/src/gpu-spatial-analysis/ontology/all-entry-points/operation-form-contracts.ts:4`)
- **Known** — KNOWN(c09 FRM-01, FRM-13 and coherence larger proposal 1). The new evidence is the current split between concrete, dummy and independent constructors, and an existing descriptor function from which the migration can start.

### FRM-17 Use the published command operation without calling its internal lowering method

- **Dimension** — Interface design. **Weight** — STRUCTURAL. **Who pays** — Maintainer and downstream package.
- **Evidence** — The analysis adapter `implements GPUOperation`. It owns a `GPUCommandOperation`, copies its `type`, and implements `lower(context)` by calling `this.commandOperation.lower(context)`. In the installed upstream declaration the constructor, port map and `createNodes` callback are public; the `lower` method itself is explicitly tagged `@internal`. The local comment calls it a public protocol. The guard follows named imports, so importing the public class and calling this member produces no allowance. Local delegation (`modules/analysis/src/analysis-core/operations/gpu-contributor-operation.ts:283`) · Installed declaration (`node_modules/@luma.gl/graph/dist/gpu-core/gpu-command-operation.d.ts:24`)
- **Why it matters** — Upstream could alter the private compiler-to-operation handshake while preserving clients that construct a `GPUCommandOperation` and pass it to `GPUGraph.add`. Every domain GPU wrapper here relies on the extra forwarding call. That is a broader dependency than most individual allowances in the import baseline.
- **Proposal** — Prototype `GPUContributorOperation` as a genuine subclass of the published command operation, with a separately prepared immutable contract and an ownership record captured by `createNodes`. Let the inherited upstream implementation handle compiler calls. Preserve the public analysis constructors, `getOutput`, optional cleanup and the ability to inspect emitted IDs. **M**, intended nonbreaking for ordinary graph callers. Check `contract` property behavior and cross-module use before committing to inheritance. If an upstream lifetime hook is needed, propose it there. Delete the shadow `type`, contained operation and explicit internal method call.
- **Known** — NEW. L10-02 and UPS-CPU-4 record the successful adoption of named-port lowering. The installed declaration exposes this remaining dependency on an internal member.

### FRM-18 Retire mandatory registration from the documented API

- **Dimension** — Information architecture. **Weight** — SIGNIFICANT. **Who pays** — Caller and contributor author.
- **Evidence** — `GPU_CONTRIBUTOR_OPERATION_LOWERING` registers the old `'analysis-contributor'` key. Normal wrappers report `'command-operation'`, so the built-in lowerer handles them. The exported callback still performs real work when invoked directly. It checks the versioned cross-module brand and structural protocol, validates names, resolves vectors and calls `context.lower(operation.createContributor(getView))`. The packed-consumer check invokes it directly. The main guide still says “Include `GPU_CONTRIBUTOR_OPERATION_LOWERING` whenever any contributor operation is present.” `rg -l 'GPU_CONTRIBUTOR_OPERATION_LOWERING' docs/api | wc -l` returns 17. The authoring contract and worked walkthrough also instruct registration. Normal and compatibility paths (`modules/analysis/src/analysis-core/operations/gpu-contributor-operation.ts:397`) · Walkthrough (`docs/api/operation-forms-and-cpu-twins.md:267`) · Packed consumer (`scripts/check-packed-consumer.mjs:713`)
- **Why it matters** — Someone following the authoring guide learns to configure code which the compiler bypasses. Someone instrumenting that registration to trace an analysis gets no trace. The repository already contains a test explicitly covering built-in lowering with registration enabled and disabled. Lowering test (`modules/analysis/test/analysis-core/mixed-execution/gpu-contributor-operation.node.spec.ts:357`)
- **Proposal** — **S**, nonbreaking, to remove the registration from first-run code, authoring rules and wrapper comments. Then decide before publication whether direct third-party invocation is a supported feature. My recommendation is to remove the key and callback and exercise the public graph entry point in the packed-consumer and mixed-execution tests. **M**, breaking for imports and explicit callback invocations. This deletes a second lowering path and its analysis-specific brand protocol. Keep coverage of ESM/CommonJS interoperability.
- **Known** — KNOWN(L10-02). The implementation deliberately preserved the callback. The stale teaching across the current guides and the continued direct dependency in the package check qualify the earlier description of it as unused.

### FRM-19 Represent chunk support and accepted formats on logical ports

- **Dimension** — Interface design. **Weight** — STRUCTURAL. **Who pays** — Caller and contributor author.
- **Evidence** — `GPUCommandGraph` describes concrete nodes and borrowed or transient resources; its compiled graph encodes into the caller’s encoder. `GPUGraph` describes logical values and operations. Its `add` type also accepts a concrete primitive, but that primitive alone does not tell the planner which named outputs it produces. Upstream `GPUCommandOperation` supplies named scalar, vector and texture resolvers. Its vector resolver returns a `GraphVectorView`. The analysis adapter takes `.data`, requires `chunks.length === 1`, and returns the existing chunk with its offset and stride. It does **not** establish packed layout. A test deliberately passes a strided single chunk. On CPU, the row helper borrows a single callback chunk and calls `pack()` for multiple chunks. Upstream operation types (`node_modules/@luma.gl/graph/dist/gpu-core/gpu-operation.d.ts:35`) · Adapter (`modules/analysis/src/analysis-core/operations/gpu-contributor-operation.ts:322`) · Strided test (`modules/analysis/test/analysis-core/mixed-execution/gpu-contributor-operation.node.spec.ts:489`) · CPU rows (`modules/analysis/src/analysis-core/operations/cpu-operation-rows.ts:37`)
- **Why it matters** — Switching a working CPU stage over a multi-batch input to its GPU twin can fail before the GPU algorithm sees the data. Conversely, one chunk passing through the bridge does not establish that a packed-only shader can consume it. The distinction is hard to discover from `getView<'uint32'>('offsets')`. In the 129 GPU wrapper files I counted 1,423 one-argument and nine multi-argument calls with `CallExpression.expression.getText() === 'getView'`. Those counts include outputs, whose declared format the adapter checks independently. They are not counts of unsafe inputs.
- **Proposal** — Preserve the adapter seam. Add `data` versus `vector` acceptance and expected formats to the shared port declaration, reusing the existing `GPUGraphPortDescriptor`. Allow a vector-capable contributor to receive the resolved vector intact. Keep single-view and layout checks where required. Make a gather an explicit, budgeted choice. Start with one twin whose direct contributor supports chunked input, and include a two-chunk CPU/GPU case and a strided single-chunk case. **M**, additive for existing callers. Delete unchecked input type arguments as wrappers migrate. Making all contributors native logical operations would impose names, planner restrictions and per-run reconstruction on applications that already own their physical views. Existing descriptor (`modules/analysis/src/analysis-core/kernels/gpu-contributor-utils.ts:87`)
- **Known** — KNOWN(c09, contributor contract §14). The post-upgrade distinction is precise: the one-chunk limit belongs to the local getter; format and packing are separate questions; the mixed executor has its own numerical-vector and resource restrictions.

### FRM-20 There is a documentation front door; rehearse one package journey before alpha

- **Dimension** — API design. **Weight** — STRUCTURAL. **Who pays** — Caller.
- **Evidence** — The API index now supplies a complete shared lifecycle, a borrowed-device variant and family examples. The density walkthrough runs from device creation through checked readback. The network guide supplies a discriminating directed graph. A caller with host arrays can also go directly to `computeNetworkReachabilityOnCPU`. The shared GPU runner lives in a Markdown fence, and the package root still forwards computation-record. **There is a working documentation entrance and a short host-array entrance. The GPU task entrance still requires the caller to assemble the execution lifecycle.** Shared lifecycle (`docs/api/README.md:48`) · Density (`docs/api/operation-forms-and-cpu-twins.md:327`) · Network (`docs/api/gpu-network/README.md:91`) · Root (`modules/analysis/src/index.ts:5`)

**Two complete docs-only GPU programs.** Use the following shared block followed by either application block in a browser ES module with WebGPU. These are the shortest versions I would give a reader while retaining cleanup on failure, owned typed results and a completeness check. They use the documented public imports. Expected results below are derived from the fixtures; I did not run them.

```js
import {Buffer, luma} from '@luma.gl/core';
import {webgpuAdapter} from '@luma.gl/core/webgpu';
import {GPUCommandGraph} from '@luma.gl/graph';
import {readPackedBuffer} from '@luma-contributors/analysis/analysis-core';

async function run(build) {
  const device = await luma.createDevice({type: 'webgpu', adapters: [webgpuAdapter]});
  const buffers = [];
  let compiled, encoder;
  try {
    const graph = new GPUCommandGraph(device);
    function port(id, data, format, length = data.length) {
      const usage = Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST;
      const buffer = device.createBuffer({id, data, usage});
      buffers.push(buffer);
      const handle = graph.importBuffer({id, byteLength: buffer.byteLength, usage}, buffer);
      const view = graph.createDataView(handle, {format, length});
      const scalar = data instanceof Uint32Array ? 'uint32' : 'float32';
      return {view, read: () => readPackedBuffer(buffer, 0, scalar, data.length)};
    }
    const readResult = build(graph, port);
    compiled = await graph.compileAsync();
    encoder = device.createCommandEncoder();
    compiled.encode(encoder, {parameters: undefined});
    const commands = encoder.finish();
    encoder = undefined;
    device.submit(commands);
    return await readResult();
  } finally {
    encoder?.destroy();
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
    device.destroy();
  }
}
```

**Point density.** Each point lands in a different diagonal cell. Expected row-major result is `[1, 0, 0, 1]`.

```js
import {GPUPointDensity} from '@luma-contributors/analysis/gpu-spatial-analysis';

console.log(await run((graph, port) => {
  const positions = port('positions', Float32Array.of(.25, .25, 1.5, 1.5), 'float32x2', 2);
  const bounds = port('bounds', Float32Array.of(0, 0, 2, 2), 'float32');
  const values = port('values', new Float32Array(4).fill(NaN), 'float32');
  const overflow = port('overflow', Uint32Array.of(1), 'uint32');
  graph.add(new GPUPointDensity({
    positions: positions.view, bounds: bounds.view, gridSize: [2, 2], statistic: 'count',
    output: {values: values.view, status: {overflow: overflow.view}}
  }));
  return async () => {
    if ((await overflow.read())[0]) throw Error('Density overflow');
    return values.read();
  };
}));
```

**Network reachability.** Node 0 is isolated. The only edge runs from node 1 to node 2 and costs 2. Expected result from start 1 is `[Infinity, 0, 2]`.

```js
import {GPUNetworkReachability} from '@luma-contributors/analysis/gpu-network';

console.log(await run((graph, port) => {
  const topology = {
    offsets: port('offsets', Uint32Array.of(0, 0, 1, 1), 'uint32').view,
    neighbors: port('neighbors', Uint32Array.of(2), 'uint32').view,
    weights: port('weights', Float32Array.of(2), 'float32').view
  };
  const starts = port('starts', Uint32Array.of(1), 'uint32');
  const costs = port('costs', new Float32Array(3).fill(NaN), 'float32');
  const converged = port('converged', Uint32Array.of(0), 'uint32');
  graph.add(new GPUNetworkReachability({
    topology, startNodes: starts.view, maximumIterations: 4,
    output: {costs: costs.view, status: {converged: converged.view}}
  }));
  return async () => {
    if (!(await converged.read())[0]) throw Error('Reachability did not converge');
    return costs.read();
  };
}));
```

- **Why it matters** — `block.split('\n').filter(line => line.trim()).length` gives 34 common lines plus 15 for density or 19 for reachability: **49 and 53 lines**. The November 17 report measured 42–44, with 35 shared. Formatting and error handling differ, so the total-line difference is not a regression measurement. The common burden is effectively unchanged. Using the earlier nine-concept accounting, both still require a device, buffer usage, row format and length, resource import and views, producer registration, compilation and encoding, submission, typed readback, and ownership. Density adds bin geometry and overflow, for 11 concepts. Reachability adds CSR, seed membership and convergence, for 12. Earlier method (`dev-docs/research/library-review-2026-11-17/area-api-ergonomics.md:11`)
- **What 10.0.0 changes** — `GPURenderInputs` derives render dependencies and bindings from one declaration. `GPUBufferCapture` copies a view into caller-owned storage at a point in graph order. Published vector transfer preserves layout, `importGPUData` shortens resident ingress, and Arrow adapters handle Arrow vectors and tables. These help substantially when a result feeds a renderer, a transient must survive, or data already has a typed representation. Neither example needs an intermediate capture or renderer. None of these APIs chooses analysis outputs or interprets completeness. Render inputs (`node_modules/@luma.gl/graph/dist/gpu-core/gpu-render-inputs.d.ts:25`) · Capture (`node_modules/@luma.gl/graph/dist/gpu-core/gpu-buffer-capture.d.ts:11`) · Arrow entry (`node_modules/@luma.gl/graph/dist/arrow/index.d.ts:21`)
- **Proposal** — Keep decision 4’s post-alpha implementation schedule for all five facades. Before alpha, rehearse **network catchments** as one example-owned function taking a borrowed graph, prepared network and caller destinations. Exercise both a drawable result and a checked host read. This tests whether direction, completeness and ownership survive the public seam without committing to a generic runner. **M**, nonbreaking. Replace duplicated assembly in that journey; no new package root export is necessary.
- **Known** — KNOWN(ERG-06, R19-20, decision 4). The earlier lack of runnable instructions has improved. The residual friction is visible even with the new packed reader and current public APIs.

### FRM-21 Define recipes by the workflow contract callers receive

- **Dimension** — Interface design. **Weight** — SIGNIFICANT. **Who pays** — Caller and contributor author.
- **Evidence** — `GPURasterFillHoles` composes `GPURasterReconstruction` inside `getCommandNodes`. Conversely, `addPopulationSupportAlignmentRecipe` constructs **one** contributor, supplies optional graph-owned destinations and presents its packed diagnostics as named stage views. Consequently, counting child contributors cannot distinguish the forms. `GPURecipeResult` exposes contributors, terminal outputs, intermediates and stage status. `RecipeBuilder` records contributors and named glue; the public recipe schedules them immediately from the application’s perspective. Composite contributor (`modules/analysis/src/raster-analysis/gpu-raster-reconstruction.ts:426`) · Single-contributor recipe (`modules/analysis/src/gpu-spatial-analysis/landscape-ecology/segregation-counterfactual.ts:291`) · Result and builder (`modules/analysis/src/gpu-spatial-analysis/recipes/recipe-utils.ts:200`)
- **Uniformity** — Across the 45 public exports, 31 implementation bodies directly call `addPreparedRecipe`; 32 are defined in files containing `new RecipeBuilder`. I selected the body-bearing `FunctionDeclaration` for each exported recipe, searched its body for `addPreparedRecipe`, and searched its defining file for `new RecipeBuilder`. These are separate measures. Delegating overloads and shared files prevent either from proving full result compatibility. Landscape metrics, for example, directly declares a sequence of raw kernel nodes. The preparation helper itself declares on a scratch graph, releases temporary owners, then declares on the caller graph. It cannot roll back a final caller-graph collision. Landscape metrics (`modules/analysis/src/gpu-spatial-analysis/landscape-ecology/landscape-metrics.ts:290`) · Preparation guarantee (`modules/analysis/src/gpu-spatial-analysis/recipes/prepared-recipe.ts:35`)
- **Why it matters** — A caller choosing an `add…Recipe` needs to know whether it adds work immediately, which results survive graph teardown, and which stage prevented publication. The choice of internal builder answers none of these by itself. Population alignment also refutes a blanket “one flag equals one allocation and readback” claim: several scalar status views alias words in one allocation.
- **Proposal** — Keep `getCommandNodes` for an algorithm with a declared output contract, however many kernels or producers implement it. Use `add…Recipe` where the returned workflow-level results, intermediates, provenance or grouped diagnostics are useful to a caller. First correct the contributor contract’s claim that population alignment returns `packedStatus`; the current result test explicitly asserts its absence. Then document result compatibility by public overload, independently of builder adoption. **S** for the correction, **M** for the inventory. Nonbreaking. Moving raw kernels behind an existing public builder can also be nonbreaking if node IDs, destinations and status survive. Contract (`dev-docs/contributor-contract.md:43`) · Result test (`modules/analysis/test/gpu-spatial-analysis/urban-ecology/population-support-alignment-result.node.spec.ts:59`)
- **Known** — KNOWN(STD-11, LR-10, ERG-11). The single-stage example, current export counts and directly contradicted `packedStatus` guidance refine the open row.

### FRM-22 Document lifetime by owner and submission boundary

- **Dimension** — Interface design. **Weight** — STRUCTURAL. **Who pays** — Caller and downstream package.

| Object the caller holds | What can be reused; who cleans up |
|---|---|
| Compiled command graph | Re-encode and submit sequentially with new contents in bound views. Structural changes such as lengths or grid dimensions require rebuilding. Destroy compiled state and transients first, then caller-owned imported buffers. A borrowed rendering device remains with its owner. `G/gpu-command-graph.d.ts:413`; `docs/api/operation-forms-and-cpu-twins.md:427`. |
| Logical GPU operation | Lowering constructs a contributor for the invocation. The wrapper destroys the previous resource-owning contributor before constructing its successor and retains the last one. Use one compiled graph and one prepared execution at a time per instance. Destroy the compiled graph, then the wrapper. `S/analysis-core/operations/gpu-contributor-operation.ts:184,290`. |
| Upstream prepared execution | One bound invocation. Encode once; release scratch after submission or abandoning the encoder. Returned output vectors remain caller-owned. `G/compiled-gpu-graph.d.ts:24,30,42`. |
| Prepared spatial index or study window | Graph-scoped owner with invalidation, retained storage and declaration/recovery rules. Spatial join snapshots geometry while source-ID contents stay live. One declaration can serve several consumers. Replaying an encoding can still replay preparation stages. `S/gpu-spatial-analysis/spatial-join/gpu-spatial-join-prepared.ts:148,362`; `study-window/gpu-study-window-preparation.ts:342`. |
| Prepared host data or ordinary preparation contributor | `PreparedVecchiaConditioningSets` is arrays plus counts and formats; uploading is separate. `GPULonLatPolygonPreparation` is an ordinary producer writing caller outputs with fresh graph scratch. Neither spelling implies a reusable GPU cache. `S/gpu-spatial-analysis/spatial-interpolation/vecchia-conditioning-sets.ts:249`; `lon-lat-polygons/gpu-lon-lat-polygon-preparation.ts:208`. |
| Raster or terrain continuation | Caller imports persistent state and working values, submits the graph again and controls restart. Terrain flat resolution carries three pairs of state/value views and orders its passes on GPU. `S/raster-analysis/cost-distance/gpu-cost-distance.ts:160`; `S/gpu-terrain/hydrology/gpu-terrain-flow.ts:58`. |
| Network centrality continuation | A host scheduler owns compiled phase graphs, submits internally, reads a signal between batches and rejects overlapping use. `runBatch` and `destroy` have explicit idle-state rules. `S/gpu-network/network-centrality/network-centrality-continuation.ts:700,719,726,752`. |

- **Why it matters** — An application may safely reuse a compiled command graph frame after frame. Reusing one logical operation for two outstanding prepared executions risks replacing the first execution’s contributor-owned storage. Likewise, a caller scheduling every GPU submission itself cannot substitute the centrality runner for the raster continuation record.
- **Proposal** — Publish the table in the form chooser and link the exceptional owners. Document the subject of every `prepare` or `continue` operation: host data, persistent GPU state, one invocation, or a host scheduler. Keep the different lifecycles. For the next new mixed operation that genuinely owns resources, investigate invocation-scoped disposal with upstream before inventing a local scheduler. **S** for docs, nonbreaking; an upstream ownership extension is **L**, feasibility **UNVERIFIED**. Delete duplicated teardown instructions from individual guides once they link to this contract.
- **Known** — KNOWN(c15, LIF-09, PLAT-04). The Gaussian simulation operation now omits `reusePreparation` from its selected props, while the direct producer retains the option. That is a good implementation of the earlier decision. Operation props (`modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/gpu-conditional-gaussian-simulation-operation.ts:19`)

### FRM-23 Correct the inventory of unstable upstream dependencies

- **Dimension** — Implementation. **Weight** — STRUCTURAL. **Who pays** — Maintainer.
- **Evidence** — The older `internal-tagged-imports.txt` lists nine names. The current baseline has **347 entry/name/file sites, of which 223 are under `modules/analysis/src`**, across eight names. The old inventory covered different roots; this is not a growth rate. The reproducible count is `Object.entries(names).map(([name, files]) => [name, files.length, files.filter(f => f.startsWith('modules/analysis/src/')).length])` for each entry in `scripts/upstream-first-internal-baseline.json`.

| Declaration | All / analysis source | Use and dependency judgment |
|---|---:|---|
| `getBoundedDispatchLayout` | 94 / 64 | Maps a linear launch to permitted device dimensions. **Structural** for external kernel authoring at large sizes. `S/analysis-core/kernels/gpu-fitting-coordinate-encoder.ts:338`. |
| `getBoundedInvocationIndexSource` | 31 / 2 | Emits WGSL that reconstructs exactly that dispatch’s linear index. **Structural** where host launch layout and shader must agree. `S/computation-record/gpu-transfer-mask.ts:148`. |
| `GPUBoundedDispatchLayout` | 2 / 1 | Names the layout carried in a raster plan. **Convenience as a type name**; the layout semantics remain structural. `S/raster-analysis/cost-distance/raster-relaxation.ts:63`. |
| `getViewBindingRange` | 101 / 65 | Computes aligned binding size from a logical view during planning. **Structural** for handle-only capacity checks before a physical resolver exists. `S/analysis-core/contracts/ports.ts:416`. |
| `doGraphDataViewsOverlap` | 21 / 13 | Checks overlapping ranges on a logical buffer for out-of-place kernels. **Structural** for this preflight guarantee. Physical aliasing at encode time is a distinct question. `S/gpu-network/flow-aggregation/gpu-flow-aggregation.ts:634`. |
| `validatePackedView` | 41 / 27 | Checks format, packed layout and alignment assumed by shader indexing. **Structural** for shared admission semantics. `G/graph-data-view-utils.d.ts:18`; `S/analysis-core/kernels/gpu-contributor-utils.ts:463`. |
| `validatePackedUint32View` | 51 / 50 | Specialization used for counts, indices and flags. **Convenience relative to the general validator**; the packing requirement remains structural. `S/analysis-core/ring-assembly/ring-assembly-validation.ts:142`. |
| `createTransientVectorView` | 6 / 1 | Allocates scratch matching a template vector’s topology. **Convenience** for zonal statistics. `S/gpu-spatial-analysis/zonal-statistics/zonal-statistics-passes.ts:145`. |
| `GPUExpression` | 0 / 0 tagged sites | **False positive in the earlier list.** Kepler uses the untagged public dataframe class for typed predicates. A different `gpu-core` declaration has the same name and an internal tag. The older script keyed names by package. `gpu-dataframe/gpu-expression.d.ts:55`; `G/gpu-expression-operation.d.ts:36`; `modules/kepler/src/selection/gpu-scalar-selection.ts:677`. |

- **Why it matters** — Treating every row as equivalent would send upstream a request about the wrong `GPUExpression` and give a type spelling the same priority as host/shader dispatch agreement. Conversely, a clean named-import inventory would miss the structural member call in FRM-17.
- **Proposal** — Keep the guard. It resolves named imports, including aliases, type imports and JSDoc `@import`, through the actual public entry; keys by file, entry and imported name; rejects new sites and stale allowances; and permits baseline refresh only when it adds no new problem. The separate path and re-export checks still apply. The scan covers package source/tests and deck/splat examples, excluding website. **S**, nonbreaking, to correct the earlier inventory and explicitly record the separate member dependency. Continue the existing upstream draft for supported kernel helpers. No local reimplementation is warranted. Guard (`scripts/check-upstream-first.mjs:179`) · Baseline comparison (`scripts/check-upstream-first.mjs:264`) · Upstream draft (`dev-docs/upstream-drafts/06-supported-external-kernel-helpers.md:12`)
- **Known** — KNOWN(L10-14). The guard landed. The dataframe false positive and the distinction between name-level and member-level exposure change how to interpret it.

## Keep

| Interface added by analysis | Disposition at the upstream seam |
|---|---|
| Kernel node builder | **Keep one internal authoring path.** It uses upstream `createGPUComputeCommandNode` and `Kernel`. Packed offsets, bounded dispatch and binding boilerplate are upstream candidates. Analysis operation labels, publication and scientific workload metadata remain local. Splat kernels use the same builder. `S/analysis-core/kernels/wgsl-kernel-nodes.ts:374,528,543`; `S/splat-analysis/operations/gpu-splat-attribute-raster.ts:588`. |
| Parameter buffer | **Keep the typed parameter contract.** Element-based partial writes, format checks and import across graphs are the useful additions. Device allocation and submission already belong upstream. Network docs also use it to upload CSR and allocate results, so dropping the class would migrate genuine callers. Prefer upstream typed data for ordinary resident columns. `S/analysis-core/kernels/gpu-contributor-utils.ts:215,267`; `docs/api/gpu-network/operators.md:71`. |
| Chunk dispatch and gather | **Keep domain planning and explicit costs; propose generic copy planning upstream.** A dispatch plan carries source order and row bases. Gather borrows a packed data view or copies vector chunks into graph-owned scratch on each encode. Automatic gathering in every logical adapter would hide binding limits and copy costs. `S/analysis-core/kernels/graph-chunk-dispatch.ts:39`; `graph-chunk-gather.ts:31`. |
| Dispatch gates | **Keep domain convergence and publication policy; move generic gated scheduling upstream when equivalent.** The local multi-slot gate emits different indirect triples for different kernel shapes. `GPUIterationBatch` warrants adoption where it preserves carried state and final publication. `S/analysis-core/kernels/wgsl-kernel-nodes.ts:177`; `G/gpu-iteration-batch.d.ts:7`; roadmap L10-08. |
| Validation | **Keep analysis identities, capacities, scientific options, row relationships and structured refusal.** Delegate generic layout checks to supported upstream primitives. Existing named port descriptors provide the beginning of FRM-16. `S/analysis-core/kernels/gpu-contributor-utils.ts:87,525`; `dev-docs/authoring-walkthrough.md:79`. |
| Snapshot taps | **Keep recording semantics; use upstream capture for simple copies.** `GPUBufferCapture` replaces a caller destination on each encode. The tap/arena retains labelled observations, supports submission/discard bookkeeping and associates observations with a computation record. Adopted example code shows the simpler case already migrated. `S/computation-record/gpu-snapshot-tap.ts:39`; `examples/deck/spatial-analysis-shared/graph-buffers.ts:120`. |

The parallel abstraction to remove first is the compatibility lowerer. The highest-value abstraction to **retain** is the small producer contract. It allows both the logical adapter and complex recipes to reuse the exact GPU implementation.

## Top five, in order

1. **FRM-16** — Extract the shared port declaration from CPU/GPU wrapper construction, beginning with time routing.
2. **FRM-17** — Remove the adapter’s direct call to upstream’s internal `lower` method.
3. **FRM-18** — Correct registration instructions now and decide the compatibility callback’s fate before publication.
4. **FRM-20** — Rehearse network catchments against the public interface before freezing it.
5. **FRM-19** — Make format, single-view and multi-chunk acceptance explicit in the first descriptor pilot.

## Questions for the maintainer

1. Is direct invocation of `GPU_CONTRIBUTOR_OPERATION_LOWERING.lower` an intended external use case, or can the packed-consumer test move to the graph entry point and release that protocol?
2. Which journey should supply the first external user of the shared port declaration? Network catchments exercises direction, convergence and rendering. Point-to-cell is the smaller implementation pilot and exercises zero rows.
3. Should every public recipe promise an inspectable workflow result? If so, which exceptional raw-kernel recipes should keep their name because their returned provenance or diagnostics make that promise worthwhile?

## Appendix: defects noticed in passing

No new numerical defect was established. Two documentation discrepancies have direct source evidence: the mandatory-lowering instruction in FRM-18 and the promised `packedStatus` result in FRM-21. Neither requires a change to computed results.