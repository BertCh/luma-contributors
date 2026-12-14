# Contributor contract

Status date: 2026-11-30. The rules every contributor in `@luma-contributors/analysis` follows.
Rationale for these rules is in [findings](./findings.md#contributor-contract-rationale).
Open work is in [roadmap.md](./roadmap.md) under "Contributor contracts and GPU-scale designs"
(STD, GPU, DUP and GAP items). `node scripts/check-contributor-contract.mjs` reports departures.

The [authoring walkthrough](./authoring-walkthrough.md) applies these rules to one worked contributor.

Import the contract from `@luma-contributors/analysis/analysis-core`: the contract types, `validateCapacity`, `validateMaximumCount`, `validateRequirement`, `validateFiniteNumber`, `validateViewLength`, `validateCommandNodeBudget`, `validateCompactOutput`, `validateGPUStorageBindingByteLength`, `createWGSLKernelNode`, `getWGSLKernelBinding`, `createPublishNode`, `createFillNode`, `createWGSLDispatchGate`, `GPUParameterBuffer`.

Checker allowances use a version-2 baseline with one file/site signature, stable description and
nonempty reason per departure. Removing a loop does not permit a replacement loop in that file.
Run `node scripts/check-contributor-contract.mjs --check-stale` for a read-only expired-site audit.
New allowances require review and `--update-baseline --reason '<reviewed justification>'`; strict-zero
rules cannot be baselined. See [script gates](./script-gates.md) for signature stability, migration,
shared typecheck ownership and oracle execution requirements.

## 1. Shape

- A contributor is a class that declares `implements GPUCommandNodeProducer`. One class per file; the file is named after the class (`GPUTerrainBreach` in `gpu-terrain-breach.ts`). Props are a `GPU<Name>Props` type; outputs are a `GPU<Name>Output` type.
- Expose a recipe as `gpu<Name>Recipe` for `graph.add(definition, props)`. Use `defineAnalysisCommand` in the domain's `command-definitions` folder to bind the existing `add<Name>Recipe(graph, props)` builder. It composes contributors through `RecipeBuilder`, takes caller-owned outputs and returns a `GPURecipeResult` with per-stage status. If the result owns resources, pass its cleanup to the definition. Keep the builder as the catalog identity and direct-call form. A function made of raw kernels is a contributor and is written as a class.
- Package roots hold only `index.ts`. Helpers shared inside a family live in that family's directory; helpers shared across families live in `analysis-core`.
- Use distinct contributor IDs within a graph and derive new scratch resource IDs under
  `<contributor-id>-internal-`. Use `createContributorTransientView` for analysis-owned views and
  `allocateScratchResource` for other analysis-owned scratch. The allocator tries the preferred ID,
  a distinct fallback base when supplied, and then the first free numbered suffix of that base
  (`-1`, `-2`, and so on). Matching archived lens declarations still request their recorded ID
  first, with the ordinary private ID as the fallback base.
- Allocate one resource per callback through a published graph factory. A duplicate must be
  detected before the callback registers anything else. The allocator retries only the graph's
  duplicate-resource error for the current candidate and propagates other errors unchanged.
  Use the returned handle or view for subsequent bindings and indirect dispatch. Keep delegated
  primitive IDs distinct as well, since published primitives may allocate their own scratch.

See [script gates](./script-gates.md#architecture-and-contributor-departures) for entry resolution,
root-file coverage and infrastructure exceptions.

Recipe implementation form and result compatibility are separate acceptance checks. Moving raw
kernels into a contributor or adopting `RecipeBuilder` completes only the implementation check.
Before declaring result compatibility complete, verify every overload and optional-stage branch
returns typed `contributors`, `outputs`, `intermediates` and a `status` with named `stages`.
Preserve documented packed destinations when adapting a result. `addPopulationSupportAlignmentRecipe`,
for example, supplies `intermediates: {}` and named scalar views in `status.stages`. Those views
alias the four words of the caller's `output.status` when supplied, or of a graph-owned destination
otherwise. They require no additional GPU commands.

## 2. Parallel by construction

- No kernel loops over a data-sized range (rows, cells, pairs, points) in a single invocation. Totals, counts, minima, argmax, convergence tests and compaction use the published primitives (`GPUReduction`, `GPUScan`, `GPUCompaction`, `GPUSort`) or the core helpers built on them (`scan-total`, `sorted-segment-sums`, `load-balanced-for-each`).
- A loop inside one invocation may run over a bounded neighbourhood, a capacity, or a small dense system.
- A contributor that cannot meet this rule (an exact exhaustive search, a small dense factorization) is registered with `tier: 'reference'` and a documented maximum size, says so in its class documentation, and enforces the maximum at construction.

See [script gates](./script-gates.md#single-invocation-loop-checks) for loop detection, reviewed
allowances and citations of enforced bounds.

## 3. Candidates through an index

- Pair and neighbour candidates come from the published grid index, the BVH, or a sort plus search. Brute force over all pairs is an explicit option with a named cap. It is never the silent default above that cap.

## 4. Iteration with a budget

- Rounds are gated on the GPU (`createWGSLDispatchGate`), so finished rounds dispatch no work.
- A contributor whose command node count grows with a prop computes the count at construction, exposes it as `estimatedCommandNodeCount`, and calls `validateCommandNodeBudget`. When the count includes published primitives that do not expose theirs (`GPUSort`, `GPUScan`, a BVH build), the estimate is an upper bound with a named allowance, and a test checks that the real count does not exceed it. A contributor whose legitimate configurations exceed the shared budget passes its own named maximum with the measured justification (`GPUDelaunayTessellation` does).
- An iteration that stops at its limit publishes what it has and reports `converged = 0` and `iterationLimitReached = 1`. It does not withhold the result.

## 5. Per-frame parameters

- A numeric prop that does not change a buffer shape or a loop bound is read from a parameters view filled by a `getGPU<Name>ParameterValues` packer (hosted in a `GPUParameterBuffer`), so changing it does not recompile.
- Row counts, capacities, slice counts, and which optional views exist are compile-time. The class documentation lists each prop under "per-frame" or "compile-time".
- Snapshot compile-time scalars, options and nested port maps before validating them at construction. Keep the identities of GPU views and buffers so their contents remain per-frame inputs; later mutation of the caller's props must not change validated shapes or bindings. The chunk-contributor authoring fixture in `modules/analysis/test/analysis-core/graph-chunk-dispatch.test-utils.ts` demonstrates this for options.
- For a complete props record, `captureContributorProps(input, defaultId, fields)` reads the ID once and checks that the rules cover optional fields and every union alternative. Use `true` for scalars and live resources, nested rules for port maps and a capture function for arrays, grids and other domain records. Use `captureWritableStatusFields` in the status rule so unsupported destinations are checked before the record is copied. Validate and bind from the returned `props`.
- Pass a literal tuple of keys (or a key constant declared `as const`) to the internal `captureConstructionFields` helper. The inferred return type exposes only the selected keys. When the key list is genuinely computed at run time, use `captureConstructionFieldSubset`, whose result types every selected field as optional. Never cast a selection back to the whole props type. Keep that type through validation and deferred graph factories. Select and copy nested option and output maps explicitly. Retain graph views and buffers by identity.

Mesh heat geodesics and `GPUMeshHelmholtzHodge` (including its named graph operation) capture
`toleranceSquared` at construction. Published luma.gl 10.0.0 `GPUJacobiPCG` takes a host scalar
tolerance. Revisit both exceptions when published PCG accepts a GPU scalar tolerance.

`GPUAnalysisAwareCodecSelection` captures `task.core` as a fixed grid-local row mapping shared with
the task adapter. Changing its origin or extent requires graph redeclaration, even when the new
origin uses the same extent. Tolerance remains a per-frame parameter.

## 6. Declared context

- A contributor that reads coordinates takes `spatialContext` and resolves it with `resolveGPUSpatialContext`. A contributor that only supports one coordinate space says which and rejects the others at construction.
- Raster and terrain contributors take the published `GPURasterBand` and the raster grid, honour `cellSizeMode` wherever a ground distance, slope or area is computed, and read the affine from parameters, not from shader literals.
- Time follows `GPUTemporalContext`, resolved with `resolveGPUTemporalContext` and a
  `GPUTemporalContextSupport` declaration. The [temporal-context guide](../docs/api/gpu-spatial-analysis/temporal-context.md#resolving-and-checking)
  describes the supported encodings, units and axis checks.

## 7. One no-data rule

- An input row filter is `mask` (`uint32`, nonzero keeps the row). An output flag is `validity` (`uint32`, nonzero is valid).
- Rasters carry no-data in the band's validity. NaN marks a missing float value inside a kernel; it is not the only way a caller can mark no-data.
- Missing keys and categories are `0xffffffff`.

## 8. One output layout

- Variable-length output is a `GPUCompactOutput`: `count` is clamped to capacity, `status.requiredCount` holds the unclamped requirement, `status.overflow` is one when rows were dropped.
- `count` is the number of output rows of the primary output (features for geometry, pairs for joins).
- Geometry output carries the source row of each output feature. Output derived from two inputs carries both. A `GPUGeneratedGeometryPort` carries the input feature row in `sourceFeatureRows` and can also carry caller identities in `sourceFeatureIds` and input part rows in `sourcePartRows`. Segment ring assembly publishes shell groups as `polygons.shellGroups` on `GPUSegmentRingAssemblyOutput`.
- In `GPUCompactPairPort`, `leftRows` and `rightRows` are input row indices, never application IDs. Both arrays are readable only on `[0, status.count)`; tail bytes are unspecified across submissions.

## 9. Named status

- Scalar status uses the port types in `analysis-core/contracts/status.ts`. Use the existing field names; do not invent synonyms (`candidateCount`, `truncated`). `status.complete` is the published predicate that the promised result or named stage is complete; document which result or stage it certifies and account for supplied loss evidence before setting it.
- `GPUCompletenessStatusPort.complete` is optional: 1 certifies the whole documented result and 0 does not. In `GPURecipeStageStatusPort.status`, it certifies only the stage named by `stage`, not the whole recipe. An absent certificate never implies completeness; existing optional status inputs remain optional.
- A supplied `complete` certificate has the opposite polarity from loss flags: `complete = 0` means incomplete, while `complete = 1` certifies completeness. A consumer must account for this in whole and chunked inputs or reject the unsupported certificate; it must not ignore it or require every stage scalar to be zero. All status scalars and recipe codes contain exactly one uint32 row, never a per-row array.
- The shared bounded-result vocabulary does not promise a writer for every optional word. Concrete writable status types select only supported fields and reject unsupported requested views before snapshotting; every accepted output word has a writer on every route.
- `uncertainCount` is the exact number of classifications resolved through the documented fallback. `unresolvedCount` counts work still unresolved after the named stage; these counts describe different outcomes.
- An intermediate capacity that was too small is `candidateOverflow`. It is not folded into `overflow`.
- For derived spatial weights, `candidateOverflow` reports inherited or intermediate capacity loss. The result publishes `complete` whenever an input supplies a certificate. A zero input certificate clears `complete` and sets the optional caller-owned one-row uint32 `output.status.inputIncomplete` for that submission (maintainer decision of 2026-12-01, reversing CPL-03).
- A consumer of a supplied incomplete-result status propagates it in its own status, suppresses dependent results, or refuses/falls back; it never ignores the flag. Compact `requiredCount` counts accepted rows reaching the final stage, before output truncation; it is a lower bound after candidate loss or uint32 saturation.
- A deliberate approximation sets `approximation`.
- Per-row status words document every bit in the output type.
- Status is never read back inside a contributor.

### Composing network and statistical results

- `GPUNetworkTopology` is explicitly sized: `offsets.length - 1` is its node count. A noding result may have spare node capacity; pass the full result as a `GPUNodedNetworkTopologyPort` to a consumer supporting that port, retaining `nodes.status.count`, optional overall build status and required piece count/overflow, plus supplied candidate/vertex diagnostics, by view identity. Only node rows in `[0, nodes.status.count)` are live. Search convergence does not certify source-network completeness. Noding's legacy `status.uncertainCount` counts uncertified pairs left unsplit, not fallback successes; its overall `overflow` also includes tolerance-grid range failure. These producer-specific meanings remain on the handoff; a canonical stage adapter must map uncertified pairs to `unresolvedCount`.
- Reusing network CSR as spatial weights requires strictly ascending, unique neighbors within each row, no self pairs, and finite non-negative weights. Check these with `GPUSpatialWeightsValidation` or `computeSpatialWeightsValidationOnCPU`, choose how to aggregate parallel edges and explicitly define statistical weights; travel costs do not automatically represent statistical influence.
- `GPURegressionModelResult` includes GTWR and panel-error ML kinds. The panel-error ML reader requires and returns the fitted `effects` mode. Its `absorbedEffectCount` is `N` for `'unit'`, `T` for `'time'` and `N + T - 1` for `'twoWay'`, given `N` entities and `T` periods. `parameterCount` adds the predictors and lambda to that count, with one absorbed-intercept placeholder in the coefficient table. When a failed fit withholds its row count, optional `periodCount` supplies `T`. Without either count, `absorbedEffectCount` and `parameterCount` are `NaN` for time and two-way effects. Numeric status codes and coefficient and likelihood conventions remain estimator-specific. Optional `name`, `reason`, `excluded` and `failed` add named evidence alongside the existing status fields.
- The common panel-error builder requires an explicit positive integer `parameterCount` including all absorbed effects; it preserves finite likelihood with all three information criteria unavailable (`null`). The GTWR builder requires explicit finite non-negative `tr(S)` as `parameterCount`, counts `tr(S) + 1` for AIC and Schwarz, and uses the Hurvich AICc correction unless a published AICc override is supplied.
- Model readers can supply `regularization: {kind: 'ridge', lambda}` (finite non-negative lambda in the estimator's design scale) and an `inferenceMethod` description such as `'ridge-approximate'` for penalized inverse-normal-matrix uncertainty. The common builder validates and copies this metadata; it does not change coefficients, likelihood or status. Unknown regularization kinds and invalid penalty values are rejected. Omitted metadata preserves the reader's documented convention and does not certify an unpenalized fit.
- Analytic APIs use `GPUAnalyticAlternative` (`'two-sided'`, `'greater'`, `'lesser'`); permutation methods retain the wider `GPUInferenceAlternative`, including `'folded'` and `'directed'`. Quantile LISA can describe its inclusive rules or explicit `'geoda-legacy'` rule with `GPUInferenceMetadata<GPUQuantileLISAAlternative>`, without extending the shared tail union.
- Optional inference metadata `pValueConstruction` distinguishes `'upper-tail-count'` from `'doubled-minimum-tail'`. Scientific sidedness alone does not determine the counting formula: with 19 draws and zero exceedances, one maximum statistic addressing a two-sided question has add-one floor `1/20 = 0.05`, while a doubled minimum tail has floor `2/20 = 0.1`. Existing metadata without this field remains valid and leaves the counting convention unspecified here.

## 10. Named limits

- Construction-time checks throw an `Error` whose message starts with the contributor ID and names the prop and the accepted range. Use `validateCapacity`, `validateMaximumCount`, `validateFiniteNumber`, `validateViewLength`, `validateRequirement`. Do not use bare `assert`.
- Limits are named constants with a comment that says why the limit exists (a binding size, exact float32 integers, a per-thread array, a reference-tier algorithm).
- Row-proportional scratch is checked against the storage binding size with `validateGPUStorageBindingByteLength` or `getStorageBindingElementLimit`. These need the device, so they run at the start of `getCommandNodes`, before any node is created; every other check runs in the constructor.
- Inputs are single packed views unless the class documents chunked input.

## 11. Shared numerics

- Random numbers come from the Philox stream with a registered purpose.
- Sums that must not depend on thread order use the fixed-point accumulator or a fixed-order tree.
- Do not rely on float compensated summation or float error-free transformations (`two-sum`,
  `two-product`, `fma` residuals): shader compilers can reassociate away the correction. Use the
  fixed-point accumulator or `sorted-segment-sums.ts` for data-sized sums. For a bounded serial
  walk, use `getAdditionRoundingError(first, second, sum)` from `ADDITION_ROUNDING_ERROR_WGSL`
  in `analysis-core/kernels/addition-rounding-error-wgsl.ts`, or a direct formula that avoids
  differencing large sums. Do not promise bitwise CPU/GPU loop-sum parity without a fixed order
  enforced by integer or bit operations.
- Do not fill a local integer lookup table solely with a constant-trip-count loop before a
  dynamic-index read. This includes module-scope `var<private>` arrays. Prefer a literal initializer
  or module-scope `const`; otherwise use a runtime-bounded fill, or eliminate the table when the
  index is the value. Do not assume another array size or a float/vector table is a general cure.
  The compiler investigations, reproductions and measured exceptions are retained in
  [shader-compiler findings](./findings.md#shader-compiler-findings);
  [the workaround register](./upstream-workarounds.md#6-shader-compiler-behaviour-that-kernels-work-around)
  names the focused regression specs to rerun after browser, OS or luma.gl upgrades.
- Orientation and intersection tests on lattice coordinates use the exact WGSL in `analysis-core/kernels`.
- An `atan2` whose second argument can be exactly zero (a negation, difference or product can be -0.0) calls `guardedAtan2` (`GUARDED_ATAN2_WGSL` in `analysis-core/kernels/wgsl-common.ts`), because some GPUs return `-sign(y)·π/2` for `atan2(y, -0.0)` and NaN for `atan2(0, 0)`.
- Do not copy a small dense solver, a float test, a binary search or a distance function into a contributor when `analysis-core` has one. Add the missing one to `analysis-core`.

## 12. Registry

- Every exported contributor has an entry in the operator catalog (`@luma-contributors/analysis/catalog`, source in `gpu-spatial-analysis/ontology`) with its package, tier, limits, coordinate model and reference.
- Catalog registration identifies both the public package entry point and export name, including barrel aliases. Same-name exports in different entry points require separate records.
- A new contributor adds its catalog entry, a docs heading and a kernel-audit case in the same change.

## 13. Public surface

- `analysis-core` is the public home of the contract. Domain entry points export contributors.
- An entry barrel may `export *` from another barrel, never from an implementation file. A new
  public name must complete a named caller or author task.
- Symbols marked `@internal` are not exported from an entry barrel.
- The `internal-export` checker also follows public props aliases, inheritance and nested object
  members, public instance members of class-typed props, callback return types, and visible constructor
  and method signatures. Static members are excluded when following an instance type. Imported
  aliases, namespace imports,
  generic arguments and literal-key `Pick`/`Omit` are resolved without typechecking. Private and
  protected members and implementation signatures hidden by overloads are excluded. Keep composition
  switches in non-barrel factories; an `@internal` comment on a public prop does not hide it.
- Never re-export a luma.gl symbol (AGENTS.md, upstream-first).

## 14. Operation form and CPU twins

Contributors can run in a published luma.gl `GPUGraph` beside CPU stages (`GPUCPUOperation`), and
a contributor can have a CPU twin that takes its place in the graph. See the
[CPU suitability research](./findings.md#cpu-versus-gpu) for the survey,
measurements and candidates, and the roadmap for open work (CPU items). Import
`GPUContributorOperation` and the `getCPUOperation<Type>Rows` helpers from
`@luma-contributors/analysis/analysis-core`. Graph compilation lowers contributor operations
through luma.gl's built-in command-operation lowerer. Read input ports with `getView(port, format)` or a readonly tuple of accepted
formats; the one-argument overload reads output ports and checks their declared format.

- **Fixed ports.** When formats are fixed and output capacity follows an input,
  a `GPUGraphOperation` can bind named ports directly. See
  [great-circle pairs](../modules/analysis/src/gpu-spatial-analysis/geometry-measures/gpu-great-circle-pairs.ts).
  Its lowering uses the existing contributor, preserves the packed dispatch and delegates
  aligned chunks to the contributor's chunk plan. This contributor has no persistent resources.
  For a contributor that owns resources, retain its explicit lifecycle.
- **Operation form.** `GPU<Name>Operation extends GPUContributorOperation`, in
  `gpu-<name>-operation.ts` beside the contributor. Where `GPU<Name>Operation` is already an
  exported name, use `GPU<Name>GraphOperation` (`GPULocationAllocationGraphOperation`). Its
  `<Name>OperationProps` type uses graph value names in place of contributor views. The operation
  declares the ports and builds the contributor. Operation preflight validates declared graph value
  names, output formats and output lengths at construction. When a port resolves, the bridge
  requires exactly one chunk and passes through its existing layout. The contributor constructor
  validates the layout and algorithm-specific props once per constructed contributor. Put both files
  in a family directory as required by section 1. The operation keeps a contributor that owns GPU
  resources and destroys it when the next run replaces it. Call the operation's `destroy()` after
  destroying the compiled graph.
- **CPU twin.** `CPU<Name>Operation extends CPUAnalysisOperation`, in `cpu-<name>-operation.ts`, built from the same `<Name>OperationProps`. It reads and writes the same graph values as the operation form: the same formats, lengths and layouts, including status words, counts and missing-value codes. A props object that builds one builds the other.
  Use `getContributorOutputDeclarations` from `analysis-core/operations/contributor-output-declarations`
  inside analysis to convert the validated output ports to graph descriptors shared by both forms.
- **The computation is a function.** The twin's `execute` calls an exported pure function `compute<Name>OnCPU` in the same file, which takes and returns typed arrays and can be used without a graph. An existing public CPU function (such as `fitVariogramModel`) is called, not copied.
- **When to write a twin.** When the contributor is serial by nature, capped at a few thousand rows, unrolls rounds into command nodes, or needs precision the shader lacks, and its inputs and outputs are plain vectors. Not for raster or texture work, and not for large data-parallel work: a CPU stage pays a readback and an upload (measured on the test GPU through luma.gl 10.0.0-alpha.12: 0.7 ms for 1,000 rows of `float32x2`, 11 ms for 100,000, 90 ms for one million).
- **Float64 inside, one rounding at the output.** The twin computes in float64 and rounds to the output format once. It keeps the output contract of sections 7 to 9: `count` clamped to the output length, `requiredCount`, `overflow`, `validity`, `0xffffffff` for a missing key.
- **Limits and input checks.** A twin validates its props at construction with the helpers of section 10. `compute<Name>OnCPU` also checks the arrays it is given as it reads them (lengths that must agree, offsets that must be nondecreasing and in range) and throws an `Error` that names the argument. This is not the per-row CPU validation that AGENTS.md rules out for contributors: the rows are already on the CPU. Where the GPU contributor defines a result for such input (a clamp, a status), the twin returns that result instead of throwing. It keeps a limit of the contributor only where the output layout needs it; a limit that existed for the GPU's sake (a per-thread array, a command node budget) is dropped, and the class documentation says so.
- **Differences are documented.** The documentation of `compute<Name>OnCPU` has a list headed "What differs from the GPU contributor": tolerance, tie-breaking, statuses the twin never sets, inputs the GPU refuses and the twin accepts. An empty list is stated as "Nothing".
- **Two specs.** A `.node.spec.ts` checks `compute<Name>OnCPU` against an oracle that is not the same code: a committed fixture, a closed form, a hand-computed case or a different algorithm. A test reference that was promoted into the twin no longer counts as its oracle. A headless spec runs both operations on the same inputs through `runOperationGraph` (`test/utils/mixed-execution-test-utils.ts`) and compares every output with a stated tolerance, on ordinary input and on one edge case (empty, overflow or invalid input).
- **Current execution support.** The workspace integration target is luma.gl **10.0.4**;
  see [the package contract](./release-package.md#tested-dependencies-and-accepted-peers) for the
  accepted peer range. Mixed execution and the local adapters have different boundaries:

  | Layer | Supported values and layout | Copies and submission boundaries |
  | --- | --- | --- |
  | Published mixed CPU/GPU executor | Numeric `float32`, `sint32` and `uint32` vectors with one to four components, including multiple chunks and declared `chunkLengths`; scalar inputs are supported. CPU callback results may contain multiple chunks matching the declared shape. Textures, state vectors, list offsets and validity bitmaps are unsupported. | GPU-to-CPU transitions read back; CPU-to-GPU transitions upload. CPU-only stages also materialize callback chunk snapshots from caller-owned CPU buffers; one packed CPU input therefore still incurs this executor copy. Each GPU operation is a separate stage/submission. |
  | Contributor operation bridge | Every resolved contributor port must have exactly one chunk. Contributors validate the layouts they require. | A chunk-capable contributor can still be used directly through `getCommandNodes(graph)`. |
  | Local `getCPUOperation<Type>Rows` helpers | Numeric vector inputs of the requested format; scalars are rejected by these row helpers. | Borrows the callback snapshot for one chunk; calls `input.pack()` for multiple chunks, allocating an additional packed copy after the executor's chunk materialization. Borrowing here does not promise the caller's original buffer identity. Treat the returned rows as read-only. |

  These are source-verified boundaries, not a new GPU measurement. The transfer timings above remain
  dated measurements of the older release, not performance claims for the integration target.
- **Reference tier.** A contributor registered with `tier: 'reference'` (section 2) should have a twin, and its documentation should name the twin as the path to prefer.
- **Hosted ensemble search (GN-DIFF-02).** `GPUEnsembleCMAES.run()` needs a completed GPU
  score readback before it can sample the next generation. The matched operation forms apply at
  the single-population boundary through `GPUEnsembleCMAESBatchOperation` and
  `CPUEnsembleCMAESBatchOperation`. `computeEnsembleCMAESOnCPU` shares the hosted result
  and status contract. See the [ensemble fitting contract](../docs/api/analysis-core/fitting-kernels.md#gpuensemblecmaes).
