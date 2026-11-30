Fixed chart measure widening for luma.gl 10.0.0. The signed and unsigned cases reproduced the failure in Node and passed after the fix. WebGPU confirmation is pending.

- [resident-chart-measure-widening.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/examples/deck/kepler-compute/src/resident-chart-measure-widening.ts:38) now passes `{format: 'float32'}` to the public `evaluate()` API so the resulting vector declares the same format as its cast chunks.
- [resident-chart-measure-widening.node.spec.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/kepler/test/resident-chart-measure-widening.node.spec.ts:15) covers two-chunk `sint32` and `uint32` inputs, exact values at the Float32 integer boundary, chunk order, and reservation release.

### Upstream report

**`@luma.gl/graph@10.0.0` retains the input format after a format-changing `mapGPUData()` transform.**

- **Input.** Register `@luma.gl/graph/gpu-simple-graph-cpu` under `'null'` with `backendRegistry.add()`, then create a `NullDevice` and a `sint32` `GPUVector` with chunks `[-2, 4]` and `[3]`. Evaluate `GPUVectorEvaluator.fromGPUVector(vector).mapGPUData(chunk => castData(chunk, {outputFormat: 'float32'}))` on that device. A `uint32` vector with chunks `[2, 4]` and `[3]` also reproduces it.
- **Observed.** Both materialized chunks are `float32`, but the enclosing vector declares `sint32` or `uint32`. Evaluation throws `GPUVector data chunks must share the declared format`.
- **Expected.** Evaluation returns a `float32` vector with the original chunk boundaries and converted values, as in alpha.16.
- **Cause.** Alpha.16 let the mapped evaluator infer its format from the first transformed chunk. In 10.0.0, `gpu-simple-graph/operation/gpu-vector-evaluator.ts:161` forwards the source format, and line 207 prefers it over the materialized chunk format. `gpu-simple-graph/operations/cast-data.ts:47` still declares the cast output as `float32`. The existing validator rejects the mismatch at `gpu-data/gpu-vector.ts:459`. The segmented-data branch and dataframe aggregation formats are outside this fixed-width failure path.

### Checks and handoff

- `node --input-type=module` with the NullDevice probe reproduced both format mismatches and confirmed that the explicit override returns exact Float32 values.
- `yarn vitest run --project node modules/kepler/test/resident-chart-measure-widening.node.spec.ts` reproduced the original error in both new cases before the fix.
- `yarn vitest run --project node modules/kepler/test/resident-chart-measure-widening.node.spec.ts modules/kepler/test/resident-chart-provider-widening.node.spec.ts` passed all four tests after the fix.
- `node node_modules/typescript/bin/tsc -p .typecheck/k13/tsconfig.json` reported only the two documented `TS2322` mask errors at lines 61 and 68 of the headless spec. It passed with that spec omitted. [Typecheck exclusion](/Users/robertchristie/Documents/GitHub/luma-contributors/test/kepler-compute-example-specs.json:46)

**Lead GPU check.** Run `yarn vitest run --project headless modules/kepler/test/resident-chart-group-runtime.spec.ts`, including “category charts reduce integer measures exactly and offer median and deviation.”

**Outside this stream.** The integer style cast needs the same explicit Float32 evaluation format. [style-host-runtime.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/examples/deck/kepler-compute/src/style-host-runtime.ts:311)