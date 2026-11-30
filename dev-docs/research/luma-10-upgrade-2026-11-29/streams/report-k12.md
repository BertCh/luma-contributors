Stream k12 now uses `GPUBufferCapture` for streamed coordinate and single-validity packing. The Node regression passed before and after the switch with identical packed bytes and the same six scheduled node IDs in the same order.

- [analysis5-streamed-weights.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/examples/deck/kepler-compute/src/analysis5-streamed-weights.ts:107) keeps the chunk loop, destination subviews, and node IDs. For the caller’s packed four-byte rows, upstream issues one copy with the original source offset, destination offset, and byte count. [Installed `GPUBufferCapture` implementation](/Users/robertchristie/Documents/GitHub/luma-contributors/node_modules/@luma.gl/graph/dist/gpu-core/gpu-buffer-capture.js:24)
- [analysis5-streamed-weights.node.spec.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/kepler/test/analysis5-streamed-weights.node.spec.ts:73) verifies exact coordinate and validity words, nonzero source offsets, empty chunks, and borrowed-buffer lifetime.
- [point-weights-streamed.spec.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/kepler/test/point-weights-streamed.spec.ts:36) adds a WebGPU case for cross-batch neighbors and a nullable coordinate column.

**Checks**

- `yarn vitest run --project node modules/kepler/test/analysis5-streamed-weights.node.spec.ts` passed all 4 tests before and after adoption.
- `yarn vitest run --project node modules/kepler/test/*.node.spec.ts` passed 3,137 tests across 376 files.
- `node node_modules/typescript/bin/tsc -p .typecheck/k12/tsconfig.json` reported 140 baseline JSX diagnostics in out-of-scope example files.
- `node node_modules/typescript/bin/tsc -p .typecheck/k12/tsconfig.json --jsx react-jsx` passed for the changed files, specs, and direct callers.

**Headless verification for the lead**

```sh
yarn vitest run --project headless modules/kepler/test/point-weights-streamed.spec.ts modules/kepler/test/point-weights-streamed-consumers.spec.ts
```

**Register update** — Mark caller-owned streamed chunk copies as adopted in luma.gl 10.0.0. Keep the separate multi-mask packing workaround because it writes to a transient buffer, which `GPUBufferCapture` rejects. No caller edits are needed. [Transient packing](/Users/robertchristie/Documents/GitHub/luma-contributors/examples/deck/kepler-compute/src/analysis-point-weights-cache.ts:377) · [Upstream destination check](/Users/robertchristie/Documents/GitHub/luma-contributors/node_modules/@luma.gl/graph/dist/gpu-core/gpu-buffer-capture.js:14)