Retained `GPUSnapshotTap` for all current callers. The added Node test compares it with luma.gl 10.0.0’s public `GPUBufferCapture`. Both copy the same eight bytes from a packed prefix at offset 4. On the second encode, the tap throws `single-frame snapshot arena is full` and preserves the first capture. The upstream node overwrites its output with `[4, 5]`. Existing assertions, exported APIs, validation messages, and node counts are intact. [Comparison test](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/test/computation-record/gpu-snapshot-tap.node.spec.ts:143)

`gpu-snapshot-tap.ts` routes every encode through the arena. The arena owns the private destination buffer, chooses the frame offset at encode time, and records the reservation alongside the frame label. `GPUBufferCapture` takes a fixed, graph-visible output view and emits one node per nonempty source view. Delegating the fixed case while preserving the tap contract would require an arena change outside this stream to expose the destination and separate frame reservation from copy emission. [Tap](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/src/computation-record/gpu-snapshot-tap.ts:110) · [Arena](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/src/computation-record/gpu-snapshot-arena.ts:160) · [Upstream implementation](/Users/robertchristie/Documents/GitHub/luma-contributors/node_modules/@luma.gl/graph/dist/gpu-core/gpu-buffer-capture.js:24)

**Checks**

- `yarn vitest run --project node modules/analysis/test/computation-record/gpu-snapshot-tap.node.spec.ts` passed all 4 tests.
- `yarn vitest run --project node modules/analysis/test/computation-record/*.node.spec.ts modules/analysis/test/gpu-spatial-analysis/urban-ecology/visibility-graph-metrics.node.spec.ts` passed 276 tests and failed one. The out-of-scope `SEAM-113` assertion should expect the installed default revision `@luma.gl/graph@10.0.0`. Its explicit historical revision fixtures still serve their original purpose. [Failing assertion](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/test/computation-record/computation-record.node.spec.ts:232)
- `node node_modules/typescript/bin/tsc -p .typecheck/a3/tsconfig.json` reported the same two diagnostics before and after the edit. The requested base config lacks the `@luma-contributors/analysis/testing` alias, which causes the lens test helper’s unresolved import and implicit `any`. The normal test config already declares the alias. [Scoped config](/Users/robertchristie/Documents/GitHub/luma-contributors/.typecheck/a3/tsconfig.json) · [Test alias](/Users/robertchristie/Documents/GitHub/luma-contributors/tsconfig.test.json:19)

**Headless pending for the lead**

- `modules/analysis/test/computation-record/computation-record-capture.spec.ts`
- `modules/analysis/test/gpu-spatial-analysis/urban-ecology/visibility-graph-metrics.spec.ts`
- `modules/lenses/test/computation-lenses/gpu-spatial-analysis/transpose-capture-review.spec.ts`
- `modules/lenses/test/computation-lenses/kernel-records.spec.ts`

**Workaround register wording**

> Partial in luma.gl 10.0.0. `GPUBufferCapture` preserves an intermediate in a fixed caller-owned output and replaces it on each encode. Retain `GPUSnapshotTap` and `GPUSnapshotArena` for named byte ranges, one graph node per tap, explicit `afterNode` ordering, frame labels, recorder annotations, and submission and discard accounting. Capacity-one arenas also enforce that accounting. [Register row](/Users/robertchristie/Documents/GitHub/luma-contributors/dev-docs/upstream-workarounds.md:280)