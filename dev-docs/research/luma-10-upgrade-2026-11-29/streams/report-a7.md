Retained the local max-p enclave-remainder kernel. The only file written was the requested [scoped TypeScript config](/Users/robertchristie/Documents/GitHub/luma-contributors/.typecheck/a7/tsconfig.json).

- **Per-start delegation exceeds the node budget.** With 2 rows and 64 starts, the local stage emits 54 nodes. For nonempty CSR, luma.gl emits at least 3 nodes per start, or 192 total, before mask generation and publication. Max-p uses the stage’s reported count in its constructor budget. [Local count](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/src/gpu-spatial-analysis/spatial-regionalization/enclave-remainder-components.ts:16) · [Caller budget](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/src/gpu-spatial-analysis/spatial-regionalization/gpu-max-p-regions.ts:434) · [Upstream pass schedule](/Users/robertchristie/Documents/GitHub/luma-contributors/node_modules/@luma.gl/graph/dist/gpu-graph-algorithms/gpu-graph-connected-components-internals.js:59)
- **Packing all starts exceeds the storage limit.** Upstream takes one packed CSR and requires one `uint32` per adjacency-mask slot. At max-p’s supported 8,388,608 input slots and 64 starts, duplicating the slots into one graph would require 2 GiB for the mask alone, against a 128 MiB binding limit. The local stage shares the CSR and checks label equality while traversing it. The A2 helper I inspected also accepts one CSR. [Upstream views](/Users/robertchristie/Documents/GitHub/luma-contributors/node_modules/@luma.gl/graph/dist/gpu-graph-algorithms/gpu-graph-connected-components.d.ts:4) · [Max-p slot limit](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/src/gpu-spatial-analysis/spatial-regionalization/gpu-max-p-regions.ts:83) · [Local traversal](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/src/gpu-spatial-analysis/spatial-regionalization/enclave-remainder-components.ts:103) · [A2 helper](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/src/analysis-core/kernels/masked-weak-components.ts:12)
- **Exact completion remains unverified for a replacement.** Max-p promises “Remaining unfinished regions are split only into their actual connected components.” Upstream guarantees minimum IDs once converged and performs one pointer jump per iteration. The local stage uses multiple jumps per round and gates dispatches on the GPU. The existing direct Node spec checks exact labels for connected and disconnected remainders and checks node-count reporting. [Max-p contract](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/src/gpu-spatial-analysis/spatial-regionalization/gpu-max-p-regions.ts:335) · [Upstream guarantee](/Users/robertchristie/Documents/GitHub/luma-contributors/node_modules/@luma.gl/graph/dist/gpu-graph-algorithms/gpu-graph-connected-components.js:16) · [Local compression and gate](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/src/gpu-spatial-analysis/spatial-regionalization/enclave-remainder-components.ts:130) · [Direct spec](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/test/gpu-spatial-analysis/spatial-regionalization/regionalization-review.node.spec.ts:306)

**Checks**

- `node node_modules/typescript/bin/tsc -p .typecheck/a7/tsconfig.json` passed for the kernel, its direct caller, and the direct spec.
- `yarn vitest run --project node modules/analysis/test/gpu-spatial-analysis/spatial-regionalization/*.node.spec.ts` passed all 263 tests across 35 files.

**Headless verification pending with the lead**

Run these specs under `modules/analysis/test/gpu-spatial-analysis/spatial-regionalization/`. Start with `regionalization-review.spec.ts`, which covers the connected enclave remainder.

- `regionalization-review.spec.ts`
- `gpu-max-p-regions.spec.ts`
- `max-p-regions-operation.spec.ts`
- `regionalization-audit-max-p.spec.ts`
- `regionalization-audit-loss.spec.ts`
- `partition-budget.spec.ts`
- `partition-max-p-loss-recovery.spec.ts`
- `partition-provenance.spec.ts`

**Workaround register**

Keep the max-p remainder stage local. The 10.0.0 API supports masked CSR for one graph. Max-p still needs batched same-label filtering over shared CSR and exact minimum roots within its existing node and storage budgets. Seed-ID and completed-region publication remain max-p policy. The register is the only follow-up outside this stream’s files. [Connected-components register row](/Users/robertchristie/Documents/GitHub/luma-contributors/dev-docs/upstream-workarounds.md:388)