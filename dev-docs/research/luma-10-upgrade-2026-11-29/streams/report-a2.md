**A2 retained the local kernel.** luma.gl 10.0.0 supports caller-owned CSR, masks, and sentinel neighbors, but its capped labels and convergence flags can differ on valid inputs. None of the five calls to `createMaskedWeakComponentNodes` can switch under the bit-for-bit requirement. The sixth file, `GPUAZPRegions`, uses a separate contiguity algorithm. I made no source or spec edits. The only file written was the requested scoped [TypeScript config](/Users/robertchristie/Documents/GitHub/luma-contributors/.typecheck/a2/tsconfig.json).

### Contract comparison

| Behavior | Local kernel | luma.gl 10.0.0 views API |
|---|---|---|
| Labels and direction | `uint32` labels start at each vertex’s own index. At a fixed point, each vertex has the minimum index in its weak component. Each stored edge connects both endpoints, so forward-only CSR works. | Same representative and direction semantics for enabled vertices on complete CSR. |
| Masks and sentinels | No mask ports. Callers can encode removed edges as out-of-range neighbors, including `0xffffffff`. A vertex with all incident edges removed labels itself. | Also skips neighbors `>= vertexCount`. Optional nonzero `adjacencyMask` entries enable slots. Optional nonzero `vertexMask` entries enable vertices, and both endpoints must be enabled. Excluded vertices get `0xffffffff`. |
| Round cap and convergence | The helper takes the caller’s round count without a default or range check. Each round clears a change word, then pulls the minimum from the current label, its parent, and the row’s neighbors and pushes that minimum back. The optional `uint32` status is `1` only if the final round made no change. | Defaults to 32 rounds and accepts safe integers from 1 to 1,024. Each round hooks the higher current label to the lower one per edge, then runs a separate pointer-jump pass. The optional `uint32` status is `1` only if neither pass changed anything in the final round and the CSR passed the overflow check. |
| At the cap | Publishes the labels from the last scheduled round, even if `converged = 0`. | Also publishes the last round’s labels for complete CSR. The different round can change both the labels and the round at which the flag becomes `1`. |
| Incomplete CSR | Clamps each row’s start and end to neighbor capacity and processes the stored prefix. It can report convergence on that prefix. | If `offsets[vertexCount] > neighbors.length`, publishes all `0xffffffff` labels and `converged = 0`. The views API has no port for independent producer loss when the final offset fits. |
| Command nodes and empty inputs | `1 + 2 × rounds`, plus one final node if status is requested. It declares that sequence even with zero vertices or zero neighbor capacity. Valid empty inputs produce identity labels where there are vertices and `converged = 1` when requested, for a positive round count. | With vertices and nonzero neighbor capacity, `1 + 2 × rounds` without status and `1 + 3 × rounds` with status. Zero neighbor capacity uses initialization only. Zero vertices emits no nodes without status, or one initialization node with status. A valid empty input reports `1` when status is requested. |

[Local implementation](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/src/analysis-core/kernels/masked-weak-components.ts:34) · [Published view types](/Users/robertchristie/Documents/GitHub/luma-contributors/node_modules/@luma.gl/graph/dist/gpu-graph-algorithms/gpu-graph-connected-components.d.ts:4) · [Published round validation](/Users/robertchristie/Documents/GitHub/luma-contributors/node_modules/@luma.gl/graph/dist/gpu-graph-algorithms/gpu-graph-connected-components.js:54) · [Published pass implementation](/Users/robertchristie/Documents/GitHub/luma-contributors/node_modules/@luma.gl/graph/dist/gpu-graph-algorithms/gpu-graph-connected-components-internals.js:59)

A source trace shows the difference on the forward path `0 → 1 → 2`. If the local invocations read their initial labels before any writes, round one leaves `[0, 0, 1]`. The upstream hook followed by its synchronized jump leaves `[0, 0, 0]`. With a two-round cap, the local second round still changes vertex 2 and reports `0`, while upstream reports `1`. A source trace on the reciprocal path `0—1—2—3` with row order `2, 3, 0, 1` likewise gives local `[0, 0, 0, 1]` and upstream `[0, 0, 0, 0]` after one round. These are legal execution traces, not GPU measurements.

### Effect by file

| File | Why it retains its current implementation |
|---|---|
| `gpu-network-analytics-columns.ts` | Publishes the capped labels directly, with optional convergence and a configurable cap. It also passes the caller’s CSR directly, so the upstream fail-closed overflow behavior would replace the local prefix behavior. [Component ports](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/src/gpu-network/network-analysis/gpu-network-analytics-columns.ts:358) |
| `gpu-network-statistics.ts` | Builds sentinel-masked adjacency, then counts live vertices by the labels returned at the cap. On the four-vertex trace, the local labels yield two buckets of sizes 3 and 1, while the upstream labels yield one bucket of size 4. The final summary also exposes the convergence flag. [Label consumption](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/src/gpu-network/network-statistics/gpu-network-statistics.ts:603) · [Summary status](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/src/gpu-network/network-statistics/gpu-network-statistics.ts:992) |
| `sparse-resistance-system.ts` | Labels reciprocal positive-conductance edges. The solver uses both label equality and convergence to classify source-to-sink reachability. Its command-node estimate also budgets two nodes per connectivity round with status enabled. [Component call](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/src/gpu-spatial-analysis/landscape-ecology/sparse-resistance-system.ts:237) · [Solver reachability](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/src/gpu-spatial-analysis/landscape-ecology/sparse-resistance-solver.ts:109) · [Budget](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/src/gpu-spatial-analysis/landscape-ecology/sparse-resistance-connectivity.ts:48) |
| `gpu-redcap-single-linkage.ts` | Publishes capped labels from the retained tree slots and derives exhaustion from the convergence word. Its estimate assumes two nodes per round. It also accepts a convergence view with more than one row and writes the first row, whereas upstream requires an exact one-row view. Its independent weights-loss suppression is still required. [Validation and budget](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/src/gpu-spatial-analysis/redcap-regions/gpu-redcap-single-linkage.ts:253) · [Component outputs](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/src/gpu-spatial-analysis/redcap-regions/gpu-redcap-single-linkage.ts:487) · [Loss suppression](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/src/gpu-spatial-analysis/redcap-regions/gpu-redcap-single-linkage.ts:566) |
| `gpu-terrain-spike-repair.ts` | A three-pixel strip can emit the forward-path fixture using its fixed right/down slots. Its convergence flag controls whether valid pixels publish repaired outputs or are marked unresolved. Sentinel compatibility alone does not preserve that result. [CSR producer](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/src/gpu-terrain/terrain-decode/gpu-terrain-spike-repair.ts:475) · [Repair decision](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/src/gpu-terrain/terrain-decode/gpu-terrain-spike-repair.ts:824) · [Published labels](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/src/gpu-terrain/terrain-decode/gpu-terrain-spike-repair.ts:894) |
| `gpu-azp-regions.ts` | Has no call to the shared helper. Its distinct pass derives a same-region edge predicate from live labels, gates further GPU rounds, then counts invalid rows and extra component roots. A generic convergence word cannot reproduce that count or the caller’s independent weights-loss suppression. [Round and predicate](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/src/gpu-spatial-analysis/spatial-regionalization/gpu-azp-regions.ts:529) · [Invalid-count calculation](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/src/gpu-spatial-analysis/spatial-regionalization/gpu-azp-regions.ts:678) · [Loss suppression](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/src/gpu-spatial-analysis/spatial-regionalization/gpu-azp-regions.ts:1299) |

### Checks

- `node node_modules/typescript/bin/tsc -p .typecheck/a2/tsconfig.json` passed for the helper, all six files, and the direct source-assertion spec.
- The following passed with **66 spec files and 422 tests**. The direct kernel reference is a source assertion in `upstream-drafts.node.spec.ts`.

  ```zsh
  yarn vitest run --project node modules/analysis/test/analysis-core/upstream-drafts.node.spec.ts modules/analysis/test/{gpu-network/{network-analysis,network-statistics},gpu-spatial-analysis/{landscape-ecology,redcap-regions,spatial-regionalization},gpu-terrain/terrain-decode}/**/*.node.spec.ts
  ```

- GPU execution remains pending for the lead. The 65 ordinary headless specs in the requested directories are listed below.

### Headless specs for the lead

Paths below are relative to `modules/analysis/test`. `gpu-spatial-analysis/landscape-ecology` has no headless specs. The resistance GPU coverage lives in `urban-ecology`, and the existing sentinel regression lives in `analysis-core`.

```text
gpu-network/network-analysis/
  analytics-columns-status-oracles.spec.ts
  gpu-network-analytics-columns.spec.ts
  gpu-network-neighborhood-local-hops.spec.ts
  gpu-network-neighborhood.spec.ts
  gpu-network-path-extraction.spec.ts
  gpu-network-service-areas.spec.ts
  network-neighborhood-output-oracles.spec.ts
  network-path-extraction-operation.spec.ts
  network-path-extraction-output-oracles.spec.ts
  network-path-wave3.spec.ts
  network-service-areas-operation.spec.ts
  network-service-areas-stopping-status.spec.ts
  parity-wp3-analytics-columns.parity.spec.ts
  parity-wp3-neighborhood.parity.spec.ts
  parity-wp3-path-extraction.parity.spec.ts
  parity-wp3-service-areas.parity.spec.ts
  path-extraction-status-oracles.spec.ts
  review-rounded-facility-ties.spec.ts
  routing-status-oracles.spec.ts

gpu-network/network-statistics/
  gpu-network-statistics-hub.spec.ts
  gpu-network-statistics.spec.ts

gpu-spatial-analysis/redcap-regions/
  redcap-audit-b.spec.ts
  redcap-iteration-count.spec.ts
  redcap-packed-output.spec.ts

gpu-spatial-analysis/spatial-regionalization/
  azp-objective-reduction.spec.ts
  azp-regions-operation.spec.ts
  gpu-azp-regions.spec.ts
  gpu-max-p-regions.spec.ts
  gpu-region-partition-evaluation-between.spec.ts
  gpu-region-partition-evaluation-nonfinite.spec.ts
  gpu-skater-regions-gain.spec.ts
  gpu-skater-regions-nonfinite.spec.ts
  gpu-spatial-regionalization-scale.spec.ts
  gpu-spatial-regionalization.spec.ts
  gpu-spatial-weights-minimum-spanning-tree-nonfinite.spec.ts
  gpu-ward-mutual-nearest.spec.ts
  gpu-ward-regions.spec.ts
  max-p-regions-operation.spec.ts
  moran-final2-regionalization.spec.ts
  parity-wp1-minimum-spanning-tree.parity.spec.ts
  parity-wp1-region-partition-evaluation.parity.spec.ts
  parity-wp1-skater.parity.spec.ts
  partition-budget.spec.ts
  partition-evaluation-loss-recovery.spec.ts
  partition-loss-recovery.spec.ts
  partition-max-p-loss-recovery.spec.ts
  partition-provenance.spec.ts
  regionalization-audit-azp.spec.ts
  regionalization-audit-evaluation.spec.ts
  regionalization-audit-loss.spec.ts
  regionalization-audit-max-p.spec.ts
  regionalization-audit-twins.spec.ts
  regionalization-b-review.spec.ts
  regionalization-b.spec.ts
  regionalization-review.spec.ts
  skater-regions-operation.spec.ts
  standardize-columns.spec.ts
  ward-regions-operation.spec.ts
  weights-forest-review.spec.ts
  weights7-chunked-region-partition-evaluation.spec.ts

gpu-terrain/terrain-decode/
  gpu-terrain-rgb-decode.spec.ts
  gpu-terrain-spike-repair.spec.ts
  spike-repair-component-labels.spec.ts
  terrain-decode-status-oracles.spec.ts
  terrain-spike-repair-reuse.spec.ts

gpu-spatial-analysis/urban-ecology/
  raster-resistance-connectivity.spec.ts
  sparse-resistance-connectivity.spec.ts
  sparse-resistance-solver.spec.ts

analysis-core/
  upstream-drafts.spec.ts
```

### Updates outside A2 ownership

- **Workaround register.** Mark the row **partially satisfied in 10.0.0, local kernel retained**. Caller CSR, vertex and slot masks, sentinel handling, and converged minimum-index labels for complete CSR are available. Capped labels and flags, the command-node budget, and caller-specific loss handling remain migration requirements. Identify AZP as a separate algorithm. [Register row](/Users/robertchristie/Documents/GitHub/luma-contributors/dev-docs/upstream-workarounds.md:388)
- **Caller CSR draft.** Record the published degree, weak-component, and modularity views entry points, with their operation-specific shapes. Keep the common CSR contract, independent producer completeness input, and BFS/SSSP view ports open. Degree’s sentinel filtering currently requires the neighbor-plus-vertex-mask form. Update the deletion criteria to require capped-label and status parity, command-budget parity, and caller loss handling. Preserve the alpha.16 examples as historical baselines or update their associated spec assertions with the draft. [Draft](/Users/robertchristie/Documents/GitHub/luma-contributors/dev-docs/upstream-drafts/03-caller-csr-and-masks.md:3) · [Published exports](/Users/robertchristie/Documents/GitHub/luma-contributors/node_modules/@luma.gl/graph/dist/gpu-graph-algorithms/index.d.ts:5) · [Degree view types](/Users/robertchristie/Documents/GitHub/luma-contributors/node_modules/@luma.gl/graph/dist/gpu-graph-algorithms/gpu-graph-degree.d.ts:7)