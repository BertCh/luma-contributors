# GPU active sets

Use the active-set producers in `@luma-contributors/analysis/analysis-core` when a packed
mask or a changing frontier identifies the rows that need work.

## `GPUActiveSet`

Supply a packed `uint32` `mask`. Each nonzero word selects its zero-based source row.
`output.ids` receives the selected IDs in ascending source order up to its capacity. Read
only the prefix of length `output.status.count`. `overflow` is one if the destination dropped
a suffix. An optional `requiredCount` destination receives the total before clamping. Empty
masks and zero-capacity outputs still write every supplied status destination.

```ts
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {GPUActiveSet, type GPUActiveSetOutput} from '@luma-contributors/analysis/analysis-core';

declare const graph: GPUCommandGraph;
declare const mask: GraphDataView<'uint32'>;
declare const output: GPUActiveSetOutput;

const activeSet = new GPUActiveSet({mask, output, workgroupSize: 64});
graph.add(activeSet);
// When adding an indirect consumer, append its dispatch updater first.
const dispatch = activeSet.getDispatch(graph);
graph.add(dispatch.updateNode);
```

Give the consumer `dispatch.condition` and declare `condition.buffer` as an indirect
resource. Build it for `output.ids.length` invocations with the same `workgroupSize` and
guard padded lanes with `output.status.count`. The graph owns the record and writes exactly
`ceil(count / workgroupSize)` workgroups. A count of zero issues zero workgroups.

Published `GPUVisibilityWorkflow` compacts directly into a destination at least as long
as the mask. A shorter destination uses scratch to preserve the same stable prefix and
overflow semantics. Mask length and ID capacity each range from 0 to 1,048,576. Indirect
workgroup size is a power of two from 2 to 256, defaults to 64 and must fit the device.
Indirect ID capacity must fit `workgroupSize * maxComputeWorkgroupsPerDimension`. Keep
the packed output and status views disjoint from the input and one another. Rewrite mask
contents between submissions.

Computation lens coverage is pending.

{/* lens:GPUActiveSet */}

## `GPUActiveSetPropagation`

`grid.width` and `grid.height` describe a row-major index grid of up to 1,048,576 cells.
Both packed `uint32` masks have one word per cell. A nonzero `mask` makes a cell eligible
and a nonzero `seedMask` activates an eligible cell at round zero. An eligible cell
activates once two distinct orthogonal neighbors have activated. Newly activated cells
first contribute in the following round. The operation uses index adjacency.

```ts
import type {GPUCommandGraph} from '@luma.gl/graph/api';
import {
  GPUActiveSetPropagation,
  type GPUActiveSetPropagationProps
} from '@luma-contributors/analysis/analysis-core';

declare const graph: GPUCommandGraph;
declare const views: Pick<GPUActiveSetPropagationProps, 'mask' | 'seedMask' | 'output'>;

graph.add(new GPUActiveSetPropagation({
  grid: {width: 39, height: 25},
  ...views,
  maximumIterations: 12,
  dispatchMode: 'adaptive'
}));
```

Use `active-set` to expand the compact frontier, `whole-grid` to test every grid cell
during each live round, or `adaptive` to use whole-grid dispatch when the frontier covers
at least two-thirds of the grid. All modes produce identical arrivals for the same
inputs and budget. `active-set` is the default. The iteration budget is 0–1,024 rounds.
Its graph includes control dispatches for the full budget. Rewrite mask and seed contents
between submissions.

| Destination | Meaning |
| --- | --- |
| `output.arrivalIterations` | One `uint32` word per cell. Seeds are 0, later arrivals are one-based, and blocked or unreached cells are `UNREACHED_ACTIVE_SET_ITERATION` (`0xffffffff`). |
| `output.activeCounts` | Optional packed frontier size per budgeted round, with zero after exhaustion. |
| `output.status.iterationCount` | Nonempty frontiers expanded. |
| `output.status.converged` | One when the frontier is empty at the end of execution. |
| `output.status.iterationLimitReached` | One when the budget ends with a nonempty frontier. |
| `output.status.activeCellCount` | Distinct frontier cells expanded across the completed rounds. |
| `output.status.processedCellCount` | Logical cell invocations, before workgroup padding. |
| `output.status.wholeGridIterationCount` | Rounds dispatched across the full grid. |

Each status destination is a separate one-row packed `uint32` view. A zero budget still
publishes seed arrivals. At the budget, a pending frontier sets `iterationLimitReached`
even when expanding it would discover no cells. Compare `processedCellCount` with
`grid.width * grid.height * iterationCount` to quantify avoided logical cell visits.
The comparison excludes setup, controller work, workgroup padding and memory contention.

Computation lens coverage is pending.

{/* lens:GPUActiveSetPropagation */}

## `createGPUActiveSetIterations`

Use this authoring helper to compose a bounded frontier on a packed `seedMask` and supply
custom WGSL through `expansion`. Add its nodes in order after any seed-mask initialization.
The helper owns seed compaction, alternating frontier storage, count resets, indirect dispatch
and status publication. The same row and iteration limits apply. Supply disjoint packed
output views and validate the external views when constructing a producer.

The WGSL body receives `activeRow` and one-based `nextIteration`. Call
`appendActiveSetRow(row)` to queue a row in the next frontier. Every appended row must stay
in the seed mask's row domain and occur at most once per round. To enable adaptive or
whole-grid dispatch, supply a `wholeGridPredicate` that identifies current frontier rows
while the expansion updates state. The generic `activeCellCount` is the number of
expanded frontier entries. A helper caller that reactivates rows can count a row more than once.
