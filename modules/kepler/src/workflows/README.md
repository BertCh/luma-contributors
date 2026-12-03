# Analysis workflows

A workflow is a serialisable graph of steps over the catalog operations. This directory is the host-independent part: the document, the operations, the planner, the runner and the exports. It has no React, DOM or Kepler imports. The workbench UI that edits and runs workflows lives in `examples/deck/kepler-compute/src/workflow/`.

The design study, the experiments and the decisions behind this shape are in `dev-docs/findings.md#workflow-document-and-workbench`.

## Model

- Every node is a `WorkflowStep` with an `operationId`. Data enters through source steps (`source-dataset` reads a host dataset, `source-geojson` holds embedded GeoJSON, `source-drawing` reads shapes drawn on the host's map) and moves from an output port of one step to an input port of another.
- Data between steps is `WorkflowData`: a `CatalogOutputTable` (plain column arrays, declared types, at most one GeoJSON-text geometry column) plus the kind the rows actually hold (`point`, `line`, `polygon`, `features` for mixed, `table` for none).
- Operations come from a registry (`getWorkflowOperationRegistry()`): three sources, nine table operations, a SQL step (`table-sql`, run by the host's SQL engine) and one operation per binding in `KEPLER_CATALOG_BINDINGS`, adapted by `makeWorkflowOperationFromCatalogBinding`. A binding added to the catalog appears as an operation with no further work.
- Parameters are literals or bindings to workflow inputs (parameters promoted to the workflow level). There are no expressions on parameters; expressions exist only inside `table-filter-rows` and `table-calculate-column`.

```ts
import {
  WorkflowRunner,
  addWorkflowStep,
  createWorkflowDocument,
  getWorkflowOperationRegistry
} from '@luma-contributors/kepler';

const registry = getWorkflowOperationRegistry();
let document = createWorkflowDocument({title: 'Catchments'});
const source = addWorkflowStep(document, registry, {
  operationId: 'source-geojson',
  parameters: {text: facilitiesGeoJSON}
});
const cells = addWorkflowStep(source.document, registry, {
  operationId: 'voronoi-diagram',
  connectFrom: {stepId: source.stepId, output: 'data'}
});
document = cells.document;

const runner = new WorkflowRunner({host, registry});
runner.setDocument(document);
const record = await runner.run();
const table = runner.getState().steps[cells.stepId].result?.outputs['voronoi-cells'].table;
```

`makeWorkflowComputationRecord(record, registry)` opens a saved run in the computation views.
Each runner invocation persists a fresh UUID `executionId`, independent of the runner's local
`runId` sequence. Conversion and JSON reload preserve that execution ID, so independent runners
cannot exchange sidecars even if their local run IDs match. Legacy saved runs without an execution
ID retain its absence and have structural identity only. Durations remain runner wall time and do
not supply GPU timestamps.

## Status is derived from content keys

`planWorkflow` gives every runnable step a key: a hash of the operation and its version, the normalised parameters, the engine choice (for GPU-capable operations only), the external revision of a source, and the keys of the steps it reads. `WorkflowRunner` keeps results by key. A step is `done` when it holds a result for its current key and `stale` when it holds one for an older key. Consequences:

- Editing a parameter invalidates that step and its dependents, and nothing else.
- A change in a host dataset, filter or selection re-keys the sources that read it (`refreshExternal()`).
- Undoing an edit returns the affected steps to `done` without running anything, because the earlier results are still cached.
- Label, note, position and display flags never invalidate a result.

## Checks at every hand-off

Adjacent operations have different capacities (a kernel density grid can emit more cells than Getis-Ord Gi\* accepts). Before a step runs, the runner checks each input against the consumer's declared kinds, row capacity and vertex capacity, and refuses with a message that names the port, the limit and the actual count. The planner reports the same pairs earlier as notes when the producer's declared maximum exceeds the consumer's.

## Resident raster handoff

`WorkflowRunner` can reuse GPU buffers when two `curated-surface-preparation` steps are
adjacent in topological order on the run’s GPU device. Connect the producer’s
`prepared-surface` output to the consumer’s `surface` input. The producer must have exactly
one outgoing connection, and the consumer must have exactly one input connection. The
planner selects disjoint pairs. Both steps must use the canonical binding in automatic
engine mode, be selected for the run and need computation. An excluded or cached member
leaves the ordinary decoded raster path available. Use `runner.run({residentHandoff: false})`
to compare with a CPU raster handoff between the two GPU steps. Use fresh runners or set
`force: true` to compute both steps in each comparison. The option preserves step content keys.

The consumer borrows two packed, row-major storage buffers. Each buffer starts at byte offset
zero and has a four-byte stride. At index `row * width + column`, the value is a `float32` and
validity is a `uint32`. The producer retains eight bytes per cell, up to 524,288 bytes. Each
step requires a complete raster and is subject to the binding’s caps of 65,536 cells and
16,777,216 search samples, computed as `width * height * (2 * maximumDistance + 1) ** 2`.
The resident producer and the ordinary binding use the same upload helper to encode source
nodata in validity and choose the GPU scalar format.

Each step submits separately, checks cancellation and has its own completion fence and run
record. The producer reads back the final prepared band for publication and caching,
including the grid, CRS and band index. Both steps produce decoded rasters, provenance
tables, summaries and diagnostics. The resident consumer reads the producer’s two buffers directly and skips
uploading the intermediate band. The workflow owns the retained buffers and releases each
once. Cancellation can release an idle pair while display retirement is pending. After
the consumer borrows the buffers, they stay live until its GPU session settles, including
after cancellation or readback failure. Concurrent `destroy()` calls share a disposal
promise. The cache holds decoded results.

`estimateWorkflowPreflight` reports potential pairs between ready steps in the cold plan
as `residentCandidate` on a CPU raster boundary, with eight retained bytes per cell. Pass
`residentHandoff: false` in its options to suppress candidates. Scratch bytes and command-node
counts remain unknown for this recipe. When a consumer submits work using the retained band,
its `WorkflowRunRecordStep.inputs` entry adds `residentRaster` with the width, height and
retained byte length alongside the usual lineage. The computation view and Markdown run
report show recorded residency.

Inverse-distance fill requires the accumulated weighted numerator to stay finite in
float32. Donor magnitudes up to `1e35` are a conservative bound at the maximum fill distance
of 16 cells, with at most 1,088 candidate offsets and weights at most one. Larger donor
values can overflow even when the mathematical mean fits in float32. Affected cells can
be published invalid and counted in `unresolvedCount` on either route.

## Files

| File | Holds |
| --- | --- |
| `workflow-types.ts` | Every type, `WORKFLOW_LIMITS`, `WorkflowError`, the `WorkflowHost` interface |
| `workflow-document.ts` | Strict parser and canonical serialiser of documents and of the saved collection |
| `workflow-data.ts` | Table and feature conversion, kind detection, 128-bit content hashes, column summaries, CSV and GeoJSON text |
| `workflow-parameters.ts` | Coercion, range checks and messages for parameter values |
| `workflow-expression.ts` | The expression language of the filter and calculate operations (hand-written parser, no `eval`) |
| `workflow-operations.ts` | Catalog adapter, registry, port compatibility, palette search |
| `workflow-source-operations.ts` | `source-dataset`, `source-geojson`, `source-drawing` |
| `workflow-sql-operation.ts` | `table-sql` and the validator that admits one read-only `SELECT` statement without file or network readers |
| `workflow-table-operations.ts` | Join attributes, filter rows, calculate column, select columns, sort rows, summarise, concatenate, points from columns, drop geometry |
| `workflow-plan.ts` | Topological order, issues, status and keys |
| `workflow-edit.ts`, `workflow-history.ts` | Immutable edit operations (steps, connections, parameters, workflow inputs, display style, copy and paste, inlining another workflow, swapping a step's operation), layered layout, snapshot undo with coalescing |
| `workflow-runner.ts` | Execution, node cache, hand-off checks, cancel, display publication, run record |
| `workflow-templates.ts` | Six ready-made workflows over generated geometry |
| `workflow-export.ts` | JSON and TypeScript export, plain-text outline, promotion of catalog history |
| `workflow-assistant.ts` | Tool definitions for an assistant: list and describe operations, propose a draft, list and describe saved workflows, change workflow inputs, run a workflow |
| `workflow-suggestions.ts` | One-click repairs for issues (insert a sort with a limit before an over-capacity input, join a keyed table back to its features, connect a compatible output, reset a parameter) |
| `workflow-recommendations.ts` | A short rule-based list of next steps for some data, from its kind, row count and columns |
| `workflow-report.ts` | Run report in Markdown and the graph in Graphviz DOT |

## Host interface

A host supplies `WorkflowHost`: the GPU device and the datasets it can offer (`listDatasets`, `readDataset`, `getDatasetRevisionKey`). Everything else is optional and the operations that need it refuse with `host-capability-missing` when it is absent: `publishOutput` / `retractOutput` / `focusOutput` so that a step output flagged for display becomes a dataset in the host (with an optional colour-by style), `runSql` for the SQL step, and `listDrawings` / `readDrawings` / `getDrawingRevisionKey` for drawn shapes. The module never reaches into a host.

## Limits

- CPU handoffs carry tables or decoded raster bands within each binding’s capacity. The supported GPU-resident handoff is described under [Resident raster handoff](#resident-raster-handoff).
- Operations are whole catalog analyses; a workflow is not fused into one GPU graph.
- No iterators, branches or step-output parameter bindings. Composition is by copy: a workflow or a saved template is inlined into another (`insertWorkflowSteps`), not referenced, so later edits to the original do not propagate.
- A table whose column names are integer-like strings (`"10"`, `"2"`) lists those columns first in numeric order, because tables are keyed objects. `workflow-table-operations.node.spec.ts` records this as an expected failure.
- A document holds at most 64 steps and 16 workflow inputs; a workspace at most 16 workflows (`WORKFLOW_LIMITS`).
