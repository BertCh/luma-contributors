# Using the analysis catalog from React

Import the operation from its public analysis entry point. For example, in the
`build` method of a [command pipeline](COMMAND-GRAPHS.md), pass the session graph
and your prepared [urban surface inputs](../../docs/api/gpu-terrain/operators.md#addurbansurfacerecipe)
to the recipe.

```ts
import {addUrbanSurfaceRecipe} from '@luma-contributors/analysis/gpu-terrain';

// Inside build({graph}), with props prepared for this graph
const surface = addUrbanSurfaceRecipe(graph, props);
```

Use `surface.outputs.band` as input to the next terrain stage. The
[workbench](../../examples/deck/react-spatial-analysis) shows the public import,
coordinate assumptions, inputs, outputs, status fields, limits and tests for each
entry. Browsing needs no device or dataset.

## Pick the execution API

| Contract | React integration |
| --- | --- |
| Existing domain workflow | Start with a [hook or component](README.md#choose-an-entry-point). |
| Graph recipes, several stages or custom constructor signatures | Use named imports with [defineCommandPipeline](COMMAND-GRAPHS.md). Call recipes directly and add contributor instances with `graph.add`. |
| One command contributor constructed with props | Pass the imported class to `defineContributorPipeline`. |
| Several modules loaded on demand | Give `defineOperatorPipeline` a map of import functions. |
| Named vector operations | [defineGraphPipeline](LOGICAL-GRAPHS.md) delegates lowering and storage to luma. |
| Other execution contracts, asynchronous checks or explicit CPU adapters | [definePipeline](README.md#author-a-pipeline) gives the caller control over initialization, execution and disposal. |

The catalog describes logical kinds. A pair of operations tagged "points" can still
require different coordinate systems, strides, masks and capacities. The pipeline
author binds the actual ports and checks the operator's status contract. A declared
unknown readback policy gives no guarantee about transfers. CPU and reference
implementations require an explicit choice by the author.

## Author a plan in a host application

Use `PipelinePlanner` alone for file-based design. Pass `initialPlan` to start
from a saved document, or keep a controlled `plan` in the host when a map,
workbench and planner share a project. `onPlanChange` receives a fresh version 1
document on edits and successful file imports. Selecting or inspecting a stage,
loading signatures and rendering a host update do not emit changes.

```tsx
import {useState} from 'react';
import {
  PipelinePlanner, inspectPipelinePlan, parsePipelinePlan,
  type PipelinePlan, type PipelineInspectionOptions
} from '@luma-contributors/react/planner';
import {ContributorWorkbench} from '@luma-contributors/react/workbench';

export function Project({saved, getContracts}: {
  saved: PipelinePlan;
  getContracts: NonNullable<PipelineInspectionOptions['getContracts']>;
}) {
  const [plan, setPlan] = useState(() => parsePipelinePlan(saved));
  const bindingNames = ['streets', 'origins', 'destinations', 'routes'];
  const review = inspectPipelinePlan(plan, {getContracts, bindingNames});
  return (
    <>
      <ContributorWorkbench
        onAddStage={operator => setPlan(previous => ({
          version: 1,
          stages: [...previous.stages, {operator}]
        }))}
      />
      <p>{review.stages.length} stages · {review.issues.length} checks</p>
      <PipelinePlanner
        plan={plan}
        onPlanChange={setPlan}
        loadContracts={getContracts}
        bindingNames={bindingNames}
      />
    </>
  );
}
```

The **Add to pipeline** button on `ContributorWorkbench` and
`ContributorInspector` appears when you supply `onAddStage`. It sends the
qualified identity. Use `onSelect` for browsing and the planner's optional
`onInspect` to open an inspector. The example appends an independent stage.
Select it to choose an incoming link. **Duplicate** appends a copy with its
settings and no link. Moving or removing a stage clears links whose producer
changed, even between repeated instances of the same operator.

Use `className` and the CSS property `--planner-height` to fit a host panel.
Keep `loadContracts` stable. It can return signatures or a promise. The planner
loads the selected operator, caches visited signatures per loader, and offers
a retry on failure. **Review plan** lists checks and binding uses by stage.
Unvisited signatures remain unchecked. To check the whole document, supply
the synchronous `getContracts` lookup to `inspectPipelinePlan` as above. Empty,
ambiguous or incomplete input metadata can produce an `unchecked-draft`
diagnostic. Inspect each field to repair an old literal stored as a resource
binding. A controlled draft without its change handler is read-only.
If the host rejects an update, the editor returns to the controlled draft.

## Inspect and consume a version 1 document

`PipelinePlan` contains an ordered `stages` array of `PipelinePlanStage` records.
The JSON limit is 2 MiB. A plan can include 128 stages, 128 entries per draft
and 4,096 draft entries overall. Each draft name or text value can use 4,096
UTF-16 code units. Together they have a budget of 262,144 UTF-16 code units.
Each has a qualified `operator`, optional `draft` and optional `via`. There is
one possible predecessor, the immediately preceding stage. For example,
this handoff selects the expected depth product for fusion.

```json
{
  "version": 1,
  "stages": [
    {"operator": {"package": "@luma-contributors/analysis/splat-analysis", "exportName": "GPUSplatDepth"}},
    {
      "operator": {"package": "@luma-contributors/analysis/splat-analysis", "exportName": "GPUSplatTSDFFusion"},
      "via": {"output": "port.expected", "input": "depthRaster"}
    }
  ]
}
```

- `parsePipelinePlan(input)` accepts JSON text or an object. It returns a detached
  document and throws on malformed data, unknown identities, conflicting scalar
  and binding fields or links outside the current catalog. Catch errors before
  replacing a saved plan. A failed file import leaves the editor intact.
- `getPipelineConnections(producer, consumer)` lists possible `PipelinePlanLink`
  values. Named ports come first. A `{kind}` link suggests a shared data kind
  only. An omitted link means the host supplies inputs independently.
- `inspectPipelinePlan(input, options?)` performs the same structural checks.
  Its `stages` expose catalog descriptors, resolved input and output kinds,
  drafts, missing fields, and either `connection.port`, `connection.kind` or no
  connection. Read `requiredCompanions` and `unresolvedConditions` from the
  current port. For the example, check camera-z depth and supply the voxel
  grid, truncation and weight settings.
- `issues` carry a zero-based `stageIndex`, `code` and message. The same issues
  appear per stage. A supplied signature checks the overload, field names,
  scalar types, literal choices and binding fields. It recomputes required
  inputs even if the saved `missing` list is stale. A stage without a draft
  uses the first signature for this check. A port selection alone never
  supplies a physical input.
- Each `bindings` entry identifies a `stageIndex`, `field` and resource `name`.
  Pass available `bindingNames` to suggest names in the editor and report
  unknown names during inspection. Omit them to leave availability unchecked.
  For example, resolve a `topology` binding named `streets` from a host map
  of prepared network topologies. Keep buffers and data out of the document.

For a standalone editor, `ContributorInputs` accepts a controlled `draft`
(`null` for blank), `onChange` and `bindingNames`. Omitting `draft` keeps local
edits. Import `makeContributorDraft` from `/workbench` to convert edits to
literals and named bindings. Call `makeContributorDraft(operator, contracts,
overload, edits)` with the complete signature collection when the selected
signature merges several modes. The collection lets the helper check the mode
and its specific fields. For a concrete signature, a single contract also works.
Overload indices start at zero. Switching signatures resets the fields.
Compatible saved drafts can be edited directly. An incompatible draft stays
visible until explicitly replaced.

After reviewing a plan, call `await loadPipelineOperators(plan)` from
`@luma-contributors/react/operators` to obtain one `loadAnalysisOperator`
result per stage in order. It validates the document before importing
implementations and shares repeated qualified exports within the call.
It never constructs or runs them. The host chooses supported APIs, resolves
resources, validates coordinate systems, capacities and layouts, wires ports,
and checks status fields. A clean inspection alone cannot certify execution.

## A typed contributor

Use one planar track with at least two positions. Both inputs are borrowed
`Buffer.STORAGE` buffers on the provider's device. The positions are packed
float32 XY pairs and the timestamps are nondecreasing float32 seconds. The
result is one float32 path length in coordinate units.

```ts
import {Buffer} from '@luma.gl/core/api';
import {GPUTrajectoryMetrics} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineContributorPipeline} from '@luma-contributors/react/operators';
import {usePipeline} from '@luma-contributors/react/core';

type Track = {positions: Buffer; timestamps: Buffer};
const pipeline = defineContributorPipeline(GPUTrajectoryMetrics, {
  inputKey: ({positions, timestamps}: Track) => [positions, timestamps],
  prepare({device, graph, own}, count: number) {
    const offsets = own(
      device.createBuffer({data: Uint32Array.of(0, count), usage: Buffer.STORAGE})
    );
    const lengths = own(
      device.createBuffer({byteLength: 4, usage: Buffer.STORAGE | Buffer.COPY_SRC})
    );
    const positions = graph.importBuffer({
      id: 'positions',
      byteLength: 8 * count,
      usage: Buffer.STORAGE
    });
    const timestamps = graph.importBuffer({
      id: 'timestamps',
      byteLength: 4 * count,
      usage: Buffer.STORAGE
    });
    const boundaries = graph.importBuffer(
      {id: 'offsets', byteLength: 8, usage: Buffer.STORAGE},
      offsets
    );
    const output = graph.importBuffer(
      {id: 'lengths', byteLength: 4, usage: Buffer.STORAGE},
      lengths
    );
    return {
      props: {
        positions: graph.createDataView(positions, {format: 'float32x2', length: count}),
        timestamps: graph.createDataView(timestamps, {format: 'float32', length: count}),
        trackOffsets: graph.createDataView(boundaries, {format: 'uint32', length: 2}),
        output: {trackLengths: graph.createDataView(output, {format: 'float32', length: 1})}
      },
      outputs: {lengths},
      bind(input: Track) {
        return {parameters: undefined, buffers: input};
      }
    };
  }
});

export function usePathLength(count: number, track: Track) {
  return usePipeline(pipeline, count, track);
}
```

Use the hook inside `<Analysis>`. A renderer can bind `result.outputs.lengths`
directly. To inspect the scalar in the DOM, request an explicit four-byte read
after a user action. For a render-prop consumer, use
`<AnalysisPipeline pipeline={pipeline} setup={count} input={track}>{renderResult}</AnalysisPipeline>`
from `@luma-contributors/react/core`. Both consumers share a session for matching
setup and input keys. Call `run()` after editing either buffer in place.
A retained result keeps storage alive through Deck layer finalization. A later
run still overwrites that storage.

## Load on demand

Static imports let the bundler remove unused exports. To defer loading a recipe
until session creation, use a dynamic import inside `async build` in
`defineCommandPipeline`.

```ts
const {addUrbanSurfaceRecipe} = await import('@luma-contributors/analysis/gpu-terrain');
```

For multiple modules, pass an `operators` map to `defineOperatorPipeline` from
`@luma-contributors/react/operators`. Each function runs once per session. The
modules load in parallel and retain their TypeScript types. The map can use
module namespaces directly or use loader functions. Symbol keys are supported.

```ts
const operators = {
  core: () => import('@luma-contributors/analysis/analysis-core'),
  spatial: () => import('@luma-contributors/analysis/gpu-spatial-analysis')
};
```

Inside `build({operators, graph})`, access the loaded exports as
`operators.core.GPUParameterBuffer` and `operators.spatial.GPUTrajectoryMetrics`.
The [trajectory test](test/command-graph.spec.ts) binds inputs per run, keeps
intermediate data on the GPU and uses one submission. See the
[static equivalent](COMMAND-GRAPHS.md) for the complete graph wiring.

## Runtime catalog selection

When a user chooses an operator at runtime, the workbench's **Load operator**
button calls `loadAnalysisOperator(identity)`. Pass the catalog descriptor’s
exact package and export name. The loader resolves the implementation for
that identity.
Check the selected API before constructing or calling it.

## Coverage and limits

The [resolution check](test/operators.node.spec.ts) enumerates every descriptor
returned by `queryGPUAnalysisOperators({includeHelpers: true})`, uses the full
package and export name to disambiguate duplicates, and loads each public export.
The Node gate checks export availability. The headless gate exercises
representative numerical pipelines, invalidation, retained storage and cleanup.
See the [workspace README](README.md#consume-the-workspace-from-source) for
the source and example verification stages.
