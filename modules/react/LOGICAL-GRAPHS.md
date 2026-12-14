# Named GPU pipelines in React

Use `defineGraphPipeline` when several operations can share one logical `GPUGraph`.
Name the input columns, connect operations by name and select only the outputs you
need to draw or inspect. The React subscription owns a compiled session. Luma handles
intermediate storage, lowering and submission.

When the operations already exist as separate pipelines, use
[`composePipeline`](#connect-existing-pipelines) to pass their typed results
between sessions on the same device. Both forms work with `usePipeline` and
`<AnalysisPipeline>`.

## Two operations, one map

This example expects two aligned, single-chunk `float32x2` longitude/latitude vectors
on a caller-owned WebGPU device. Make the buffers with `STORAGE` usage. The input key tracks each
vector independently of the enclosing object. The first operation computes great-circle
midpoints, distances and approximation flags. The expression zeroes the radius of
ambiguous midpoints while preserving every row's index.

```tsx
import * as React from 'react';
import {ScatterplotLayer} from '@deck.gl/react/layers';
import {gpuGreatCirclePairs} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {
  Analysis, AnalysisDeckGL, defineGraphPipeline, usePipeline,
  RetainedAnalysisExtension, useRetainedAnalysis, type RetainedAnalysisProps
} from '@luma-contributors/react';
import {luma} from '@luma.gl/core';
import {webgpuAdapter} from '@luma.gl/core/webgpu';
import type {Device} from '@luma.gl/core/api';
import {GPUGraph, gpuExpression, type GPUVector} from '@luma.gl/graph/api';

type Routes = {origins: GPUVector<'float32x2'>; targets: GPUVector<'float32x2'>};

const routes = defineGraphPipeline({
  compile(device, length: number) {
    const graph = new GPUGraph({id: 'route-midpoints'});
    const positions = {type: 'vector', format: 'float32x2', length, chunkLengths: [length]} as const;
    graph.addInput('origins', positions);
    graph.addInput('targets', positions);
    graph
      .add(gpuGreatCirclePairs, {
        origins: 'origins',
        targets: 'targets',
        distances: 'meters',
        midpoints: 'centers',
        approximation: 'ambiguous'
      })
      .add(gpuExpression, {
        output: 'radii',
        expression: 'meters * (1 - float32(ambiguous))'
      });
    return graph.compile(device, {
      outputs: {
        centers: {type: 'vector', format: 'float32x2'},
        radii: {type: 'vector', format: 'float32'}
      }
    });
  },
  inputKey: ({origins, targets}: Routes) => [origins, targets],
  inputs: (input: Routes) => input
});

class RouteBindings extends RetainedAnalysisExtension {
  static override extensionName = 'RouteBindings';
}
const extensions = [new RouteBindings()];
const world = {longitude: 0, latitude: 0, zoom: 1};

function RouteView({input, canvas}: {input: Routes; canvas: HTMLCanvasElement}) {
  const [scale, setScale] = React.useState(4);
  const {result, error, run} = usePipeline(routes, input.origins.length, input);
  const retainForLayer = useRetainedAnalysis(result?.retain);
  const data = React.useMemo(() => result && ({
    length: result.outputs.centers.length,
    attributes: {getPosition: result.outputs.centers, getRadius: result.outputs.radii}
  }), [result]);

  return (
    <>
      <label>
        Pixels per 100 km
        <input type="range" min={1} max={10} value={scale}
          onChange={event => setScale(event.target.valueAsNumber)} />
      </label>
      <button onClick={run}>Recompute</button>
      {error && <p role="alert">{error.message}</p>}
      <div style={{position: 'relative', height: 500}}>
        <AnalysisDeckGL canvas={canvas} initialViewState={world} controller
          retainAnalysis={result?.retain}>
          {result && data && (
            <ScatterplotLayer<unknown, RetainedAnalysisProps>
              id="route-midpoints-analysis"
              data={data}
              positionFormat="XY"
              radiusUnits="pixels"
              radiusScale={scale / 100000}
              radiusMaxPixels={20}
              getFillColor={[0, 148, 150, 220]}
              extensions={extensions}
              retainAnalysis={retainForLayer}
            />
          )}
        </AnalysisDeckGL>
      </div>
    </>
  );
}

export function createRouteDevice(canvas: HTMLCanvasElement) {
  return luma.createDevice({
    type: 'webgpu',
    adapters: [webgpuAdapter],
    createCanvasContext: {canvas}
  });
}

export function RouteMap({device, input, canvas}: {
  device: Device; input: Routes; canvas: HTMLCanvasElement
}) {
  return <Analysis device={device}><RouteView input={input} canvas={canvas} /></Analysis>;
}
```

Mount the host canvas before creating the device. A supplied Deck `canvas`
identifies that same canvas. A supplied `parent` contains it. Keep the result
live until the native React layout commit so `useRetainedAnalysis` can acquire
its first lease. Pass the stable `result.retain` to `AnalysisDeckGL` if the producer
can retire as the native root commits. Use distinct Deck IDs when switching
between plain layers and layers that use the retained extension.

The slider changes Deck's radius scale. The camera and slider leave the graph alone.
Replacing `input` with same-shape columns or calling `run()` after an in-place GPU
update reuses the compiled program and both output targets in the same session.
Changing the row count creates a new session. If setup is an object, provide
`setupKey: setup => [setup.length, setup.method]` with every structural dependency.

## Connect existing pipelines

Continue the route example in the same module.

To place a marker a quarter of the way along a route, find the midpoint and
then bisect the first half. This uses the `routes` pipeline above twice. Each
stage has its own session. The second borrows the first stage's centers directly
as its targets. The only readback below is the row a user asks to inspect.

```tsx
import {AnalysisPipeline, composePipeline} from '@luma-contributors/react/core';

const quarterPoints = composePipeline<number, Routes>({
  inputKey: ({origins, targets}) => [origins, targets]
})
  .stage('halfway', routes, {
    setup: length => length,
    input: input => input
  })
  .stage('quarter', routes, {
    setup: length => length,
    input: ({origins}, {halfway}) => ({origins, targets: halfway.outputs.centers})
  })
  .select(({quarter}) => quarter);

export function InspectRoute({input, index}: {input: Routes; index: number}) {
  return (
    <AnalysisPipeline pipeline={quarterPoints} setup={input.origins.length} input={input}>
      {({status, result, error, run}) => {
        if (error?.name === 'AnalysisDeviceLostError') return <p>{error.message}</p>;
        if (error) return <button onClick={run}>Retry ({error.message})</button>;
        if (!result) return <span>{status}</span>;
        return (
          <button onClick={() => {
            void result.readRow('centers', index).then(
              row => console.log('Quarter point', row),
              cause => { if (result.isCurrent()) console.error(cause); }
            );
          }}>
            Inspect route {index}
          </button>
        );
      }}
    </AnalysisPipeline>
  );
}
```

Mount the inspector under `Analysis`. The equivalent hook call is
`usePipeline(quarterPoints, input.origins.length, input)`. Use ordinary,
unambiguous routes here. A production display that needs to flag ambiguous
midpoints should also select the approximation flag from both graphs.

### Composition rules

- Define the composition once. `composePipeline<Setup, Input>(keys?)` starts an
  immutable sequence. Each `.stage(name, pipeline, {setup, input})` returns a new
  sequence. Use unique, nonblank string literals. The name `then` is reserved
  because a result dictionary can itself be returned from an async function.
- `setup(outerSetup)` supplies the stage setup once at creation. Each
  `input(outerInput, results)` supplies the stage input synchronously. TypeScript
  checks the destination type and offers only earlier stages in `results`.
  Multiple consumers can borrow the same earlier result. Check physical layouts,
  units, row alignment and validity flags when connecting them.
- `.select((results, outerInput) => output)` finishes the definition as a
  `Pipeline<Setup, Input, Output>`. A selector can return a promise. Return
  `{halfway, quarter}` to expose both results or select just one as above.
  Keep each displayed result's `retain` function with its buffers.
- Sharing uses the outer definition, device and outer keys within one provider.
  Defaults are `[setup]` and `[input]`. Include every dependency, including any
  revision for in-place edits. Each run executes all stages once in declaration
  order, even if a child input handle is unchanged. Its contents may have changed.
  Child keys do not cache stages. Separate selections create independent pipelines.
- A stage may itself be a composition, a [command pipeline](COMMAND-GRAPHS.md)
  or a custom `definePipeline`. Each keeps its own submission behavior.
  For one submission and transient intermediates, put the operations in one graph.
- Setup failure releases earlier sessions in reverse order. A run failure stops
  downstream work and publishes an error. While the device is live, `run()`
  starts a retry at the first stage. Earlier writes can remain visible. Outside React, await
  `pipeline.create(device, setup)`, await each `session.run(input)` before the next,
  and call `session.destroy()` in a `finally` block.

## Inspect a row on demand

A ready result means the commands were submitted. Deck can draw the attributes on
the same device immediately. For an inspector, request one row after a pick, for
example `const [longitude, latitude] = await result.readRow('centers', index)`.
This copies eight bytes of payload for this format. A newer run or a disposed
session invalidates a read, so handle rejection and ignore stale requests. The
output names and vector formats come from the checked descriptors in `compile`.
`readRow` returns stored numeric components for fixed-size rows. Variable-length
lists require an adapter that understands their offsets. For other asynchronous
work, check `result.isCurrent()` before using its answer. The session's
`revision` advances when execution starts, including executions that later fail.

## Lifetime and scope

- Supply a fresh compiled graph per session. Use `graph.addInput` for the names
  returned by `inputs`. Inputs may be GPU vectors, GPU textures or numeric scalars.
  Keep borrowed inputs alive for the duration of their use.
  Do not feed a session's own output target back as an input to that session.
- Select graph-produced, fixed-shape GPU vectors or scalar results. Keep chunk
  lengths stable within a session. Use a single chunk when Deck expects one buffer.
  CPU operations, CPU inputs and CPU result locations are rejected.
- The session owns the output vectors. Its next run can overwrite them.
  `result.retain()` keeps their storage alive until the returned function is called.
  The Deck extension handles this when the layer is updated or finalized. Consumers
  requiring simultaneous independent results should use distinct active inputs.
- Device loss moves subscribed pipelines to `error` and retires their sessions
  after outstanding work settles. Supply a replacement device to `Analysis` to
  resume. Manual pipelines need a fresh `run()` on the replacement.
- For graph state, texture outputs, custom dispatch schedules or caller-managed
  command encoders, use [a custom pipeline or frame callback](README.md#author-a-pipeline).
  Avoid driving a frame loop with React state.
