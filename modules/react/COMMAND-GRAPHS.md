# Composing contributors in React

Use `defineCommandPipeline` for contributors accepted by luma's public
`GPUCommandGraph.add`. This includes contributors with multiple output buffers,
packed geometry, masks, status words and textures. For named vector operations
see [logical graphs](LOGICAL-GRAPHS.md). For code that manages its own execution
or requires asynchronous checks, use [definePipeline](README.md#author-a-pipeline).

## From observations to sampled path length

This example computes the length of a trail after uniform time sampling. It expects
one nonempty planar track with packed float32 coordinate pairs and nondecreasing
float32 timestamps. Both input buffers have `Buffer.STORAGE` usage on Deck's device.
The graph keeps the resampled coordinates and times in transient storage. Only the
length buffer leaves the graph.

```ts
import {Buffer} from '@luma.gl/core/api';
import {createTransientView} from '@luma.gl/graph/api';
import {
  GPUTrajectoryMetrics,
  GPUTrajectoryResample
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineCommandPipeline, usePipeline} from '@luma-contributors/react/core';

type Track = {positions: Buffer; timestamps: Buffer; revision: number};

const sampledLength = defineCommandPipeline({
  id: 'sampled-length',
  inputKey: ({positions, timestamps, revision}: Track) => [positions, timestamps, revision],
  build({graph, device, own}, count: number) {
    const offsets = own(device.createBuffer({
      data: Uint32Array.of(0, count),
      usage: Buffer.STORAGE
    }));
    const length = own(device.createBuffer({
      byteLength: 4, usage: Buffer.STORAGE | Buffer.COPY_SRC
    }));

    function view<Format extends 'float32x2' | 'float32' | 'uint32'>(
      id: string, format: Format, length: number, buffer?: Buffer
    ) {
      const byteLength = length * (format === 'float32x2' ? 8 : 4);
      const handle = graph.importBuffer({id, byteLength, usage: Buffer.STORAGE}, buffer);
      return graph.createDataView(handle, {format, length});
    }

    const trackOffsets = view('offsets', 'uint32', 2, offsets);
    const samples = createTransientView(graph, 'samples', 'float32x2', count);
    const sampleTimes = createTransientView(graph, 'sample-times', 'float32', count);

    graph.add(new GPUTrajectoryResample({
      positions: view('positions', 'float32x2', count),
      timestamps: view('timestamps', 'float32', count),
      trackOffsets,
      sampleCount: count,
      spacing: 'time',
      output: {samples, sampleTimes}
    }));
    graph.add(new GPUTrajectoryMetrics({
      positions: samples,
      timestamps: sampleTimes,
      trackOffsets,
      output: {trackLengths: view('length', 'float32', 1, length)}
    }));

    return {
      outputs: {length},
      bind({positions, timestamps}: Track) {
        return {parameters: undefined, buffers: {positions, timestamps}};
      }
    };
  }
});

export function useSampledLength(count: number, track: Track) {
  return usePipeline(sampledLength, count, track);
}
```

Mount the hook under `Analysis`. It returns a pipeline state. Read
`state.result?.outputs.length` for the GPU buffer. Changing the number of
observations builds a new graph. Changing a buffer binding or the revision
runs the existing graph. Increase the revision after writing into a reused
buffer. Use `state.run()` for an explicit refresh.

The [tested clock variant](test/command-graph.spec.ts) exposes the sampling
interval as a control. It allocates one `GPUParameterBuffer` during build and
only writes when the interval changes. The two contributors share one submission.

## Compare two tracks on demand

Continue the preceding example in the same module. Reuse `sampledLength` for
two tracks with independent observation counts.
This example deliberately reads one float from each output for a numeric
comparison. The two GPU stages run before the reads start. Both buffers have
`COPY_SRC` usage. The tracks must use the same planar units.

```ts
import {composePipeline} from '@luma-contributors/react/core';

type Counts = {before: number; after: number};
type Tracks = {before: Track; after: Track};

async function readLength(buffer: Buffer) {
  const bytes = await buffer.readAsync(0, 4);
  return new DataView(bytes.buffer, bytes.byteOffset, 4).getFloat32(0, true);
}

const compareLengths = composePipeline<Counts, Tracks>({
  setupKey: ({before, after}) => [before, after],
  inputKey: ({before, after}) => [
    before.positions, before.timestamps, before.revision,
    after.positions, after.timestamps, after.revision
  ]
})
  .stage('original', sampledLength, {
    setup: counts => counts.before,
    input: tracks => tracks.before
  })
  .stage('revised', sampledLength, {
    setup: counts => counts.after,
    input: tracks => tracks.after
  })
  .select(async ({original, revised}) => {
    const before = await readLength(original.outputs.length);
    const after = await readLength(revised.outputs.length);
    return {before, after, difference: after - before};
  });

export function useLengthComparison(counts: Counts, tracks: Tracks) {
  return usePipeline(compareLengths, counts, tracks, {mode: 'manual'});
}
```

Wire `state.run` to a Compare button. A ready `state.result` contains three
numbers. For a GPU consumer, use a third `.stage` whose input mapper takes
`(tracks, {original, revised})` and borrows the two length buffers instead.
The composition keeps both sessions live through the selector and serializes
refreshes under React. Each command stage submits independently. See the
[composition rules](LOGICAL-GRAPHS.md#composition-rules) for keying, lifetime
and failure behavior.

## Resource and execution contract

- Define the pipeline once. Include every structural dependency in `setupKey`
  and every changing input in `inputKey`. Defaults are `[setup]` and `[input]`.
  Keep display settings on the layer when they do not affect computation.
- `build` may be asynchronous. Add all stages before it returns. Register each
  session-owned allocation immediately with `own(resource)`. This includes
  parameter buffers. The session compiles once and releases registered resources
  in reverse order after the last lease. Compilation failures clean them up too.
- `bind` runs synchronously before encoding. Return luma's encoding options
  with named `buffers`, `textures`, `frameTextures` or `externalTextures` as
  needed. The fourth generic argument to `defineCommandPipeline` types the
  graph's `parameters` payload and defaults to `void`. Imported resources
  remain caller-owned unless explicitly registered with `own`.
- Put fixed outputs in `outputs`. Use transient views internally. The session
  reuses the same output storage on each invocation. Its `revision` counts
  encodings. `result.isCurrent()` becomes false when the next `bind` starts,
  on device loss or when the session retires. Even a failed binding may have
  changed shared storage. For a retained Deck layer pass `result.retain` as
  `retainAnalysis` to a [retained extension](LOGICAL-GRAPHS.md).
  A lease keeps storage alive while subsequent runs may overwrite its contents.
- The adapter never downloads results or interprets contributor-specific status
  flags. Respect each contributor's capacity, validity and overflow contracts.
  Use a downstream GPU stage for checks when possible. When an explicit
  asynchronous read is needed, acquire `const release = result.retain()`,
  check `result.isCurrent()` after awaiting the read and invoke `release()`
  in a `finally` block.
- A lost device invalidates subscribed results and prevents new work on it.
  Give `Analysis` a replacement device to start fresh sessions. React reports
  teardown failures through the device's error handler. Direct session owners
  receive an `AggregateError` if resource cleanup fails.

## Use a borrowed encoder

Outside a hook, call `await sampledLength.create(device, count)` once during
setup. `session.run(track)` encodes and submits one graph. To share Deck's
submission, pass the prepared session and GPU input into a component under
`AnalysisFrames` and synchronously call
`useAnalysisFrame(({commandEncoder}) => { session.encode(commandEncoder, track); })`.
Keep fast-changing state in buffers or refs. Deck can submit commands recorded
before a frame callback throws. Prepare fallible inputs before encoding and close
any open pass on failure. Use a dedicated encoder if you need to discard recorded
commands when encoding fails. Immediate writes made during `bind` can already be
visible. Submit before reusing the session or releasing its resources. Call
`session.destroy()` when the owner retires.
