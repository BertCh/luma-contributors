// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {type EffectContext, Viewport} from '@deck.gl/core';
import {GPUTrajectoryMetrics} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {Buffer} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createTransientView} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {defineCommandPipeline} from '../src/core/command-graph';
import {AnalysisFrameEffect} from '../src/core/frames';
import {defineContributorPipeline, defineOperatorPipeline} from '../src/operators';

type Observations = {positions: Buffer; timestamps: Buffer; step: number};

// One planar track. Both stages share the resampled coordinates and times on the GPU.
const loadSpatial = vi.fn(() => import('@luma-contributors/analysis/gpu-spatial-analysis'));
const trajectory = defineOperatorPipeline({
  operators: {
    core: () => import('@luma-contributors/analysis/analysis-core'),
    spatial: loadSpatial
  },
  id: 'sampled-length',
  inputKey: ({positions, timestamps, step}: Observations) => [positions, timestamps, step],
  build({device, graph, own, operators}, count: number) {
    const {GPUParameterBuffer} = operators.core;
    const {
      GPUTrajectoryMetrics,
      GPUTrajectoryResample,
      getGPUTrajectoryClockParameterValues,
      GPU_TRAJECTORY_CLOCK_PARAMETER_LENGTH
    } = operators.spatial;
    const clock = own(
      new GPUParameterBuffer(device, {
        id: 'clock',
        format: 'float32',
        length: GPU_TRAJECTORY_CLOCK_PARAMETER_LENGTH
      })
    );
    const trackOffsets = own(
      device.createBuffer({
        data: Uint32Array.of(0, count),
        usage: Buffer.STORAGE
      })
    );
    const trackLengths = own(
      device.createBuffer({
        byteLength: 4,
        usage: Buffer.STORAGE | Buffer.COPY_SRC
      })
    );
    function view<Format extends 'float32' | 'float32x2' | 'uint32'>(
      id: string,
      format: Format,
      length: number,
      buffer?: Buffer
    ) {
      const byteLength = length * (format === 'float32x2' ? 8 : 4);
      const handle = graph.importBuffer({id, byteLength, usage: Buffer.STORAGE}, buffer);
      return graph.createDataView(handle, {format, length});
    }
    const offsets = view('offsets', 'uint32', 2, trackOffsets);
    const samples = createTransientView(graph, 'samples', 'float32x2', count);
    const sampleTimes = createTransientView(graph, 'sample-times', 'float32', count);
    graph.add(
      new GPUTrajectoryResample({
        positions: view('positions', 'float32x2', count),
        timestamps: view('timestamps', 'float32', count),
        trackOffsets: offsets,
        sampleCount: count,
        spacing: 'clock',
        clock: clock.importToGraph(graph),
        output: {samples, sampleTimes}
      })
    );
    graph.add(
      new GPUTrajectoryMetrics({
        positions: samples,
        timestamps: sampleTimes,
        trackOffsets: offsets,
        output: {trackLengths: view('lengths', 'float32', 1, trackLengths)}
      })
    );
    let lastStep: number | undefined;
    return {
      outputs: {trackLengths},
      bind({positions, timestamps, step}: Observations) {
        if (lastStep !== step) {
          clock.write(getGPUTrajectoryClockParameterValues({start: 0, step}));
          lastStep = step;
        }
        return {parameters: undefined, buffers: {positions, timestamps}};
      }
    };
  }
});

async function readLength(buffer: Buffer) {
  const bytes = await buffer.readAsync(0, 4);
  return new DataView(bytes.buffer, bytes.byteOffset, 4).getFloat32(0, true);
}

it('resamples a track and measures it in one submission, then reuses the graph on a borrowed encoder', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Trajectory commands require WebGPU');
  expect(loadSpatial).not.toHaveBeenCalled();
  const session = await trajectory.create(device, 3);
  expect(loadSpatial).toHaveBeenCalledTimes(1);
  const positions = device.createBuffer({
    data: Float32Array.of(0, 0, 6, 0, 6, 8),
    usage: Buffer.STORAGE
  });
  const replacement = device.createBuffer({
    data: Float32Array.of(0, 0, 3, 0, 3, 4),
    usage: Buffer.STORAGE
  });
  const timestamps = device.createBuffer({data: Float32Array.of(0, 2, 4), usage: Buffer.STORAGE});
  const submissions = vi.spyOn(device, 'submit');
  const reads = vi.spyOn(positions, 'readAsync');
  const release: Array<() => void> = [];
  try {
    const first = session.run({positions, timestamps, step: 1});
    expect(first.revision).toBe(1);
    expect(first.isCurrent()).toBe(true);
    expect(submissions).toHaveBeenCalledTimes(1);
    expect(reads).not.toHaveBeenCalled();
    const {trackLengths} = first.outputs;
    expect(await readLength(trackLengths)).toBeCloseTo(6);
    submissions.mockClear();
    const encoder = device.createCommandEncoder();
    const second = session.encode(encoder, {positions, timestamps, step: 2});
    expect(submissions).not.toHaveBeenCalled();
    device.submit(encoder.finish());
    expect(first.isCurrent()).toBe(false);
    expect(second.revision).toBe(2);
    expect(second.outputs.trackLengths).toBe(trackLengths);
    expect(await readLength(trackLengths)).toBeCloseTo(14);
    expect(() => session.run({positions, timestamps, step: 0})).toThrow();
    expect(second.isCurrent()).toBe(false);
    const third = session.run({positions: replacement, timestamps, step: 2});
    expect(third.revision).toBe(3);
    expect(second.isCurrent()).toBe(false);
    expect(await readLength(third.outputs.trackLengths)).toBeCloseTo(7);
    expect(loadSpatial).toHaveBeenCalledTimes(1);
    release.push(third.retain(), third.retain());
    session.destroy();
    session.destroy();
    expect(third.isCurrent()).toBe(false);
    expect(() => session.run({positions, timestamps, step: 1})).toThrow('unavailable');
    release[0]();
    release[0]();
    expect(trackLengths.destroyed).toBe(false);
    release[1]();
    expect(trackLengths.destroyed).toBe(true);
    expect(third.retain).toThrow('released');
    expect(positions.destroyed || timestamps.destroyed || replacement.destroyed).toBe(false);
  } finally {
    submissions.mockRestore();
    reads.mockRestore();
    session.destroy();
    release.forEach(callback => callback());
    positions.destroy();
    replacement.destroy();
    timestamps.destroy();
  }
}, 60000);

it('cleans resources exactly once in reverse registration order when building fails', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Command pipelines require WebGPU');
  const cleanup: string[] = [];
  const pipeline = defineCommandPipeline({
    id: 'incomplete',
    async build({own}) {
      const resource = own({destroy: () => cleanup.push('first')});
      own(resource);
      await Promise.resolve();
      own({destroy: () => cleanup.push('second')});
      throw new Error('setup failed');
    }
  });
  await expect(pipeline.create(device, undefined)).rejects.toThrow('setup failed');
  expect(cleanup).toEqual(['second', 'first']);
});

it('continues a borrowed frame after a failed copy graph and discards the copy on a dedicated encoder', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Command pipelines require WebGPU');
  const failure = new Error('after the first command');
  const destination = device.createBuffer({
    data: Float32Array.of(0),
    usage: Buffer.COPY_DST | Buffer.COPY_SRC
  });
  const pipeline = defineCommandPipeline({
    id: 'failed-copy',
    build({device, graph, own}) {
      const source = own(device.createBuffer({data: Float32Array.of(7), usage: Buffer.COPY_SRC}));
      const sourceHandle = graph.importBuffer(
        {id: 'source', byteLength: 4, usage: Buffer.COPY_SRC},
        source
      );
      const destinationHandle = graph.importBuffer(
        {id: 'destination', byteLength: 4, usage: Buffer.COPY_DST},
        destination
      );
      graph.addCopyPass({
        id: 'copy-row',
        resources: [
          {buffer: sourceHandle, usage: 'copy-source'},
          {buffer: destinationHandle, usage: 'copy-destination'}
        ],
        compile: () => ({
          encode: ({commandEncoder, getBuffer}) => {
            commandEncoder.copyBufferToBuffer({
              sourceBuffer: getBuffer(sourceHandle),
              sourceOffset: 0,
              destinationBuffer: getBuffer(destinationHandle),
              destinationOffset: 0,
              size: 4
            });
          }
        })
      });
      graph.addCopyPass({
        id: 'fail-after-copy',
        dependsOn: ['copy-row'],
        compile: () => ({
          encode: () => {
            throw failure;
          }
        })
      });
      return {outputs: {}, bind: () => ({parameters: undefined})};
    }
  });
  const session = await pipeline.create(device, undefined);
  const encoder = device.createCommandEncoder();
  try {
    expect(() => session.run(undefined)).toThrow(failure);
    expect(await readLength(destination)).toBe(0);
    const onError = vi.fn();
    const nextFrameCallback = vi.fn((): undefined => undefined);
    const unprintable: unknown = Object.create(null);
    const frames = new AnalysisFrameEffect({
      subscriptions: new Set([
        ({commandEncoder}) => {
          try {
            session.encode(commandEncoder, undefined);
          } catch (error) {
            expect(error).toBe(failure);
            throw unprintable;
          }
        },
        nextFrameCallback
      ])
    });
    frames.setup({
      device: {commandEncoder: encoder},
      deck: {props: {onError}}
    } as unknown as EffectContext);
    frames.preRender({pass: 'screen', layers: [], viewports: [new Viewport({id: 'map'})]});
    expect(onError).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({cause: unprintable}));
    expect(nextFrameCallback).toHaveBeenCalledOnce();
    device.submit(encoder.finish());
    expect(await readLength(destination)).toBe(7);
  } finally {
    encoder.destroy();
    session.destroy();
    destination.destroy();
  }
}, 60000);

it('binds an imported contributor to a live column with no host conversion', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Trajectory commands require WebGPU');
  const pipeline = defineContributorPipeline(GPUTrajectoryMetrics, {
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
        bind(input: {positions: Buffer; timestamps: Buffer}) {
          return {parameters: undefined, buffers: input};
        }
      };
    }
  });
  const session = await pipeline.create(device, 2);
  const positions = device.createBuffer({data: Float32Array.of(0, 0, 3, 4), usage: Buffer.STORAGE});
  const timestamps = device.createBuffer({data: Float32Array.of(0, 1), usage: Buffer.STORAGE});
  try {
    const result = session.run({positions, timestamps});
    expect(await readLength(result.outputs.lengths)).toBeCloseTo(5);
  } finally {
    session.destroy();
    positions.destroy();
    timestamps.destroy();
  }
}, 60000);
