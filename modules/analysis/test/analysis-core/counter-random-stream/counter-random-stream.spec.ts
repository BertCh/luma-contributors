// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {COUNTER_RANDOM_STREAM_WGSL} from '../../../src/analysis-core/counter-random-stream/counter-random-stream-kernels';
import {GPUCounterRandomStream} from '../../../src/analysis-core/counter-random-stream/gpu-counter-random-stream';
import {getCounterRandomSample} from '../../../src/analysis-core/counter-random-stream/counter-random-stream-numerics';
import {getGPUCounterRandomStreamParameterValues} from '../../../src/analysis-core/counter-random-stream/counter-random-stream-parameters';
import {
  GPUParameterBuffer,
  importGraphBuffer,
  readPackedBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  createInputBuffer,
  createOutputBuffer,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {GOLDEN_COUNTERS, GOLDEN_ROUNDING, GOLDEN_WORDS} from './counter-random-stream-goldens';
import {
  STATISTIC_CELL,
  STATISTIC_DRAW_COUNT,
  STATISTIC_SCENARIO,
  STATISTIC_SEED,
  STATISTIC_STEP,
  expectSampleStatistics,
  getFloat32Bits
} from './counter-random-stream-oracle';

const SENTINEL = 0xffffffff;
const SAMPLE_COLUMNS = ['uint32', 'uniform', 'normal', 'exponential'] as const;

type TrackResource = <Resource extends {destroy(): void}>(resource: Resource) => Resource;

function trackTestResources(onTestFinished: (cleanup: () => void) => void): TrackResource {
  const resources: {destroy(): void}[] = [];
  onTestFinished(() => {
    for (const resource of resources.reverse()) resource.destroy();
  });
  return resource => {
    resources.push(resource);
    return resource;
  };
}

function createStreamRun(
  device: Device,
  track: TrackResource,
  keyRows: Uint32Array,
  workgroupSize: number,
  partitions: readonly (readonly [first: number, count: number])[],
  pad: number,
  spareOutputRows = 0
) {
  const graph = new GPUCommandGraph(device);
  const drawCount = keyRows.length / 4;
  const bufferLength = drawCount + 2 * pad;
  const paddedKeys = new Uint32Array(Math.max(4 * bufferLength, 4));
  paddedKeys.set(keyRows, 4 * pad);
  const keyBuffer = track(createInputBuffer(device, paddedKeys));
  const parameterBuffer = track(
    new GPUParameterBuffer(device, {id: 'seed', format: 'uint32', length: 1})
  );
  const parameters = parameterBuffer.importToGraph(graph);
  const keys = importGraphBuffer(graph, 'keys', keyBuffer, 'uint32x4');
  const buffers = {
    uint32: track(createOutputBuffer(device, bufferLength + spareOutputRows)),
    uniform: track(createOutputBuffer(device, bufferLength + spareOutputRows)),
    normal: track(createOutputBuffer(device, bufferLength + spareOutputRows)),
    exponential: track(createOutputBuffer(device, bufferLength + spareOutputRows)),
    complete: track(createOutputBuffer(device, 1)),
    approximation: track(createOutputBuffer(device, 1))
  };
  const output = {
    uint32: importGraphBuffer(graph, 'uint32', buffers.uint32, 'uint32'),
    uniform: importGraphBuffer(graph, 'uniform', buffers.uniform, 'float32'),
    normal: importGraphBuffer(graph, 'normal', buffers.normal, 'float32'),
    exponential: importGraphBuffer(graph, 'exponential', buffers.exponential, 'float32'),
    status: {
      complete: importGraphBuffer(graph, 'complete', buffers.complete, 'uint32'),
      approximation: importGraphBuffer(graph, 'approximation', buffers.approximation, 'uint32')
    }
  };
  function slice<Format extends 'uint32' | 'uint32x4' | 'float32'>(
    view: GraphDataView<Format>,
    first: number,
    length: number
  ) {
    return graph.createDataView(view.buffer, {
      format: view.format,
      length,
      byteOffset: (first + pad) * view.rowByteLength
    });
  }
  for (const [first, count] of partitions) {
    const outputCount = first + count === drawCount ? count + spareOutputRows : count;
    graph.add(
      new GPUCounterRandomStream({
        id: `counter-random-stream-${first}`,
        keys: slice(keys, first, count),
        parameters,
        workgroupSize,
        output: {
          uint32: slice(output.uint32, first, outputCount),
          uniform: slice(output.uniform, first, outputCount),
          normal: slice(output.normal, first, outputCount),
          exponential: slice(output.exponential, first, outputCount),
          status: output.status
        }
      })
    );
  }
  const compiled = track(graph.compile());
  return {
    buffers,
    run(seed: number) {
      parameterBuffer.write(getGPUCounterRandomStreamParameterValues(seed));
      if (pad > 0) {
        for (const buffer of Object.values(buffers)) {
          buffer.write(new Uint32Array(buffer.byteLength / 4).fill(SENTINEL));
        }
      }
      submitGraph(device, compiled, undefined);
    },
    async readStatus() {
      return [
        (await readPackedBuffer(buffers.complete, 0, 'uint32', 1))[0],
        (await readPackedBuffer(buffers.approximation, 0, 'uint32', 1))[0]
      ];
    }
  };
}

it('matches CPU float bits and fixed goldens across workgroups, reverse dispatch order and replay', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const track = trackTestResources(onTestFinished);
  const drawCount = 139;
  const keys = new Uint32Array(drawCount * 4);
  for (let row = 0; row < drawCount; row++) {
    keys.set([row % 7, Math.imul(row, 0x9e3779b9), 0x80000000 + row, row * 3], 4 * row);
  }
  for (const [row, {key}] of GOLDEN_COUNTERS.entries()) {
    keys.set(key.slice(1), 4 * row);
  }
  // Repeat exactly the same key in a different dispatch and at a different invocation index.
  keys.set(keys.subarray(0, 4), 4 * (drawCount - 1));
  const firstCount = 67;
  const forward = createStreamRun(
    device,
    track,
    keys,
    32,
    [
      [0, firstCount],
      [firstCount, drawCount - firstCount]
    ],
    1
  );
  const reverse = createStreamRun(
    device,
    track,
    keys,
    128,
    [
      [firstCount, drawCount - firstCount],
      [0, firstCount]
    ],
    1
  );
  for (const seed of [0, 0xffffffff, 0x80000000, 0]) {
    const expected = Array.from({length: drawCount}, (_, row) =>
      getCounterRandomSample({
        seed,
        scenario: keys[4 * row],
        cell: keys[4 * row + 1],
        step: keys[4 * row + 2],
        draw: keys[4 * row + 3]
      })
    );
    const expectedColumns = {
      uint32: Uint32Array.from(expected, sample => sample.uint32),
      uniform: getFloat32Bits(expected.map(sample => sample.uniform)),
      normal: getFloat32Bits(expected.map(sample => sample.normal)),
      exponential: getFloat32Bits(expected.map(sample => sample.exponential))
    };
    for (const run of [forward, reverse]) {
      run.run(seed);
      for (const [columnIndex, column] of SAMPLE_COLUMNS.entries()) {
        const actual = await readPackedBuffer(run.buffers[column], 0, 'uint32', drawCount + 2);
        expect(actual[0]).toBe(SENTINEL);
        expect(actual[drawCount + 1]).toBe(SENTINEL);
        expect(actual.subarray(1, drawCount + 1)).toEqual(expectedColumns[column]);
        expect(actual[1]).toBe(actual[drawCount]);
        for (const [row, golden] of GOLDEN_COUNTERS.entries()) {
          if (seed === golden.key[0]) expect(actual[row + 1]).toBe(golden.bits[columnIndex]);
        }
      }
      expect(await run.readStatus()).toEqual([1, 1]);
    }
  }
});

it('checks uniformity, normal moments and exponential mean on 2^20 GPU draws', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const keys = new Uint32Array(STATISTIC_DRAW_COUNT * 4);
  for (let draw = 0; draw < STATISTIC_DRAW_COUNT; draw++) {
    keys[4 * draw] = STATISTIC_SCENARIO;
    keys[4 * draw + 1] = STATISTIC_CELL;
    keys[4 * draw + 2] = STATISTIC_STEP;
    keys[4 * draw + 3] = draw;
  }
  const run = createStreamRun(
    device,
    trackTestResources(onTestFinished),
    keys,
    64,
    [[0, STATISTIC_DRAW_COUNT]],
    0
  );
  run.run(STATISTIC_SEED);
  const uniform = await readPackedBuffer(run.buffers.uniform, 0, 'float32', STATISTIC_DRAW_COUNT);
  const normal = await readPackedBuffer(run.buffers.normal, 0, 'float32', STATISTIC_DRAW_COUNT);
  const exponential = await readPackedBuffer(
    run.buffers.exponential,
    0,
    'float32',
    STATISTIC_DRAW_COUNT
  );
  expectSampleStatistics(row => ({
    uniform: uniform[row],
    normal: normal[row],
    exponential: exponential[row]
  }));
  expect(await run.readStatus()).toEqual([1, 1]);
}, 60_000);

it('publishes a complete empty batch and preserves every caller-owned sample byte', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const run = createStreamRun(
    device,
    trackTestResources(onTestFinished),
    new Uint32Array(0),
    2,
    [[0, 0]],
    1
  );
  run.run(3);
  expect(await run.readStatus()).toEqual([1, 0]);
  for (const column of SAMPLE_COLUMNS) {
    const bits = await readPackedBuffer(run.buffers[column], 0, 'uint32', 2);
    expect(bits).toEqual(Uint32Array.of(SENTINEL, SENTINEL));
  }
});

function runSamplerShader(
  device: Device,
  track: TrackResource,
  id: string,
  input: Uint32Array,
  rowCount: number,
  outputWordsPerRow: number,
  body: string
): Promise<Uint32Array> {
  const graph = new GPUCommandGraph(device);
  const inputs = track(createInputBuffer(device, input));
  const outputs = track(createOutputBuffer(device, rowCount * outputWordsPerRow));
  graph.add(
    createWGSLKernelNode(graph, {
      id,
      operation: 'GPUCounterRandomStreamSamplerTest',
      invocationCount: rowCount,
      bindings: [
        {
          name: 'inputs',
          view: importGraphBuffer(graph, 'inputs', inputs, 'uint32'),
          type: 'u32',
          access: 'read'
        },
        {
          name: 'outputs',
          view: importGraphBuffer(graph, 'outputs', outputs, 'uint32'),
          type: 'u32',
          access: 'read_write'
        }
      ],
      declarations: COUNTER_RANDOM_STREAM_WGSL,
      body
    })
  );
  const compiled = track(graph.compile());
  submitGraph(device, compiled, undefined);
  return readPackedBuffer(outputs, 0, 'uint32', rowCount * outputWordsPerRow);
}

it('lets a separate WGSL consumer call all four public samplers with the pinned replay bits', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const actual = await runSamplerShader(
    device,
    trackTestResources(onTestFinished),
    'public-counter-random-samplers',
    Uint32Array.from(GOLDEN_COUNTERS.flatMap(({key}) => [...key])),
    GOLDEN_COUNTERS.length,
    4,
    `let inputRow = inputsOffset + 5u * index;
  let outputRow = outputsOffset + 4u * index;
  let key = CounterRandomKey(
    inputs[inputRow], inputs[inputRow + 1u], inputs[inputRow + 2u],
    inputs[inputRow + 3u], inputs[inputRow + 4u]
  );
  outputs[outputRow] = counterRandomUint32(key);
  outputs[outputRow + 1u] = bitcast<u32>(counterRandomUniform(key));
  outputs[outputRow + 2u] = bitcast<u32>(counterRandomNormal(key));
  outputs[outputRow + 3u] = bitcast<u32>(counterRandomExponential(key));`
  );
  expect(actual).toEqual(Uint32Array.from(GOLDEN_COUNTERS.flatMap(({bits}) => [...bits])));
});

it('pins WGSL endpoint, quadrant and float32 rounding behavior from direct word inputs', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const roundingForRow = (row: number) => GOLDEN_ROUNDING[row % GOLDEN_ROUNDING.length];
  const actual = await runSamplerShader(
    device,
    trackTestResources(onTestFinished),
    'counter-random-transform-words',
    Uint32Array.from(
      GOLDEN_WORDS.flatMap(({words}, row) => [...words, roundingForRow(row).magnitude])
    ),
    GOLDEN_WORDS.length,
    3,
    `let inputRow = inputsOffset + 4u * index;
  let outputRow = outputsOffset + 3u * index;
  outputs[outputRow] = bitcast<u32>(counterRandomNormalFromWords(inputs[inputRow], inputs[inputRow + 1u]));
  outputs[outputRow + 1u] = bitcast<u32>(counterRandomExponentialFromWord(inputs[inputRow + 2u]));
  outputs[outputRow + 2u] = bitcast<u32>(counterRandomFixedToFloat(inputs[inputRow + 3u]));`
  );
  expect(actual).toEqual(
    Uint32Array.from(GOLDEN_WORDS.flatMap(({bits}, row) => [...bits, roundingForRow(row).bits]))
  );
});

it('preserves spare rows inside caller-owned output views through submission and replay', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const goldens = [GOLDEN_COUNTERS[0], GOLDEN_COUNTERS[3], GOLDEN_COUNTERS[4]];
  const keys = Uint32Array.from(goldens.flatMap(({key}) => key.slice(1)));
  const run = createStreamRun(device, trackTestResources(onTestFinished), keys, 32, [[0, 3]], 0, 2);
  const sentinels = Uint32Array.of(0xdeadbeef, 0xabad1dea);
  for (const column of SAMPLE_COLUMNS)
    run.buffers[column].write(sentinels, 3 * Uint32Array.BYTES_PER_ELEMENT);
  for (const seed of [0, 1, 0]) {
    run.run(seed);
    for (const [columnIndex, column] of SAMPLE_COLUMNS.entries()) {
      const actual = await readPackedBuffer(run.buffers[column], 0, 'uint32', 5);
      expect(actual.subarray(3)).toEqual(sentinels);
      const expected = goldens.map(({key: [, scenario, cell, step, draw], bits}) => {
        if (seed === 0) return bits[columnIndex];
        const sample = getCounterRandomSample({seed, scenario, cell, step, draw});
        return column === 'uint32' ? sample.uint32 : getFloat32Bits([sample[column]])[0];
      });
      expect(actual.subarray(0, 3)).toEqual(Uint32Array.from(expected));
    }
    expect(await run.readStatus()).toEqual([1, 1]);
  }
});
