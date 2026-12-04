// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPURasterWindow} from '../../../src/raster-analysis/raster-window/index';
import {
  decodeRasterWindowFloatSum,
  decodeRasterWindowIntegerSum,
  GPURasterWindowReduction,
  RASTER_WINDOW_FLOAT_SUM_UNIT,
  RASTER_WINDOW_FLOAT_SUM_WORD_COUNT,
  RasterWindowExecution,
  type RasterWindowExecutionInput,
  type RasterWindowReduction
} from '../../../src/raster-analysis/windowed-execution/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {createOutputBuffer} from '../../utils/gpu-contributor-test-utils';
import {
  computeResidentReference,
  decodeFixtureWindow,
  INTEGER_EDGES,
  INTEGER_GRID,
  INTEGER_VALIDITY,
  INTEGER_VALUES,
  makeOutput,
  makeWindowPlan
} from './windowed-execution-reference';

async function reduceWindow(
  device: Device,
  input: RasterWindowExecutionInput
): Promise<RasterWindowReduction> {
  const {raster, windowOptions, description, window, format, histogramEdges, deferRelease} = input;
  const graph = new GPUCommandGraph(device, {id: `raster-test-${window.index}`});
  const createBuffer = (length: number): Buffer => {
    const buffer = createOutputBuffer(device, length);
    deferRelease(() => buffer.destroy());
    return buffer;
  };
  const values = importGraphBuffer(graph, 'samples', createBuffer(description.pixelCount), format);
  const validity = importGraphBuffer(
    graph,
    'sample-validity',
    createBuffer(description.pixelCount),
    'uint32'
  );
  const inputComplete = importGraphBuffer(graph, 'input-complete', createBuffer(1), 'uint32');
  const resident = new GPURasterWindow({
    raster,
    window: windowOptions,
    output: {bands: [{values, validity}], status: {complete: inputComplete}}
  });
  const band = resident.raster.bands[0];
  if (band.storage.kind !== 'buffer' || band.format !== format)
    throw new Error('expected resident buffer band');
  graph.add(resident);

  const SampleArray =
    format === 'sint32' ? Int32Array : format === 'float32' ? Float32Array : Uint32Array;
  const edges = createBuffer(histogramEdges.length);
  edges.write(SampleArray.from(histogramEdges));
  const sumLength = format === 'float32' ? RASTER_WINDOW_FLOAT_SUM_WORD_COUNT : 4;
  const binCount = histogramEdges.length - 1;
  const sumOffset = 1;
  const extentOffset = sumOffset + sumLength;
  const histogramOffset = extentOffset + 2;
  const countOffset = histogramOffset + binCount;
  const statusOffset = countOffset + 1;
  const packed = createBuffer(statusOffset + 2);
  const marker = 0xdeadbeef;
  packed.write(new Uint32Array(statusOffset + 2).fill(marker));
  const handle = graph.importBuffer(
    {id: 'packed', byteLength: packed.byteLength, usage: packed.usage},
    packed
  );
  const complete = graph.createDataView(handle, {
    format: 'uint32',
    length: 1,
    byteOffset: 4 * statusOffset
  });
  graph.add(
    new GPURasterWindowReduction({
      band: band as GPURasterBufferBand,
      availablePixelBounds: window.availablePixelBounds,
      corePixelBounds: window.corePixelBounds,
      histogramEdges: importGraphBuffer(graph, 'edges', edges, format),
      inputComplete,
      output: {
        sum: graph.createDataView(handle, {
          format: format === 'float32' ? 'sint32' : 'uint32',
          length: sumLength,
          byteOffset: 4 * sumOffset
        }),
        extent: graph.createDataView(handle, {format, length: 2, byteOffset: 4 * extentOffset}),
        histogram: graph.createDataView(handle, {
          format: 'uint32',
          length: binCount,
          byteOffset: 4 * histogramOffset
        }),
        validCount: graph.createDataView(handle, {
          format: 'uint32',
          length: 1,
          byteOffset: 4 * countOffset
        }),
        status: {complete}
      }
    })
  );
  const compiled = graph.compile();
  deferRelease(() => compiled.destroy());
  submitReduction(device, compiled);

  const bytes = await packed.readAsync();
  const words = new Uint32Array(bytes.buffer, bytes.byteOffset, statusOffset + 2);
  const extentByteOffset = bytes.byteOffset + 4 * extentOffset;
  const extent =
    format === 'sint32'
      ? new Int32Array(bytes.buffer, extentByteOffset, 2)
      : format === 'float32'
        ? new Float32Array(bytes.buffer, extentByteOffset, 2)
        : words.subarray(extentOffset, extentOffset + 2);
  const validCount = words[countOffset];
  const sum =
    format === 'float32'
      ? decodeRasterWindowFloatSum(
          new Int32Array(bytes.buffer, bytes.byteOffset + 4 * sumOffset, sumLength)
        )
      : decodeRasterWindowIntegerSum(words.subarray(sumOffset, extentOffset), validCount, format);
  expect(words[0]).toBe(marker);
  expect(words[statusOffset + 1]).toBe(marker);
  return {
    sum,
    validCount,
    minimum: extent[0],
    maximum: extent[1],
    histogram: words.subarray(histogramOffset, countOffset),
    status: {complete: words[statusOffset]}
  };
}

function submitReduction(device: Device, compiled: CompiledGPUCommandGraph): void {
  const encoder = device.createCommandEncoder();
  try {
    compiled.encode(encoder, {parameters: undefined});
    device.submit(encoder.finish());
  } finally {
    encoder.destroy();
  }
}

it('matches a resident integer oracle on ragged cores with clipped nodata halos', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const plan = makeWindowPlan(INTEGER_GRID, 2, 3, 2);
  expect(plan.windowCount).toBe(9);
  const output = makeOutput(INTEGER_EDGES.length - 1);
  const expected = computeResidentReference(INTEGER_VALUES, INTEGER_EDGES, INTEGER_VALIDITY);
  const countsByWindow = new Map<number, number>();
  const execution = new RasterWindowExecution({
    plan,
    decodedBandCount: 1,
    format: 'uint32',
    histogramEdges: INTEGER_EDGES,
    output,
    readWindow: ({window}) =>
      decodeFixtureWindow(
        INTEGER_GRID,
        window.availablePixelBounds,
        INTEGER_VALUES,
        INTEGER_VALIDITY
      ),
    async executeWindow(input) {
      expect(input.description.grid.affine).toEqual(input.window.inputGrid.affine);
      const {width, height} = input.window.inputGrid;
      const [left, top, right, bottom] = input.window.padding;
      expect(input.description.availablePixelBounds).toEqual([0, 0, width, height]);
      expect(input.description.requestedPixelBounds).toEqual([
        0 - left,
        0 - top,
        width + right,
        height + bottom
      ]);
      const partial = await reduceWindow(device, input);
      countsByWindow.set(input.window.index, partial.validCount);
      return partial;
    }
  });
  await execution.run();
  expect(countsByWindow.get(8)).toBe(0); // The last 1 × 1 core is nodata, surrounded by valid halo.
  expect(output.status.complete[0]).toBe(1);
  expect(output.validCount[0]).toBe(expected.validCount);
  expect(Array.from(output.histogram)).toEqual(expected.histogram);
  expect(output.minimum[0]).toBe(expected.minimum);
  expect(output.maximum[0]).toBe(expected.maximum);
  expect(output.sum[0]).toBe(Number(expected.sum));
});

it.each([
  {
    format: 'sint32',
    values: Int32Array.of(-2147483648, -16777217, 16777217, 2147483647, -3, -1, 0, 4),
    edges: [-2147483648, -16777217, 0, 2147483647]
  },
  {
    format: 'float32',
    values: Float32Array.of(-3.5, NaN, 2.75, Infinity, -0.125, 1.125, -Infinity, 4),
    edges: [-3.5, 0, 1.125, 4]
  }
] as const)('matches signed or floating resident values for $format', async ({
  format,
  values,
  edges
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = {...INTEGER_GRID, width: 4, height: 2};
  const expected = computeResidentReference(values, edges);
  const output = makeOutput(edges.length - 1);
  const execution = new RasterWindowExecution({
    plan: makeWindowPlan(grid, 2, 2, 1),
    decodedBandCount: 1,
    format,
    histogramEdges: edges,
    output,
    readWindow: ({window}) => decodeFixtureWindow(grid, window.availablePixelBounds, values),
    executeWindow: input => reduceWindow(device, input)
  });
  await execution.run();
  expect(output.status.complete[0]).toBe(1);
  expect(output.validCount[0]).toBe(expected.validCount);
  expect(output.minimum[0]).toBe(expected.minimum);
  expect(output.maximum[0]).toBe(expected.maximum);
  expect(Array.from(output.histogram)).toEqual(expected.histogram);
  // The fixture's small binary fractions, or integer decomposition, give exact sums.
  expect(output.sum[0]).toBe(Number(expected.sum));
});

it.each([
  {
    samples: [-(2 ** -149), 1],
    edges: [-1, 0, 2],
    minimum: -(2 ** -149),
    maximum: 1,
    histogram: [1, 1]
  },
  {samples: [-0, 0], edges: [-1, 0, 2], minimum: -0, maximum: 0, histogram: [0, 2]},
  {
    samples: [-(2 ** -149), 0],
    edges: [-1, -(2 ** -149), 0],
    minimum: -(2 ** -149),
    maximum: 0,
    histogram: [0, 2]
  }
])('preserves raw float extrema and bins subnormals and signed zeros ($samples)', async ({
  samples,
  edges,
  minimum,
  maximum,
  histogram
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = {...INTEGER_GRID, width: 2, height: 1};
  const values = Float32Array.from(samples);
  const output = makeOutput(2);
  await new RasterWindowExecution({
    plan: makeWindowPlan(grid, 1, 2, 1),
    decodedBandCount: 1,
    format: 'float32',
    histogramEdges: edges,
    output,
    readWindow: ({window}) => decodeFixtureWindow(grid, window.availablePixelBounds, values),
    executeWindow: input => reduceWindow(device, input)
  }).run();
  expect(output.status.complete[0]).toBe(1);
  expect(output.validCount[0]).toBe(2);
  expect(output.minimum[0]).toBe(minimum);
  expect(output.maximum[0]).toBe(maximum);
  expect(Array.from(output.histogram)).toEqual(histogram);
  expect(output.sum[0]).toBe(samples[0] + samples[1]);
});

it.each([
  {samples: [1, 2 ** -25], expected: 1 + 2 ** -25},
  {samples: [3.4e38, 3.4e38], expected: 2 * Math.fround(3.4e38)},
  {samples: [3.4e38, 2 ** -149, -3.4e38], expected: 2 ** -149}
])('rounds the float sum identically for resident and one-cell cores ($samples)', async ({
  samples,
  expected
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = {...INTEGER_GRID, width: samples.length, height: 1};
  const values = Float32Array.from(samples);
  for (const coreWidth of [samples.length, 1]) {
    const plan = makeWindowPlan(grid, 2, coreWidth, 1);
    expect(plan.windowCount).toBe(samples.length / coreWidth);
    const output = makeOutput(2);
    await new RasterWindowExecution({
      plan,
      decodedBandCount: 1,
      format: 'float32',
      histogramEdges: [-2, 0, 2],
      output,
      readWindow: ({window}) => decodeFixtureWindow(grid, window.availablePixelBounds, values),
      executeWindow: input => reduceWindow(device, input)
    }).run();
    expect(output.status.complete[0]).toBe(1);
    expect(output.validCount[0]).toBe(samples.length);
    expect(output.sum[0]).toBe(expected);
  }
});

it('replays moved GPU edges and updates a certificate packed next to validCount', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const allocate = (count: number) => {
    const buffer = createOutputBuffer(device, count);
    buffers.push(buffer);
    return buffer;
  };
  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    const values = allocate(2);
    const inputComplete = allocate(1);
    const edgeValues = allocate(3);
    const sum = allocate(RASTER_WINDOW_FLOAT_SUM_WORD_COUNT);
    const statusWords = allocate(2);
    const histogram = allocate(2);
    const statusHandle = graph.importBuffer(
      {
        id: 'status-words',
        byteLength: statusWords.byteLength,
        usage: statusWords.usage
      },
      statusWords
    );
    graph.add(
      new GPURasterWindowReduction({
        availablePixelBounds: [0, 0, 2, 1],
        corePixelBounds: [0, 0, 2, 1],
        histogramEdges: importGraphBuffer(graph, 'edges', edgeValues, 'float32'),
        band: {
          id: 'values',
          format: 'float32',
          storage: {kind: 'buffer', values: importGraphBuffer(graph, 'values', values, 'float32')}
        },
        inputComplete: importGraphBuffer(graph, 'source-complete', inputComplete, 'uint32'),
        output: {
          sum: importGraphBuffer(graph, 'sum', sum, 'sint32'),
          extent: importGraphBuffer(graph, 'extent', allocate(2), 'float32'),
          histogram: importGraphBuffer(graph, 'histogram', histogram, 'uint32'),
          validCount: graph.createDataView(statusHandle, {format: 'uint32', length: 1}),
          status: {
            complete: graph.createDataView(statusHandle, {
              format: 'uint32',
              length: 1,
              byteOffset: 4
            })
          }
        }
      })
    );
    compiled = graph.compile();
    for (const [
      samples,
      edges,
      upstream,
      expectedStatus,
      expectedCount,
      expectedHistogram,
      expectedSum
    ] of [
      [[NaN, 1], [0, 1, 4], 1, 1, 1, [0, 1], 1],
      [[NaN, 1], [0, 2, 4], 1, 1, 1, [1, 0], 1],
      [[3.4e38, 3.4e38], [0, 2, 4], 1, 1, 2, [0, 0], 2 * Math.fround(3.4e38)],
      [[NaN, 1], [0, 2, 2], 1, 0, 1, undefined, 1],
      [[NaN, 1], [0, NaN, 4], 1, 0, 1, undefined, 1],
      [[0.5, -1], [0, 1, 4], 0, 0, 2, undefined, -0.5],
      [[0.5, -1], [0, 1, 4], 1, 1, 2, [1, 0], -0.5]
    ] as const) {
      values.write(Float32Array.from(samples));
      edgeValues.write(Float32Array.from(edges));
      inputComplete.write(Uint32Array.of(upstream));
      submitReduction(device, compiled);
      const status = await statusWords.readAsync();
      expect(Array.from(new Uint32Array(status.buffer, status.byteOffset, 2))).toEqual([
        expectedCount,
        expectedStatus
      ]);
      if (expectedHistogram) {
        const histogramBytes = await histogram.readAsync();
        expect(
          Array.from(new Uint32Array(histogramBytes.buffer, histogramBytes.byteOffset, 2))
        ).toEqual(expectedHistogram);
      }
      const digitBytes = await sum.readAsync();
      const digits = new Int32Array(
        digitBytes.buffer,
        digitBytes.byteOffset,
        RASTER_WINDOW_FLOAT_SUM_WORD_COUNT
      );
      expect(Number(decodeRasterWindowFloatSum(digits)) * RASTER_WINDOW_FLOAT_SUM_UNIT).toBe(
        expectedSum
      );
    }
  } finally {
    compiled?.destroy();
    for (const buffer of buffers.reverse()) buffer.destroy();
  }
});

it.each([
  {samples: [7, 99], noDataValue: 99, aliasValidity: false, expected: [1, 7, 7, 7, 1]},
  {samples: [0, 1, 1], noDataValue: undefined, aliasValidity: true, expected: [2, 2, 1, 1, 2]}
])('honors direct native nodata and permits read-only band aliases ($samples)', async ({
  samples,
  noDataValue,
  aliasValidity,
  expected
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const allocate = (count: number) => {
    const buffer = createOutputBuffer(device, count);
    buffers.push(buffer);
    return buffer;
  };
  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    const sampleBuffer = allocate(samples.length);
    sampleBuffer.write(Uint32Array.from(samples));
    const values = importGraphBuffer(graph, 'values', sampleBuffer, 'uint32');
    const edges = allocate(2);
    edges.write(Uint32Array.of(0, 100));
    const result = allocate(9);
    const handle = graph.importBuffer(
      {id: 'result', byteLength: result.byteLength, usage: result.usage},
      result
    );
    const view = (length: number, wordOffset: number) =>
      graph.createDataView(handle, {format: 'uint32', length, byteOffset: wordOffset * 4});
    graph.add(
      new GPURasterWindowReduction({
        availablePixelBounds: [0, 0, samples.length, 1],
        corePixelBounds: [0, 0, samples.length, 1],
        histogramEdges: importGraphBuffer(graph, 'edges', edges, 'uint32'),
        band: {
          id: 'values',
          format: 'uint32',
          noDataValue,
          storage: {kind: 'buffer', values},
          validity: aliasValidity ? values : undefined
        },
        output: {
          sum: view(4, 0),
          extent: view(2, 4),
          histogram: view(1, 6),
          validCount: view(1, 7),
          status: {complete: view(1, 8)}
        }
      })
    );
    compiled = graph.compile();
    submitReduction(device, compiled);
    const bytes = await result.readAsync();
    const words = new Uint32Array(bytes.buffer, bytes.byteOffset, 9);
    const total = decodeRasterWindowIntegerSum(words.subarray(0, 4), words[7], 'uint32');
    expect([words[7], Number(total), words[4], words[5], words[6]]).toEqual(expected);
    expect(words[8]).toBe(1);
  } finally {
    compiled?.destroy();
    for (const buffer of buffers.reverse()) buffer.destroy();
  }
});
