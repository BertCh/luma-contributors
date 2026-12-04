// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {STREAMING_WINDOW_FLOAT_ACCUMULATOR_WGSL} from '../../../src/dataframe-analysis/streaming-window/streaming-window-float-accumulator';
import {VOLUME_ISOSURFACE_EXACT_WGSL} from '../../../src/raster-analysis/volume-isosurface/volume-isosurface-exact-wgsl';
import {VOLUME_ISOSURFACE_FIELD_WGSL} from '../../../src/raster-analysis/volume-isosurface/volume-isosurface-kernels';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {getFloatBits} from '../streaming-window-float/streaming-window-float-oracle';
import {
  getVolumeProductSums,
  getVolumeSaddleDecisions,
  getWindowWords,
  VOLUME_PRODUCTS,
  VOLUME_SADDLES,
  WINDOW_OBSERVATIONS
} from './product-reuse-reference';

async function readShaderProbe(
  props: {
    id: string;
    input: readonly number[];
    invocationCount: number;
    outputLength: number;
    declarations: string;
    body: string;
  },
  testDevice?: Device
): Promise<number[]> {
  const device = testDevice ?? (await getWebGPUTestDevice());
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const input = createInputBuffer(device, Uint32Array.from(props.input));
  try {
    const output = createOutputBuffer(device, props.outputLength);
    try {
      const inputView = importGraphBuffer(graph, 'input-words', input, 'uint32');
      const outputView = importGraphBuffer(graph, 'output-words', output, 'uint32');
      graph.add(
        createWGSLKernelNode(graph, {
          id: props.id,
          operation: 'test',
          invocationCount: props.invocationCount,
          bindings: [
            getWGSLKernelBinding('inputWords', inputView),
            getWGSLKernelBinding('outputWords', outputView, 'read_write')
          ],
          declarations: props.declarations,
          body: props.body
        })
      );
      const compiled = graph.compile();
      try {
        submitGraph(device, compiled);
        return await readUint32(output);
      } finally {
        compiled.destroy();
      }
    } finally {
      output.destroy();
    }
  } finally {
    input.destroy();
  }
}

it('releases the probe input when allocating the output throws', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = device.createBuffer({
    data: Uint32Array.of(0),
    usage: Buffer.STORAGE | Buffer.COPY_DST
  });
  const failure = new Error('forced probe output allocation failure');
  const allocation = vi
    .spyOn(device, 'createBuffer')
    .mockImplementationOnce(() => input)
    .mockImplementationOnce(() => {
      throw failure;
    });
  try {
    await expect(
      readShaderProbe(
        {
          id: 'product-reuse-allocation-failure',
          input: [0],
          invocationCount: 1,
          outputLength: 1,
          declarations: '',
          body: 'outputWords[outputWordsOffset + index] = inputWords[inputWordsOffset + index];'
        },
        device
      )
    ).rejects.toBe(failure);
    expect(input.destroyed).toBe(true);
  } finally {
    allocation.mockRestore();
    if (!input.destroyed) input.destroy();
  }
});

it('matches the exact rolling-window oracle at the statistic word boundary', async () => {
  const expected = getWindowWords();
  const actual = await readShaderProbe({
    id: 'window-product-reuse',
    input: WINDOW_OBSERVATIONS.flat().map(getFloatBits),
    invocationCount: WINDOW_OBSERVATIONS.length,
    outputLength: expected.length,
    declarations: STREAMING_WINDOW_FLOAT_ACCUMULATOR_WGSL,
    body: /* wgsl */ `
var sum: WindowAccumulator;
var sumOfSquares: WindowAccumulator;
let firstWord = inputWordsOffset + 3u * index;
accumulateObservation(&sum, &sumOfSquares, inputWords[firstWord]);
accumulateObservation(&sum, &sumOfSquares, inputWords[firstWord + 1u]);
accumulateObservation(&sum, &sumOfSquares, inputWords[firstWord + 2u]);
outputWords[outputWordsOffset + 2u * index] = roundWindowAccumulator(&sum);
outputWords[outputWordsOffset + 2u * index + 1u] = roundWindowAccumulator(&sumOfSquares);
`
  });
  expect(actual).toEqual(expected);
});

it('chooses the exact diagonal when rounded saddle products agree', async () => {
  const expected = getVolumeSaddleDecisions();
  const actual = await readShaderProbe({
    id: 'volume-saddle-product-reuse',
    input: VOLUME_SADDLES.flat().map(getFloatBits),
    invocationCount: VOLUME_SADDLES.length,
    outputLength: expected.length,
    declarations: `${VOLUME_ISOSURFACE_EXACT_WGSL}\n${VOLUME_ISOSURFACE_FIELD_WGSL}`,
    body: /* wgsl */ `
let firstWord = inputWordsOffset + 5u * index;
let corners = bitcast<vec4f>(vec4u(inputWords[firstWord], inputWords[firstWord + 1u],
  inputWords[firstWord + 2u], inputWords[firstWord + 3u]));
let isovalue = bitcast<f32>(inputWords[firstWord + 4u]);
outputWords[outputWordsOffset + index] = u32(connectFirstVolumeDiagonal(corners, isovalue));
`
  });
  expect(actual).toEqual(expected);
});

it('keeps all nineteen factored product words across carry, borrow and cancellation', async () => {
  const expected = getVolumeProductSums().flatMap(sum =>
    Array.from({length: 19}, (_, word) => Number(BigInt.asUintN(32, sum >> BigInt(32 * word))))
  );
  const actual = await readShaderProbe({
    id: 'volume-factored-product-reuse',
    input: VOLUME_PRODUCTS.flat().flatMap(([first, second, factor, subtract]) => [
      getFloatBits(first),
      getFloatBits(second),
      factor,
      subtract
    ]),
    invocationCount: VOLUME_PRODUCTS.length,
    outputLength: expected.length,
    declarations: VOLUME_ISOSURFACE_EXACT_WGSL,
    body: /* wgsl */ `
var sum: array<u32, 19>;
for (var term = 0u; term < 3u; term++) {
  let firstWord = inputWordsOffset + 12u * index + 4u * term;
  addVolumeProduct(&sum, bitcast<f32>(inputWords[firstWord]),
    bitcast<f32>(inputWords[firstWord + 1u]), inputWords[firstWord + 2u],
    inputWords[firstWord + 3u] != 0u);
}
for (var word = 0u; word < 19u; word++) {
  outputWords[outputWordsOffset + 19u * index + word] = sum[word];
}
`
  });
  expect(actual).toEqual(expected);
});
