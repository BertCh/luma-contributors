// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  GPUCommandGraph,
  type CompiledGPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPURasterBlockCodecLayout,
  getGPURasterBlockCodecParameterValues,
  GPU_RASTER_BLOCK_CODEC_PARAMETER_LENGTH,
  GPURasterBlockCodec,
  GPURasterBlockCodecOperation,
  RASTER_BLOCK_CODEC_SAMPLE_WGSL
} from '../../../src/raster-analysis/block-codec';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {
  decodeBlockCodecOracle,
  encodeBlockCodecOracle,
  makeBlockCodecFixture,
  roundCodecOracle
} from './block-codec-oracle';

const CANARY = 0x12345678;

function createPaddedDestination<Format extends 'float32' | 'uint32'>(
  device: Device,
  graph: GPUCommandGraph,
  name: string,
  format: Format,
  length: number,
  prefix: number
): {view: GraphDataView<Format>; buffer: Buffer} {
  const count = prefix + length + 2;
  const buffer = device.createBuffer({
    data: new Uint32Array(count).fill(CANARY),
    usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
  });
  const handle = graph.importBuffer(
    {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
    buffer
  );
  return {
    buffer,
    view: graph.createDataView(handle, {format, length: length + 1, byteOffset: 4 * prefix})
  };
}

it('encodes, decodes and independently samples identical words across masks, edge blocks and replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makeBlockCodecFixture();
  const {width, height, values, validity, noDataValue} = input;
  values[53] = -32768;
  const layout = getGPURasterBlockCodecLayout({width, height});
  const grid = {
    width,
    height,
    affine: [31, 4, 100, 2, -29, 500] as const,
    pixelInterpretation: 'area' as const
  };
  const graph = new GPUCommandGraph(device);
  const valuesBuffer = createInputBuffer(device, values);
  const validityBuffer = createInputBuffer(device, validity!);
  const compressed = createPaddedDestination(
    device,
    graph,
    'compressed',
    'uint32',
    layout.compressedWordCount,
    3
  );
  const maximumError = createPaddedDestination(
    device,
    graph,
    'maximum-error',
    'float32',
    layout.blockCount,
    1
  );
  const decoded = createPaddedDestination(device, graph, 'decoded', 'float32', layout.cellCount, 2);
  const decodedValidity = createPaddedDestination(
    device,
    graph,
    'decoded-validity',
    'uint32',
    layout.cellCount,
    0
  );
  const approximation = createOutputBuffer(device, 1);
  const parameters = new GPUParameterBuffer(device, {
    id: 'nodata-parameters',
    format: 'uint32',
    length: GPU_RASTER_BLOCK_CODEC_PARAMETER_LENGTH,
    values: getGPURasterBlockCodecParameterValues({noDataValue})
  });
  // 17 and 65 are coprime. Every cell is sampled exactly once in a different order.
  const queries = Uint32Array.from(
    {length: layout.cellCount},
    (_, index) => (17 * index + 3) % layout.cellCount
  );
  const queryBuffer = createInputBuffer(device, queries);
  const sampledBuffer = createOutputBuffer(device, layout.cellCount * 2);
  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    graph.add(
      new GPURasterBlockCodec({
        mode: 'encode',
        grid,
        band: {
          id: 'elevation',
          format: 'float32',
          noDataValue,
          storage: {
            kind: 'buffer',
            values: importGraphBuffer(graph, 'source', valuesBuffer, 'float32')
          },
          validity: importGraphBuffer(graph, 'mask', validityBuffer, 'uint32')
        },
        parameters: parameters.importToGraph(graph),
        output: {
          compressed: compressed.view,
          maximumError: maximumError.view,
          status: {
            approximation: importGraphBuffer(graph, 'approximation', approximation, 'uint32')
          }
        }
      })
    );
    graph.add(
      new GPURasterBlockCodec({
        mode: 'decode',
        grid,
        compressed: compressed.view,
        output: {values: decoded.view, validity: decodedValidity.view}
      })
    );
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'sample-queries',
        operation: 'BlockCodecConsumer',
        invocationCount: queries.length,
        bindings: [
          {name: 'words', view: compressed.view, type: 'u32', access: 'read'},
          {
            name: 'queries',
            view: importGraphBuffer(graph, 'queries', queryBuffer, 'uint32'),
            type: 'u32',
            access: 'read'
          },
          {
            name: 'samples',
            view: importGraphBuffer(graph, 'samples', sampledBuffer, 'uint32'),
            type: 'u32',
            access: 'read_write'
          }
        ],
        declarations: RASTER_BLOCK_CODEC_SAMPLE_WGSL,
        body: /* wgsl */ `
let cell = queries[queriesOffset + index];
let address = getRasterBlockCodecAddress(cell % ${width}u, cell / ${width}u, ${layout.blockColumns}u);
let base = wordsOffset + address.x * 4u;
let sample = sampleRasterBlockCodec(
  vec4<u32>(words[base], words[base + 1u], words[base + 2u], words[base + 3u]), address.y
);
samples[samplesOffset + 2u * index] = sample.valueBits;
samples[samplesOffset + 2u * index + 1u] = sample.validity;`
      })
    );
    compiled = graph.compile();
    for (const frame of [0, 1]) {
      if (frame === 1) {
        // Switch the first block to all-nodata, turn the previous all-nodata block into a
        // one-sided refinement fixture, and keep partial blocks and the extreme-value tile.
        for (let row = 0; row < 4; row++) {
          validity!.fill(0, row * width, row * width + 4);
          values.set([0, 16, 224, 16], row * width + 8);
        }
        valuesBuffer.write(values);
        validityBuffer.write(validity!);
        approximation.write(Uint32Array.of(0));
        input.noDataValue = -32768;
        parameters.write(getGPURasterBlockCodecParameterValues({noDataValue: input.noDataValue}));
      }
      submitGraph(device, compiled, undefined);
      const encoded = encodeBlockCodecOracle(input);
      const expected = decodeBlockCodecOracle(encoded.words, width, height);
      const withCanaries = (words: number[], prefix: number) => [
        ...Array<number>(prefix).fill(CANARY),
        ...words,
        CANARY,
        CANARY
      ];
      expect(await readUint32(compressed.buffer)).toEqual(withCanaries(encoded.words, 3));
      expect(await readUint32(maximumError.buffer)).toEqual(withCanaries(encoded.maximumErrors, 1));
      expect(await readUint32(decoded.buffer)).toEqual(withCanaries(expected.rasterBits, 2));
      const validityWords = await readUint32(decodedValidity.buffer);
      expect(validityWords).toEqual(withCanaries(expected.validity, 0));
      expect([validityWords[5], validityWords[53]]).toEqual(frame === 0 ? [0, 1] : [1, 0]);
      expect(await readUint32(approximation)).toEqual([1]);
      expect(await readUint32(sampledBuffer)).toEqual(
        Array.from(queries).flatMap(cell => [expected.rasterBits[cell], expected.validity[cell]])
      );
    }
  } finally {
    compiled?.destroy();
    parameters.destroy();
    for (const buffer of [
      valuesBuffer,
      validityBuffer,
      compressed.buffer,
      maximumError.buffer,
      decoded.buffer,
      decodedValidity.buffer,
      approximation,
      queryBuffer,
      sampledBuffer
    ]) {
      buffer.destroy();
    }
  }
});

it('matches exact binary32 arithmetic across cancellation, guarded shifts and exponent gaps', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const inputs: number[] = [];
  const expected: number[] = [];
  const addCase = (
    first: number,
    second: number,
    firstWeight: number,
    secondWeight: number,
    divisor: number,
    outward: boolean
  ) => {
    inputs.push(first, second, firstWeight, secondWeight, divisor, Number(outward));
    expected.push(roundCodecOracle(first, second, firstWeight, secondWeight, divisor, outward));
  };
  addCase(0x3f800000, 0x3f800001, 1, 1, 2, false);
  addCase(0x3f800001, 0x3f800002, 1, 1, 2, false);
  addCase(0x7f7fffff, 0x7f7fffff, 1, 1, 1, true);
  addCase(0x00800000, 0x807fffff, 1, 1, 1, true);
  addCase(0x7f7fffff, 0x80000001, 1, 1, 1, true);
  addCase(0x3f800000, 0x00000001, 1, 1, 1, true);
  let random = 12345;
  function nextFiniteWord() {
    do {
      random ^= random << 13;
      random ^= random >>> 17;
      random ^= random << 5;
    } while (((random >>> 23) & 255) === 255);
    return random >>> 0;
  }
  for (let exponent = 0; exponent < 255; exponent++) {
    // Hit each exponent explicitly, then vary both signs and significands independently.
    const first = ((nextFiniteWord() & 0x807fffff) | (exponent << 23)) >>> 0;
    const second = nextFiniteWord();
    for (const divisor of [4, 5, 7, 8]) {
      for (let weight = 1; weight < divisor; weight++) {
        addCase(first, second, weight, divisor - weight, divisor, false);
      }
    }
    addCase(first, second, 1, 1, 1, true);
  }
  const graph = new GPUCommandGraph(device);
  const inputBuffer = createInputBuffer(device, Uint32Array.from(inputs));
  const resultBuffer = createOutputBuffer(device, expected.length);
  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'codec-arithmetic',
        operation: 'BlockCodecArithmetic',
        invocationCount: expected.length,
        bindings: [
          {
            name: 'operands',
            view: importGraphBuffer(graph, 'operands', inputBuffer, 'uint32'),
            type: 'u32',
            access: 'read'
          },
          {
            name: 'results',
            view: importGraphBuffer(graph, 'results', resultBuffer, 'uint32'),
            type: 'u32',
            access: 'read_write'
          }
        ],
        declarations: RASTER_BLOCK_CODEC_SAMPLE_WGSL,
        body: /* wgsl */ `
let base = operandsOffset + index * 6u;
results[resultsOffset + index] = rasterBlockCodecBlend(
  operands[base], operands[base + 1u], operands[base + 2u], operands[base + 3u],
  operands[base + 4u], operands[base + 5u] != 0u
);`
      })
    );
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    const actual = await readUint32(resultBuffer);
    for (const [index, word] of actual.entries()) {
      expect(
        word,
        `arithmetic case ${index} with operands ${inputs.slice(6 * index, 6 * index + 6)}`
      ).toBe(expected[index]);
    }
  } finally {
    compiled?.destroy();
    inputBuffer.destroy();
    resultBuffer.destroy();
  }
});

it.each([
  {
    name: 'the exact nearest code across a rounded tie',
    grid: {width: 3, height: 2},
    values: Float32Array.of(-469762048, 469762080, 0, 14680079, -14680045, 0),
    refinement: 1,
    check: (words: Uint32Array, decoded: Float32Array) => {
      expect((words[2] >>> 12) & 7).toBe(5);
      expect(decoded[3]).toBe(79691792);
    }
  },
  {
    name: 'the six-level upper trim and displaced maximum',
    grid: {width: 4, height: 1},
    values: Float32Array.of(0, 144, 160, NaN),
    refinement: 2,
    check: (words: Uint32Array, decoded: Float32Array, maximumError: Float32Array) => {
      expect((words[3] >>> 16) & 1).toBe(1);
      expect((words[2] >>> 6) & 7).toBe(6);
      expect((words[2] >>> 9) & 7).toBe(7);
      expect(Array.from(decoded)).toEqual([0, 155, 160, NaN]);
      expect(maximumError[0]).toBe(11);
    }
  }
])('lowers the named operations and preserves $name', async ({grid, values, refinement, check}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const result = await runOperationGraph(device, {
    inputs: {original: {format: 'float32', values}},
    operations: [
      new GPURasterBlockCodecOperation({
        mode: 'encode',
        grid,
        band: {id: 'original', format: 'float32', storage: {kind: 'buffer', values: 'original'}},
        output: {compressed: 'blocks', maximumError: 'error'}
      }),
      new GPURasterBlockCodecOperation({
        mode: 'decode',
        grid,
        compressed: 'blocks',
        output: {values: 'raster', validity: 'validity'}
      })
    ],
    outputs: ['blocks', 'error', 'raster', 'validity']
  });
  const words = result['blocks'] as Uint32Array;
  const decoded = result['raster'] as Float32Array;
  const maximumError = result['error'] as Float32Array;
  const encoded = encodeBlockCodecOracle({...grid, values});
  const expected = decodeBlockCodecOracle(encoded.words, grid.width, grid.height);
  expect(Array.from(words)).toEqual(encoded.words);
  expect(Array.from(new Uint32Array(maximumError.buffer))).toEqual(encoded.maximumErrors);
  expect(Array.from(new Uint32Array(decoded.buffer))).toEqual(expected.rasterBits);
  expect(Array.from(result['validity'])).toEqual(expected.validity);
  expect(words[3] >>> 17).toBe(refinement);
  check(words, decoded, maximumError);
});
