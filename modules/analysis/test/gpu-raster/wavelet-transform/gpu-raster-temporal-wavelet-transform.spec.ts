// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPURasterWaveletTransform} from '../../../src/raster-analysis/wavelet-transform/index';
import {GPURasterTemporalWaveletTransform} from '../../../src/raster-analysis/wavelet-transform/temporal/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  liftMultilevelTemporalWaveletOnCPU,
  liftTemporalWaveletOnCPU
} from './temporal-wavelet-transform-reference';

const GUARD_VALUE = 123456789;
const MAXIMUM_SIGNED_WORD = 2147483647;
const MINIMUM_SIGNED_WORD = -2147483648;
const WORD_BYTE_LENGTH = Int32Array.BYTES_PER_ELEMENT;
const INPUT_PREFIX_WORD_COUNT = 1;
const COEFFICIENT_PREFIX_WORD_COUNT = 3;
const RECONSTRUCTION_PREFIX_WORD_COUNT = 5;

async function readGuardedWords(buffer: Buffer, prefixWordCount: number, length: number) {
  const words = await readUint32(buffer);
  expect(words.slice(0, prefixWordCount)).toEqual(
    Array.from({length: prefixWordCount}, () => GUARD_VALUE)
  );
  expect(words.slice(prefixWordCount + length)).toEqual([GUARD_VALUE]);
  return words.slice(prefixWordCount, prefixWordCount + length);
}

function createFixture(device: Device, width: number, height: number, samples: Int32Array) {
  const graph = new GPUCommandGraph(device);
  const grid: GPURasterMetadata = {
    width,
    height,
    affine: [2, 1, -14, 0.5, -3, 12],
    pixelInterpretation: 'area'
  };
  const length = samples.length;
  const inputWords = new Int32Array(INPUT_PREFIX_WORD_COUNT + length + 1).fill(GUARD_VALUE);
  inputWords.set(samples, INPUT_PREFIX_WORD_COUNT);
  const inputBuffer = createInputBuffer(device, inputWords);
  const buffers: Buffer[] = [inputBuffer];
  let compiled: CompiledGPUCommandGraph | undefined;

  function createValuesView(name: string, buffer: Buffer, prefixWordCount: number) {
    const backing = importGraphBuffer(graph, name, buffer, 'sint32');
    return graph.createDataView(backing.buffer, {
      format: 'sint32',
      byteOffset: prefixWordCount * WORD_BYTE_LENGTH,
      length
    });
  }

  function allocateStatusWord(name: string, prefixWordCount: number) {
    const wordCount = prefixWordCount + 2;
    const buffer = createOutputBuffer(device, wordCount);
    buffers.push(buffer);
    buffer.write(new Uint32Array(wordCount).fill(GUARD_VALUE));
    const backing = importGraphBuffer(graph, name, buffer, 'uint32');
    return {
      view: graph.createDataView(backing.buffer, {
        format: 'uint32',
        length: 1,
        byteOffset: prefixWordCount * WORD_BYTE_LENGTH
      }),
      write: (value: number) =>
        buffer.write(Uint32Array.of(value), prefixWordCount * WORD_BYTE_LENGTH),
      read: async () => (await readGuardedWords(buffer, prefixWordCount, 1))[0]
    };
  }

  function allocateStatus(name: string, prefixWordCount: number) {
    const complete = allocateStatusWord(`${name}-complete`, prefixWordCount);
    const overflow = allocateStatusWord(`${name}-overflow`, prefixWordCount + 1);
    return {
      status: {complete: complete.view, overflow: overflow.view},
      writeStatus: (completeValue: number, overflowValue: number) => {
        complete.write(completeValue);
        overflow.write(overflowValue);
      },
      readStatus: async () => ({complete: await complete.read(), overflow: await overflow.read()})
    };
  }

  function allocateOutput(name: string, prefixWordCount: number) {
    const wordCount = prefixWordCount + length + 1;
    const buffer = createOutputBuffer(device, wordCount);
    buffers.push(buffer);
    buffer.write(new Int32Array(wordCount).fill(GUARD_VALUE));
    const {status, readStatus} = allocateStatus(name, prefixWordCount);
    return {
      output: {values: createValuesView(name, buffer, prefixWordCount), status},
      readStatus,
      readValues: async () =>
        (await readGuardedWords(buffer, prefixWordCount, length)).map(word => word | 0)
    };
  }

  return {
    graph,
    grid,
    input: createValuesView('samples', inputBuffer, INPUT_PREFIX_WORD_COUNT),
    allocateOutput,
    allocateStatus,
    writeInput: (values: Int32Array) =>
      inputBuffer.write(values, INPUT_PREFIX_WORD_COUNT * WORD_BYTE_LENGTH),
    submit: () => {
      compiled ??= graph.compile();
      submitGraph(device, compiled);
    },
    destroy: () => {
      compiled?.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

const CASES = [
  {
    name: 'three packed frames on a 2 by 2 grid',
    width: 2,
    height: 2,
    frameCount: 3,
    samples: Int32Array.of(3, 8, -11, 5, -1, 5, 4, 1, 2, 2, 7, -9)
  },
  {
    name: 'five frames with distinct signed pixels in each row',
    width: 2,
    height: 2,
    frameCount: 5,
    samples: Int32Array.from(
      [
        [3, 8, -11, 5],
        [-1, 5, 4, 1],
        [2, 2, 7, -9],
        [-4, -1, 5, 3],
        [5, -4, -5, 8]
      ].flat()
    )
  },
  {
    name: 'four frames with even endpoint reflection and wide prediction numerators',
    width: 3,
    height: 1,
    frameCount: 4,
    samples: Int32Array.from(
      [-7, -4, -1, 2].flatMap(value => [value, MAXIMUM_SIGNED_WORD, MINIMUM_SIGNED_WORD])
    )
  },
  {
    name: 'one frame with an empty detail band',
    width: 2,
    height: 2,
    frameCount: 1,
    samples: Int32Array.of(MINIMUM_SIGNED_WORD, MAXIMUM_SIGNED_WORD, 91, -137)
  },
  {
    name: 'adjacent detail words whose update numerator exceeds signed range',
    width: 1,
    height: 1,
    frameCount: 5,
    samples: Int32Array.of(0, MINIMUM_SIGNED_WORD, 0, MINIMUM_SIGNED_WORD, 0)
  },
  {
    name: 'multiple workgroups crossing frame pair boundaries',
    width: 17,
    height: 9,
    frameCount: 5,
    samples: Int32Array.from({length: 17 * 9 * 5}, (_, index) => ((index * index * 13) % 107) - 50)
  }
];

it.each(CASES)('matches every coefficient and exactly reconstructs $name', async data => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {width, height, frameCount, samples} = data;
  const fixture = createFixture(device, width, height, samples);
  const {graph, grid, input, allocateOutput} = fixture;
  try {
    const coefficients = allocateOutput('coefficients', COEFFICIENT_PREFIX_WORD_COUNT);
    const reconstruction = allocateOutput('reconstructed', RECONSTRUCTION_PREFIX_WORD_COUNT);
    graph.add(
      new GPURasterTemporalWaveletTransform({
        id: 'decompose-time',
        grid,
        input,
        frameCount,
        direction: 'forward',
        output: coefficients.output
      })
    );
    graph.add(
      new GPURasterTemporalWaveletTransform({
        id: 'reconstruct-time',
        grid,
        input: coefficients.output.values,
        inputStatus: coefficients.output.status,
        frameCount,
        direction: 'inverse',
        output: reconstruction.output
      })
    );
    fixture.submit();

    const expected = liftTemporalWaveletOnCPU(samples, frameCount, 'forward');
    expect(await coefficients.readValues()).toEqual(expected);
    expect(await coefficients.readStatus()).toEqual({complete: 1, overflow: 0});
    expect(await reconstruction.readValues()).toEqual(Array.from(samples));
    expect(await reconstruction.readStatus()).toEqual({complete: 1, overflow: 0});
  } finally {
    fixture.destroy();
  }
});

it('reports temporal prediction and update overflow, propagates input status and clears on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const valid = Int32Array.of(3, -1, 2);
  const fixture = createFixture(device, 1, 1, valid);
  const {graph, grid, input, allocateOutput, allocateStatus} = fixture;
  try {
    const incoming = allocateStatus('input', INPUT_PREFIX_WORD_COUNT);
    const coefficients = allocateOutput('coefficients', COEFFICIENT_PREFIX_WORD_COUNT);
    const reconstruction = allocateOutput('reconstructed', RECONSTRUCTION_PREFIX_WORD_COUNT);
    graph.add(
      new GPURasterTemporalWaveletTransform({
        id: 'decompose-time',
        grid,
        input,
        inputStatus: incoming.status,
        frameCount: 3,
        direction: 'forward',
        output: coefficients.output
      })
    );
    graph.add(
      new GPURasterTemporalWaveletTransform({
        id: 'reconstruct-time',
        grid,
        input: coefficients.output.values,
        inputStatus: coefficients.output.status,
        frameCount: 3,
        direction: 'inverse',
        output: reconstruction.output
      })
    );
    async function checkStatus(complete: number, overflow: number) {
      fixture.submit();
      expect(await coefficients.readStatus()).toEqual({complete, overflow});
      expect(await reconstruction.readStatus()).toEqual({complete, overflow});
    }

    incoming.writeStatus(1, 0);
    await checkStatus(1, 0);
    // The detail is INT32_MIN - 1. Both updates of its wrapped word fit, isolating underflow.
    fixture.writeInput(Int32Array.of(0, MINIMUM_SIGNED_WORD, 2));
    await checkStatus(0, 1);
    // The detail is 2^30 and fits; updating the first even sample overflows by itself.
    fixture.writeInput(Int32Array.of(MAXIMUM_SIGNED_WORD, MAXIMUM_SIGNED_WORD, 0));
    await checkStatus(0, 1);
    // The difference between the odd sample and the prediction exceeds the signed range.
    fixture.writeInput(
      Int32Array.of(MINIMUM_SIGNED_WORD, MAXIMUM_SIGNED_WORD, MINIMUM_SIGNED_WORD)
    );
    await checkStatus(0, 1);

    fixture.writeInput(valid);
    incoming.writeStatus(0, 0);
    await checkStatus(0, 0);
    incoming.writeStatus(1, 1);
    await checkStatus(0, 1);
    incoming.writeStatus(1, 0);
    await checkStatus(1, 0);
    expect(await reconstruction.readValues()).toEqual(Array.from(valid));
  } finally {
    fixture.destroy();
  }
});

it.each([
  {
    operation: 'odd addition',
    coefficients: Int32Array.of(MAXIMUM_SIGNED_WORD, 2),
    expected: [2147483646, -2147483648]
  },
  {
    operation: 'even subtraction',
    coefficients: Int32Array.of(MAXIMUM_SIGNED_WORD, 0, -2),
    expected: [-2147483648, -1073741826, 1]
  }
])('wraps inverse words and flags $operation overflow', async ({coefficients, expected}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, 1, 1, coefficients);
  const {graph, grid, input, allocateOutput} = fixture;
  try {
    const result = allocateOutput('reconstructed', RECONSTRUCTION_PREFIX_WORD_COUNT);
    graph.add(
      new GPURasterTemporalWaveletTransform({
        grid,
        input,
        frameCount: coefficients.length,
        direction: 'inverse',
        output: result.output
      })
    );
    fixture.submit();
    expect(await result.readValues()).toEqual(expected);
    expect(await result.readStatus()).toEqual({complete: 0, overflow: 1});
  } finally {
    fixture.destroy();
  }
});

it('retains forward overflow from the first level when the second level fits', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // The first detail is INT32_MIN - 1 and wraps to INT32_MAX. The resulting low prefix
  // [1073741824, 536870914] produces detail -536870910 and low word 805306369, both in range.
  const fixture = createFixture(device, 1, 1, Int32Array.of(0, MINIMUM_SIGNED_WORD, 2, 2));
  const {graph, grid, input, allocateOutput} = fixture;
  try {
    const result = allocateOutput('early-overflow', COEFFICIENT_PREFIX_WORD_COUNT);
    graph.add(
      new GPURasterTemporalWaveletTransform({
        grid,
        input,
        frameCount: 4,
        levelCount: 2,
        direction: 'forward',
        output: result.output
      })
    );
    fixture.submit();
    expect(await result.readStatus()).toEqual({complete: 0, overflow: 1});
  } finally {
    fixture.destroy();
  }
});

it('preserves the existing spatial atlas words when the temporal contributor consumes them', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, 2, 2, Int32Array.of(0, -2, 1, 0));
  const {graph, grid, input, allocateOutput} = fixture;
  try {
    const spatial = allocateOutput('spatial', COEFFICIENT_PREFIX_WORD_COUNT);
    const temporal = allocateOutput('temporal', RECONSTRUCTION_PREFIX_WORD_COUNT);
    const spatialBand: GPURasterBufferBand<'sint32'> = {
      id: 'samples',
      format: 'sint32',
      storage: {kind: 'buffer', values: input}
    };
    graph.add(
      new GPURasterWaveletTransform({
        grid,
        input: spatialBand,
        direction: 'forward',
        levelCount: 1,
        output: spatial.output
      })
    );
    graph.add(
      new GPURasterTemporalWaveletTransform({
        grid,
        input: spatial.output.values,
        inputStatus: spatial.output.status,
        frameCount: 1,
        direction: 'forward',
        output: temporal.output
      })
    );
    fixture.submit();
    // Column-first spatial lifting yields this atlas; row-first lifting changes its HL word.
    expect(await spatial.readValues()).toEqual([0, -2, 2, 1]);
    expect(await spatial.readStatus()).toEqual({complete: 1, overflow: 0});
    expect(await temporal.readValues()).toEqual([0, -2, 2, 1]);
    expect(await temporal.readStatus()).toEqual({complete: 1, overflow: 0});
  } finally {
    fixture.destroy();
  }
});

it.each([
  {
    name: 'four frames at one cell',
    width: 1,
    height: 1,
    frameCount: 4,
    levelCount: 2,
    samples: Int32Array.of(3, -2, 4, 0)
  },
  {...CASES[1], levelCount: 2},
  {...CASES[1], levelCount: 3},
  {...CASES[3], levelCount: 1},
  {
    name: 'seven frames across multiple workgroups with an even inner extent',
    width: 17,
    height: 9,
    frameCount: 7,
    levelCount: 3,
    samples: Int32Array.from({length: 17 * 9 * 7}, (_, index) => ((index * index * 13) % 107) - 50)
  }
])('matches every band and reconstructs $name at depth $levelCount', async data => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {width, height, frameCount, levelCount, samples} = data;
  const fixture = createFixture(device, width, height, samples);
  const {graph, grid, input, allocateOutput} = fixture;
  try {
    const coefficients = allocateOutput('multilevel-coefficients', COEFFICIENT_PREFIX_WORD_COUNT);
    const reconstruction = allocateOutput(
      'multilevel-reconstruction',
      RECONSTRUCTION_PREFIX_WORD_COUNT
    );
    graph.add(
      new GPURasterTemporalWaveletTransform({
        id: 'decompose-time',
        grid,
        input,
        frameCount,
        levelCount,
        direction: 'forward',
        output: coefficients.output
      })
    );
    graph.add(
      new GPURasterTemporalWaveletTransform({
        id: 'reconstruct-time',
        grid,
        input: coefficients.output.values,
        inputStatus: coefficients.output.status,
        frameCount,
        levelCount,
        direction: 'inverse',
        output: reconstruction.output
      })
    );
    fixture.submit();

    const expectedBands = liftMultilevelTemporalWaveletOnCPU(
      samples,
      frameCount,
      levelCount,
      'forward'
    );
    expect(await coefficients.readValues()).toEqual(expectedBands);
    expect(await coefficients.readStatus()).toEqual({complete: 1, overflow: 0});
    const expectedSamples = liftMultilevelTemporalWaveletOnCPU(
      expectedBands,
      frameCount,
      levelCount,
      'inverse'
    );
    expect(await reconstruction.readValues()).toEqual(expectedSamples);
    expect(expectedSamples).toEqual(Array.from(samples));
    expect(await reconstruction.readStatus()).toEqual({complete: 1, overflow: 0});
  } finally {
    fixture.destroy();
  }
});

it.each([
  {
    direction: 'forward',
    // Both outer details are zero. The inner prediction subtracts INT32_MIN from INT32_MAX.
    overflowing: Int32Array.of(MINIMUM_SIGNED_WORD, -1, MAXIMUM_SIGNED_WORD, MAXIMUM_SIGNED_WORD),
    valid: Int32Array.of(3, -2, 4, 0)
  },
  {
    direction: 'inverse',
    // The deepest even sample is INT32_MAX - 1. Adding detail 2 to it overflows.
    overflowing: Int32Array.of(MAXIMUM_SIGNED_WORD, 2, 0, 0),
    valid: Int32Array.of(2, 1, -5, -4)
  }
] as const)('reports inner $direction overflow and clears status on replay', async data => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {direction, overflowing, valid} = data;
  const fixture = createFixture(device, 1, 1, overflowing);
  const {graph, grid, input, allocateOutput} = fixture;
  try {
    const singleLevel = allocateOutput('single-level', COEFFICIENT_PREFIX_WORD_COUNT);
    const multilevel = allocateOutput('two-level', RECONSTRUCTION_PREFIX_WORD_COUNT);
    const settings = {grid, input, direction, frameCount: 4};
    graph.add(
      new GPURasterTemporalWaveletTransform({
        ...settings,
        id: 'single-time-level',
        output: singleLevel.output
      })
    );
    graph.add(
      new GPURasterTemporalWaveletTransform({
        ...settings,
        id: 'two-time-levels',
        levelCount: 2,
        output: multilevel.output
      })
    );
    fixture.submit();
    expect(await singleLevel.readValues()).toEqual(
      liftTemporalWaveletOnCPU(overflowing, 4, direction)
    );
    expect(await singleLevel.readStatus()).toEqual({complete: 1, overflow: 0});
    expect(await multilevel.readStatus()).toEqual({complete: 0, overflow: 1});

    fixture.writeInput(valid);
    fixture.submit();
    expect(await multilevel.readValues()).toEqual(
      liftMultilevelTemporalWaveletOnCPU(valid, 4, 2, direction)
    );
    expect(await multilevel.readStatus()).toEqual({complete: 1, overflow: 0});
  } finally {
    fixture.destroy();
  }
});
