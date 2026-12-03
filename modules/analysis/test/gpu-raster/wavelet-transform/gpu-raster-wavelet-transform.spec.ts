// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPURasterWaveletTransform,
  type GPURasterWaveletTransformOutput
} from '../../../src/raster-analysis/wavelet-transform/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {decomposeRasterOnCPU, reconstructRasterOnCPU} from './wavelet-transform-reference';

const GUARD_VALUE = 123456789;
const MAXIMUM_SIGNED_WORD = 2147483647;
const MINIMUM_SIGNED_WORD = -2147483648;

function createFixture(device: Device, width: number, height: number, samples: Int32Array) {
  const grid: GPURasterMetadata = {
    width,
    height,
    affine: [2, 1, -14, 0.5, -3, 12],
    pixelInterpretation: 'area'
  };
  const graph = new GPUCommandGraph(device);
  const inputBuffer = createInputBuffer(
    device,
    Int32Array.of(GUARD_VALUE, ...samples, GUARD_VALUE)
  );
  const buffers: Buffer[] = [inputBuffer];
  const inputBacking = importGraphBuffer(graph, 'samples', inputBuffer, 'sint32');
  const input: GPURasterBufferBand<'sint32'> = {
    id: 'samples',
    format: 'sint32',
    storage: {
      kind: 'buffer',
      values: graph.createDataView(inputBacking.buffer, {
        format: 'sint32',
        byteOffset: Int32Array.BYTES_PER_ELEMENT,
        length: samples.length
      })
    }
  };
  let compiled: CompiledGPUCommandGraph | undefined;

  function allocateStatus(name: string) {
    const complete = createOutputBuffer(device, 1);
    const overflow = createOutputBuffer(device, 1);
    buffers.push(complete, overflow);
    return {
      status: {
        complete: importGraphBuffer(graph, `${name}-complete`, complete, 'uint32', 1),
        overflow: importGraphBuffer(graph, `${name}-overflow`, overflow, 'uint32', 1)
      },
      setStatus: (completeValue: number, overflowValue: number) => {
        complete.write(Uint32Array.of(completeValue));
        overflow.write(Uint32Array.of(overflowValue));
      },
      readStatus: async () => ({
        complete: (await readUint32(complete, 1))[0],
        overflow: (await readUint32(overflow, 1))[0]
      })
    };
  }

  function allocateOutput(name: string, length: number) {
    const outputBuffer = createOutputBuffer(device, length + 2);
    buffers.push(outputBuffer);
    outputBuffer.write(new Int32Array(length + 2).fill(GUARD_VALUE));
    const backing = importGraphBuffer(graph, `${name}-values`, outputBuffer, 'sint32');
    const {status, readStatus} = allocateStatus(name);
    const output: GPURasterWaveletTransformOutput = {
      values: graph.createDataView(backing.buffer, {
        format: 'sint32',
        byteOffset: Int32Array.BYTES_PER_ELEMENT,
        length
      }),
      status
    };
    return {
      output,
      readStatus,
      readValues: async () => {
        const words = (await readUint32(outputBuffer)).map(word => word | 0);
        expect(words[0]).toBe(GUARD_VALUE);
        expect(words[length + 1]).toBe(GUARD_VALUE);
        return words.slice(1, length + 1);
      }
    };
  }

  return {
    graph,
    grid,
    input,
    allocateOutput,
    allocateStatus,
    writeInput: (values: Int32Array) => inputBuffer.write(values, Int32Array.BYTES_PER_ELEMENT),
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
    name: 'odd rectangle spanning workgroups',
    width: 37,
    height: 19,
    levelCount: 4,
    samples: Int32Array.from(
      {length: 37 * 19},
      (_, index) => ((index * index * 13 + index * 17) % 107) - 50
    )
  },
  {
    name: 'even axis-order fixture',
    width: 2,
    height: 2,
    levelCount: 1,
    samples: Int32Array.of(0, -2, 1, 0)
  },
  {
    name: 'even-length linear ramp',
    width: 6,
    height: 1,
    levelCount: 1,
    samples: Int32Array.of(-7, -4, -1, 2, 5, 8)
  },
  {
    name: 'odd singleton-width signed column',
    width: 1,
    height: 5,
    levelCount: 3,
    samples: Int32Array.of(3, -1, 2, -4, 5)
  },
  {
    name: 'zero-level singleton',
    width: 1,
    height: 1,
    levelCount: 0,
    samples: Int32Array.of(MINIMUM_SIGNED_WORD)
  },
  {
    name: 'wide positive predict numerators',
    width: 3,
    height: 3,
    levelCount: 2,
    samples: new Int32Array(9).fill(MAXIMUM_SIGNED_WORD)
  },
  {
    name: 'wide negative predict numerators',
    width: 3,
    height: 3,
    levelCount: 2,
    samples: new Int32Array(9).fill(MINIMUM_SIGNED_WORD)
  },
  {
    name: 'wide negative update numerators',
    width: 5,
    height: 1,
    levelCount: 1,
    samples: Int32Array.of(0, MINIMUM_SIGNED_WORD, 0, MINIMUM_SIGNED_WORD, 0)
  }
];

it.each(CASES)('matches coefficients and every reconstruction for $name', async data => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {width, height, levelCount, samples} = data;
  const fixture = createFixture(device, width, height, samples);
  const {graph, grid, input, allocateOutput} = fixture;
  try {
    const atlas = allocateOutput('atlas', width * height);
    graph.add(
      new GPURasterWaveletTransform({
        id: 'decompose',
        grid,
        input,
        direction: 'forward',
        levelCount,
        output: atlas.output
      })
    );
    const reconstructions = Array.from({length: levelCount + 1}, (_, reconstructionLevel) => {
      const outputWidth = Math.ceil(width / 2 ** reconstructionLevel);
      const outputHeight = Math.ceil(height / 2 ** reconstructionLevel);
      const reconstruction = allocateOutput(
        `raster-${reconstructionLevel}`,
        outputWidth * outputHeight
      );
      graph.add(
        new GPURasterWaveletTransform({
          id: `reconstruct-${reconstructionLevel}`,
          grid,
          input: {...input, storage: {kind: 'buffer', values: atlas.output.values}},
          inputStatus: atlas.output.status,
          direction: 'inverse',
          levelCount,
          reconstructionLevel,
          output: reconstruction.output
        })
      );
      return reconstruction;
    });
    fixture.submit();
    const expectedAtlas = decomposeRasterOnCPU(samples, width, height, levelCount);
    expect(await atlas.readValues()).toEqual(expectedAtlas);
    expect(await atlas.readStatus()).toEqual({complete: 1, overflow: 0});
    for (const [level, reconstruction] of reconstructions.entries()) {
      const expected =
        level === 0
          ? Array.from(samples)
          : reconstructRasterOnCPU(expectedAtlas, width, height, levelCount, level);
      expect(await reconstruction.readValues(), `level ${level}`).toEqual(expected);
      expect(await reconstruction.readStatus(), `level ${level}`).toEqual({
        complete: 1,
        overflow: 0
      });
    }
  } finally {
    fixture.destroy();
  }
});

it('propagates overflow and zero completeness through a copy-only level, and resets on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const valid = Int32Array.of(3, -1, 2);
  const fixture = createFixture(device, 3, 1, valid);
  const {graph, grid, input, allocateOutput, allocateStatus} = fixture;
  try {
    const incoming = allocateStatus('incoming');
    const atlas = allocateOutput('atlas', 3);
    graph.add(
      new GPURasterWaveletTransform({
        id: 'decompose',
        grid,
        input,
        inputStatus: incoming.status,
        direction: 'forward',
        levelCount: 1,
        output: atlas.output
      })
    );
    const approximation = allocateOutput('approximation', 2);
    graph.add(
      new GPURasterWaveletTransform({
        id: 'extract',
        grid,
        input: {...input, storage: {kind: 'buffer', values: atlas.output.values}},
        inputStatus: atlas.output.status,
        levelCount: 1,
        direction: 'inverse',
        reconstructionLevel: 1,
        output: approximation.output
      })
    );
    const checkStatus = async (complete: number, overflow: number) => {
      expect(await atlas.readStatus()).toEqual({complete, overflow});
      expect(await approximation.readStatus()).toEqual({complete, overflow});
    };

    incoming.setStatus(1, 0);
    fixture.submit();
    await checkStatus(1, 0);
    expect(await approximation.readValues()).toEqual([2, 1]);

    // The detail (2^30) fits, but the positive update on INT_MAX does not.
    fixture.writeInput(Int32Array.of(MAXIMUM_SIGNED_WORD, MAXIMUM_SIGNED_WORD, 0));
    fixture.submit();
    await checkStatus(0, 1);

    // Here the prediction difference itself exceeds INT_MAX.
    fixture.writeInput(
      Int32Array.of(MINIMUM_SIGNED_WORD, MAXIMUM_SIGNED_WORD, MINIMUM_SIGNED_WORD)
    );
    fixture.submit();
    await checkStatus(0, 1);

    fixture.writeInput(valid);
    incoming.setStatus(0, 0);
    fixture.submit();
    await checkStatus(0, 0);

    incoming.setStatus(1, 0);
    fixture.submit();
    await checkStatus(1, 0);
    expect(await approximation.readValues()).toEqual([2, 1]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {operation: 'odd addition', atlas: Int32Array.of(MAXIMUM_SIGNED_WORD, 2)},
  {operation: 'even subtraction', atlas: Int32Array.of(MAXIMUM_SIGNED_WORD, 0, -2)}
])('reports inverse overflow from $operation alone', async ({atlas}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, atlas.length, 1, atlas);
  const {graph, grid, input, allocateOutput} = fixture;
  try {
    const raster = allocateOutput('inverse', atlas.length);
    graph.add(
      new GPURasterWaveletTransform({
        grid,
        input,
        direction: 'inverse',
        levelCount: 1,
        output: raster.output
      })
    );
    fixture.submit();
    expect(await raster.readStatus()).toEqual({complete: 0, overflow: 1});
  } finally {
    fixture.destroy();
  }
});
