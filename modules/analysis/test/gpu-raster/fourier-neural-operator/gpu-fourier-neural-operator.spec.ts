// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUFourierNeuralOperator,
  packFourierNeuralOperatorSafetensors,
  type FourierNeuralOperatorAffineWeights
} from '../../../src/raster-analysis/fourier-neural-operator/index';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  evaluateFourierNeuralOperator,
  FOURIER_CHECKPOINT_SHAPE,
  makeFourierCheckpoint,
  makeMultichannelFixture,
  makeNyquistFixture,
  makePhaseShiftFixture,
  scalarFourierFixture,
  type FourierTestFixture
} from './fourier-neural-operator-reference';

function withInference(device: Device, fixture: FourierTestFixture) {
  const {shape, weights} = fixture;
  const {width, height} = shape.grid;
  const cellCount = width * height;
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let compiled: CompiledGPUCommandGraph | undefined;
  const destroy = (): void => {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  };
  const upload = (name: string, values: Float32Array) => {
    const padded = new Float32Array(values.length + 2);
    padded.fill(NaN);
    padded.set(values, 1);
    const buffer = createInputBuffer(device, padded);
    buffers.push(buffer);
    const imported = importGraphBuffer(graph, name, buffer, 'float32');
    return {
      buffer,
      view: graph.createDataView(imported.buffer, {
        format: 'float32',
        byteOffset: 4,
        length: values.length
      })
    };
  };
  const uploadAffine = (
    name: string,
    affine: FourierNeuralOperatorAffineWeights<Float32Array>
  ) => ({
    weights: upload(`${name}-weights`, affine.weights).view,
    bias: upload(`${name}-bias`, affine.bias).view
  });
  const allocate = (length: number): Buffer => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return buffer;
  };
  const outputSlice = <Format extends 'float32' | 'uint32'>(
    name: string,
    buffer: Buffer,
    format: Format,
    length: number
  ) => {
    const imported = importGraphBuffer(graph, name, buffer, format);
    return graph.createDataView(imported.buffer, {format, byteOffset: 4, length});
  };
  try {
    const input = upload('input', fixture.input);
    const inputValidity = createInputBuffer(device, new Uint32Array(cellCount).fill(1));
    buffers.push(inputValidity);
    const spectral = weights.layers.map(({spectralWeights}, index) =>
      upload(`spectral-${index}`, spectralWeights)
    );
    const outputLength = cellCount * shape.outputChannelCount;
    const values = allocate(outputLength + 2);
    const sentinels = new Float32Array(outputLength + 2).fill(99);
    values.write(sentinels);
    const validity = allocate(cellCount + 2);
    validity.write(new Uint32Array(cellCount + 2).fill(29));
    const complete = allocate(1);
    const approximation = allocate(1);
    graph.add(
      new GPUFourierNeuralOperator({
        ...shape,
        grid: {
          ...makeGPURasterMetadata({width, height}),
          affine: [2, 0.5, 101, 0.25, -3, 204]
        },
        input: {
          values: input.view,
          validity: importGraphBuffer(graph, 'input-validity', inputValidity, 'uint32')
        },
        weights: {
          lifting: uploadAffine('lift', weights.lifting),
          layers: weights.layers.map(({skip}, index) => ({
            spectralWeights: spectral[index].view,
            skip: uploadAffine(`skip-${index}`, skip)
          })),
          projection: uploadAffine('project', weights.projection)
        },
        output: {
          values: outputSlice('values', values, 'float32', outputLength),
          validity: outputSlice('validity', validity, 'uint32', cellCount),
          status: {
            complete: importGraphBuffer(graph, 'complete', complete, 'uint32'),
            approximation: importGraphBuffer(graph, 'approximation', approximation, 'uint32')
          }
        }
      })
    );
    const commands = graph.compile();
    compiled = commands;
    const run = async (expectedComplete: number): Promise<number[]> => {
      submitGraph(device, commands);
      const [valueRows, validityRows, completeRows, approximationRows] = await Promise.all([
        readFloat32(values),
        readUint32(validity),
        readUint32(complete),
        readUint32(approximation)
      ]);
      expect(completeRows).toEqual([expectedComplete]);
      expect(approximationRows).toEqual([expectedComplete]);
      expect(validityRows).toEqual([29, ...new Array(cellCount).fill(expectedComplete), 29]);
      expect([valueRows[0], valueRows.at(-1)]).toEqual([99, 99]);
      return valueRows.slice(1, -1);
    };
    return {run, input, inputValidity, spectral, destroy};
  } catch (error) {
    destroy();
    throw error;
  }
}

function expectNear(actual: readonly number[], expected: readonly number[]): void {
  expect(actual).toHaveLength(expected.length);
  actual.forEach((value, index) => {
    expect(value).toBeCloseTo(expected[index], 4);
  });
}

it('matches a direct DFT on phase-shifted modes and Nyquist boundary modes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const {fixture, expected} of [makePhaseShiftFixture(), makeNyquistFixture()]) {
    const inference = withInference(device, fixture);
    try {
      const actual = await inference.run(1);
      expectNear(actual, evaluateFourierNeuralOperator(fixture));
      expectNear(actual, expected);
    } finally {
      inference.destroy();
    }
  }
});

it('executes input-major rectangular and nonsymmetric weights decoded from safetensors', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const shape = FOURIER_CHECKPOINT_SHAPE;
  const weights = packFourierNeuralOperatorSafetensors(makeFourierCheckpoint(), shape);
  const inference = withInference(device, {shape, weights, input: Float32Array.of(1, 1, 1, 1)});
  try {
    expectNear(await inference.run(1), [21, 21, 21, 21]);
  } finally {
    inference.destroy();
  }
});

it('publishes finite real DC below the complex product limit and invalidates on overflow', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = scalarFourierFixture(
    2,
    2,
    Float32Array.of(1, 1, 1, 1),
    Float32Array.of(0, 8e37),
    1,
    1
  );
  const inference = withInference(device, fixture);
  try {
    // The forward DC coefficient is 4. The real inverse is zero in both cases.
    expectNear(await inference.run(1), [0, 0, 0, 0]);
    inference.spectral[0].buffer.write(Float32Array.of(1e38), 8);
    expect(await inference.run(0)).toEqual([NaN, NaN, NaN, NaN]);
  } finally {
    inference.destroy();
  }
});

it('matches the multichannel two-layer oracle, replaces weights on replay and rewrites invalid results', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeMultichannelFixture();
  const inference = withInference(device, fixture);
  try {
    const original = await inference.run(1);
    expectNear(original, evaluateFourierNeuralOperator(fixture));

    const spectralWeights = fixture.weights.layers[1].spectralWeights;
    spectralWeights[0] = -1.5;
    inference.spectral[1].buffer.write(spectralWeights, 4);
    const updated = await inference.run(1);
    expectNear(updated, evaluateFourierNeuralOperator(fixture));
    expect(updated.some((value, index) => Math.abs(value - original[index]) > 0.05)).toBe(true);

    inference.inputValidity.write(Uint32Array.of(0), 4 * 7);
    expect((await inference.run(0)).every(Number.isNaN)).toBe(true);
    inference.inputValidity.write(Uint32Array.of(1), 4 * 7);

    // Introduce a nonfinite imaginary weight even though this DC component is real-projected.
    inference.spectral[1].buffer.write(Float32Array.of(Infinity), 8);
    expect((await inference.run(0)).every(Number.isNaN)).toBe(true);
    inference.spectral[1].buffer.write(spectralWeights, 4);

    inference.input.buffer.write(Float32Array.of(NaN), 4);
    expect((await inference.run(0)).every(Number.isNaN)).toBe(true);
    inference.input.buffer.write(fixture.input, 4);
    expectNear(await inference.run(1), updated);
  } finally {
    inference.destroy();
  }
});
