// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it, type MockInstance, vi} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUGraphSignalFilterParameterValues,
  GPUGraphSignalFilter,
  type GPUGraphSignalFilterBandParameters
} from '../../../src/gpu-network/graph-signal-filter/index';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  evaluateGraphSignalSpectrally,
  getLoopedPairSignal,
  getWeightedPathSignal,
  type GraphSignalFixture
} from './graph-signal-filter-oracle';

const PADDING_WORD_COUNT = 2;
const PADDING_BYTE_LENGTH = PADDING_WORD_COUNT * Float32Array.BYTES_PER_ELEMENT;

function createFilterGraph(
  device: Device,
  fixture: GraphSignalFixture,
  settings: readonly GPUGraphSignalFilterBandParameters[],
  polynomialDegree: number,
  maximumIterations: number,
  tolerance = 1e-5
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let ownedParameters: GPUParameterBuffer<'float32'> | undefined;
  const bind = <Format extends 'float32' | 'uint32'>(
    format: Format,
    length: number,
    values?: Float32Array | Uint32Array
  ): {buffer: Buffer; view: GraphDataView<Format>} => {
    const buffer = createOutputBuffer(device, length + 2 * PADDING_WORD_COUNT);
    buffers.push(buffer);
    buffer.write(Uint32Array.of(999, 888));
    buffer.write(Uint32Array.of(777, 666), (length + PADDING_WORD_COUNT) * 4);
    if (values?.length) buffer.write(values, PADDING_BYTE_LENGTH);
    const handle = importGraphBuffer(graph, `port-${buffers.length}`, buffer, format).buffer;
    return {
      buffer,
      view: graph.createDataView(handle, {format, length, byteOffset: PADDING_BYTE_LENGTH})
    };
  };
  const destroyPorts = (): void => {
    try {
      ownedParameters?.destroy();
    } finally {
      for (const buffer of buffers) buffer.destroy();
    }
  };
  try {
    const offsets = bind('uint32', fixture.offsets.length, fixture.offsets);
    const neighbors = bind('uint32', fixture.neighbors.length, fixture.neighbors);
    const weights = bind('float32', fixture.weights.length, fixture.weights);
    const signal = bind('float32', fixture.signal.length, fixture.signal);
    const certificate = bind('uint32', 1, Uint32Array.of(1));
    const valueCount = fixture.signal.length * settings.length;
    const filtered = bind('float32', valueCount);
    const validity = bind('uint32', valueCount);
    const bound = bind('float32', 1);
    const status = {
      complete: bind('uint32', 1),
      approximation: bind('uint32', 1),
      invalidCount: bind('uint32', 1),
      converged: bind('uint32', 1),
      iterationCount: bind('uint32', 1),
      iterationLimitReached: bind('uint32', 1),
      inputIncomplete: bind('uint32', 1)
    };
    const parameterValues = getGPUGraphSignalFilterParameterValues(settings, tolerance);
    const parameters = new GPUParameterBuffer(device, {
      id: 'filter-parameters',
      format: 'float32',
      length: parameterValues.length,
      values: parameterValues
    });
    ownedParameters = parameters;
    const contributor = new GPUGraphSignalFilter({
      topology: {
        offsets: offsets.view,
        neighbors: neighbors.view,
        weights: weights.view,
        status: {complete: certificate.view}
      },
      signal: signal.view,
      filters: settings.map(({kind}, index) => ({kind, name: `band-${index}`})),
      parameters: parameters.importToGraph(graph),
      maximumIterations,
      polynomialDegree,
      output: {
        filtered: filtered.view,
        validity: validity.view,
        lambdaUpperBound: bound.view,
        status: {
          complete: status.complete.view,
          approximation: status.approximation.view,
          invalidCount: status.invalidCount.view,
          converged: status.converged.view,
          iterationCount: status.iterationCount.view,
          iterationLimitReached: status.iterationLimitReached.view,
          inputIncomplete: status.inputIncomplete.view
        }
      }
    });
    graph.add(contributor);
    const compiled = graph.compile();
    return {
      offsets: offsets.buffer,
      weights: weights.buffer,
      signal: signal.buffer,
      certificate: certificate.buffer,
      parameters,
      filtered: filtered.buffer,
      async run() {
        submitGraph(device, compiled);
        const [
          values,
          valid,
          upper,
          complete,
          approximation,
          invalidCount,
          converged,
          iterationCount,
          iterationLimitReached,
          inputIncomplete
        ] = await Promise.all([
          readFloat32(filtered.buffer),
          readUint32(validity.buffer),
          readFloat32(bound.buffer),
          ...Object.values(status).map(port => readUint32(port.buffer))
        ]);
        return {
          filtered: values.slice(PADDING_WORD_COUNT, PADDING_WORD_COUNT + valueCount),
          validity: valid.slice(PADDING_WORD_COUNT, PADDING_WORD_COUNT + valueCount),
          bound: upper[PADDING_WORD_COUNT],
          complete: complete[PADDING_WORD_COUNT],
          approximation: approximation[PADDING_WORD_COUNT],
          invalidCount: invalidCount[PADDING_WORD_COUNT],
          converged: converged[PADDING_WORD_COUNT],
          iterationCount: iterationCount[PADDING_WORD_COUNT],
          iterationLimitReached: iterationLimitReached[PADDING_WORD_COUNT],
          inputIncomplete: inputIncomplete[PADDING_WORD_COUNT]
        };
      },
      destroy() {
        try {
          compiled.destroy();
        } finally {
          destroyPorts();
        }
      }
    };
  } catch (error) {
    destroyPorts();
    throw error;
  }
}

function expectFilterValues(actual: number[], expected: ArrayLike<number>, tolerance: number) {
  expect(actual.length).toBe(expected.length);
  for (const [index, value] of actual.entries()) {
    expect(Number.isFinite(value)).toBe(true);
    expect(Math.abs(value - expected[index])).toBeLessThanOrEqual(tolerance);
  }
}

it('releases both ports when a partial setup fails on the second port write', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const ports: {buffer: Buffer; dispose: MockInstance<() => void>}[] = [];
  const createBuffer = device.createBuffer.bind(device);
  let restoreWrite: (() => void) | undefined;
  const allocation = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    const buffer = createBuffer(props);
    ports.push({buffer, dispose: vi.spyOn(buffer, 'destroy')});
    if (ports.length === 2) {
      const write = vi.spyOn(buffer, 'write').mockImplementationOnce(() => {
        throw new Error('injected port write failure');
      });
      restoreWrite = () => write.mockRestore();
    }
    return buffer;
  });
  try {
    expect(() =>
      createFilterGraph(device, getLoopedPairSignal(), [{kind: 'heat', scale: 1}], 1, 0)
    ).toThrow('injected port write failure');
    expect(ports).toHaveLength(2);
    for (const {dispose} of ports) expect(dispose).toHaveBeenCalledTimes(1);
  } finally {
    allocation.mockRestore();
    restoreWrite?.();
    for (const {buffer, dispose} of ports) {
      if (dispose.mock.calls.length === 0) buffer.destroy();
      dispose.mockRestore();
    }
  }
});

it('matches dense filtering of a weighted path and replays parameters and invalid data', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = getWeightedPathSignal();
  const settings = [
    {kind: 'heat', scale: 0.6},
    {kind: 'bandPass', scale: 0.25, longScale: 1.5},
    {kind: 'wavelet', scale: 0.75},
    {kind: 'wavelet', scale: 2.5}
  ] as const;
  const harness = createFilterGraph(device, fixture, settings, 48, 1);
  try {
    const initial = await harness.run();
    const exact = evaluateGraphSignalSpectrally(fixture, settings);
    expectFilterValues(initial.filtered, exact.filtered, 0.003);
    expect(initial.validity).toEqual(Array(16).fill(1));
    expect(initial.bound).toBeGreaterThanOrEqual(2);
    expect(initial.bound).toBeLessThan(2.01);
    expect(initial).toMatchObject({
      complete: 1,
      approximation: 1,
      invalidCount: 0,
      iterationCount: 1,
      converged: 0,
      iterationLimitReached: 1,
      inputIncomplete: 0
    });
    // An isolated nonzero signal is preserved by heat and rejected by all band-pass responses.
    expect(initial.filtered[3]).toBe(7);
    expect([initial.filtered[7], initial.filtered[11], initial.filtered[15]]).toEqual([0, 0, 0]);
    const changed = [{kind: 'heat', scale: 1.25}, settings[1], settings[3], settings[2]] as const;
    harness.parameters.write(getGPUGraphSignalFilterParameterValues(changed, 1e-5));
    const replay = await harness.run();
    expectFilterValues(
      replay.filtered,
      evaluateGraphSignalSpectrally(fixture, changed).filtered,
      0.003
    );
    expect(Math.abs(replay.filtered[0] - initial.filtered[0])).toBeGreaterThan(0.05);

    harness.weights.write(Float32Array.of(2, 5, 3, 3), PADDING_BYTE_LENGTH);
    const asymmetric = await harness.run();
    expect(asymmetric.filtered.every(Number.isNaN)).toBe(true);
    expect(asymmetric.validity).toEqual(Array(16).fill(0));
    expect(asymmetric.bound).toBeNaN();
    expect(asymmetric).toMatchObject({
      complete: 0,
      approximation: 0,
      invalidCount: 2,
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 0,
      inputIncomplete: 0
    });
    harness.weights.write(fixture.weights, PADDING_BYTE_LENGTH);
    harness.offsets.write(Uint32Array.of(0, 1, 8, 4, 4), PADDING_BYTE_LENGTH);
    const invalidSpan = await harness.run();
    expect(invalidSpan.invalidCount).toBeGreaterThan(0);
    expect(invalidSpan.filtered.every(Number.isNaN)).toBe(true);
    harness.offsets.write(fixture.offsets, PADDING_BYTE_LENGTH);

    harness.signal.write(Float32Array.of(NaN), PADDING_BYTE_LENGTH);
    const missingSignal = await harness.run();
    expect(missingSignal).toMatchObject({complete: 0, invalidCount: 1, iterationCount: 0});
    expect(missingSignal.filtered.every(Number.isNaN)).toBe(true);
    harness.signal.write(fixture.signal, PADDING_BYTE_LENGTH);

    harness.certificate.write(Uint32Array.of(0), PADDING_BYTE_LENGTH);
    const incomplete = await harness.run();
    expect(incomplete).toMatchObject({complete: 0, invalidCount: 0, inputIncomplete: 1});
    expect(incomplete.filtered.every(Number.isNaN)).toBe(true);
    harness.certificate.write(Uint32Array.of(1), PADDING_BYTE_LENGTH);
    harness.parameters.write(Float32Array.of(-1), 2 * 2 + 1);
    const invalidParameters = await harness.run();
    expect(invalidParameters).toMatchObject({complete: 0, invalidCount: 0, iterationCount: 0});
    expect(invalidParameters.filtered.every(Number.isNaN)).toBe(true);
    harness.parameters.write(getGPUGraphSignalFilterParameterValues(settings, 1e-5));
    harness.parameters.write(Float32Array.of(settings[1].scale), 4);
    const invalidBandPass = await harness.run();
    expect(invalidBandPass).toMatchObject({complete: 0, invalidCount: 0, iterationCount: 0});
    expect(invalidBandPass.filtered.every(Number.isNaN)).toBe(true);
    harness.parameters.write(getGPUGraphSignalFilterParameterValues(settings, 1e-5));
    const recovered = await harness.run();
    expectFilterValues(recovered.filtered, exact.filtered, 0.003);
    expect(recovered).toMatchObject({
      complete: 1,
      invalidCount: 0,
      inputIncomplete: 0,
      iterationCount: 1
    });
    const words = await readUint32(harness.filtered);
    expect(words.slice(0, PADDING_WORD_COUNT)).toEqual([999, 888]);
    expect(words.slice(-PADDING_WORD_COUNT)).toEqual([777, 666]);
  } finally {
    harness.destroy();
  }
});

it('tightens the safe interval on a looped pair and gates work after convergence', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = getLoopedPairSignal();
  const settings = [
    {kind: 'heat', scale: 1},
    {kind: 'wavelet', scale: 4}
  ] as const;
  const harness = createFilterGraph(device, fixture, settings, 16, 48);
  try {
    const result = await harness.run();
    expect(result.bound).toBeGreaterThanOrEqual(3 / 8);
    expect(result.bound).toBeLessThan(0.376);
    expect(result.iterationCount).toBeGreaterThan(1);
    expect(result.iterationCount).toBeLessThan(48);
    expect(result).toMatchObject({converged: 1, iterationLimitReached: 0, complete: 1});
    const expected = evaluateGraphSignalSpectrally(fixture, settings).filtered;
    expectFilterValues(result.filtered, expected, 0.003);
    // The replay converges before slots armed on the previous encode. Those slots must be reset.
    const regularWeights = Float32Array.of(3, 1, 1, 3);
    harness.weights.write(regularWeights, PADDING_BYTE_LENGTH);
    const replay = await harness.run();
    expect(replay).toMatchObject({converged: 1, iterationCount: 1, iterationLimitReached: 0});
    const replayExpected = evaluateGraphSignalSpectrally(
      {...fixture, weights: regularWeights},
      settings
    );
    expectFilterValues(replay.filtered, replayExpected.filtered, 0.003);
  } finally {
    harness.destroy();
  }
});

it('keeps a degree-one wavelet response below half an ULP of its input signal', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = getLoopedPairSignal();
  fixture.weights.set([3, 1, 1, 3]);
  fixture.signal.set([1_048_576, 1_048_576.125]);
  const harness = createFilterGraph(device, fixture, [{kind: 'wavelet', scale: 0.25}], 1, 0);
  try {
    const result = await harness.run();
    // Lf = [-1/32, 1/32]. The transfer is 0.25 lambda throughout the fallback interval.
    expectFilterValues(result.filtered, [-1 / 128, 1 / 128], 0.00003);
    expect(result).toMatchObject({validity: [1, 1], complete: 1, iterationLimitReached: 1});
  } finally {
    harness.destroy();
  }
});

it('distinguishes tiny heat scales at an initially zero vertex', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = getLoopedPairSignal();
  fixture.weights.set([4095, 1, 1, 4095]);
  fixture.signal.set([0, 1_048_576]);
  const settings = [
    {kind: 'heat', scale: 2 ** -16},
    {kind: 'heat', scale: 2 ** -15}
  ] as const;
  const harness = createFilterGraph(device, fixture, settings, 1, 1);
  try {
    const result = await harness.run();
    // Equal degrees give eigenvalues 0 and 1/2048. Vertex 0 receives half the loss of
    // the alternating mode: 2^19 * -expm1(-scale / 2048).
    const expected = settings.map(({scale}) => -(2 ** 19) * Math.expm1(-scale / 2048));
    expectFilterValues([result.filtered[0], result.filtered[2]], expected, 0.00003);
    expect(result).toMatchObject({validity: [1, 1, 1, 1], complete: 1, iterationCount: 1});
  } finally {
    harness.destroy();
  }
});

it('keeps the maximum quotient in row 256 through both gated reduction levels', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const offsets = new Uint32Array(258);
  offsets.set([0, 2, 4], 255);
  const fixture = {
    offsets,
    neighbors: Uint32Array.of(255, 256, 255, 256),
    weights: Float32Array.of(7, 1, 1, 3),
    signal: new Float32Array(257)
  };
  const harness = createFilterGraph(device, fixture, [{kind: 'heat', scale: 1}], 0, 1);
  try {
    const result = await harness.run();
    // Rows 255 and 256 have degree 8 and 4. Both see 1/sqrt(32) off diagonal,
    // so the unique maximum for the all-ones seed is 1/4 + 1/sqrt(32) at row 256.
    const maximumQuotient = 1 / 4 + 1 / Math.sqrt(32);
    expect(result.bound).toBeGreaterThan(maximumQuotient);
    expect(result.bound).toBeCloseTo(maximumQuotient * (1 + 2 ** -10), 6);
    expect(result).toMatchObject({
      complete: 1,
      converged: 0,
      iterationCount: 1,
      iterationLimitReached: 1
    });
  } finally {
    harness.destroy();
  }
});

it('uses the safe fallback at zero power budget across a packed SpMV block boundary', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // One edge crosses the first 4096-row SpMV block. All other vertices are isolates.
  const vertexCount = 4097;
  const offsets = new Uint32Array(vertexCount + 1).fill(1);
  offsets[0] = 0;
  offsets[vertexCount] = 2;
  const signal = new Float32Array(vertexCount).fill(7);
  signal[0] = 1;
  signal[vertexCount - 1] = -2;
  const fixture = {
    offsets,
    neighbors: Uint32Array.of(vertexCount - 1, 0),
    weights: Float32Array.of(1, 1),
    signal
  };
  const pair = {
    offsets: Uint32Array.of(0, 1, 2),
    neighbors: Uint32Array.of(1, 0),
    weights: fixture.weights,
    signal: Float32Array.of(1, -2)
  };
  const settings = [{kind: 'heat', scale: 1}] as const;
  const harness = createFilterGraph(device, fixture, settings, 12, 0);
  try {
    const result = await harness.run();
    expect(result.bound).toBeGreaterThanOrEqual(2);
    expect(result).toMatchObject({
      complete: 1,
      iterationCount: 0,
      iterationLimitReached: 1,
      converged: 0
    });
    expectFilterValues(
      [result.filtered[0], result.filtered[vertexCount - 1]],
      evaluateGraphSignalSpectrally(pair, settings).filtered,
      0.0001
    );
    expect(result.filtered.slice(1, -1).every(value => value === 7)).toBe(true);
    expect(result.validity.every(value => value === 1)).toBe(true);
  } finally {
    harness.destroy();
  }
});

it('filters a non-bipartite graph through the cooperative CSR strategy', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const vertexCount = 18;
  const degree = vertexCount - 1;
  const offsets = Uint32Array.from({length: vertexCount + 1}, (_, row) => row * degree);
  const neighbors = Uint32Array.from({length: vertexCount * degree}, (_, edge) => {
    const row = Math.floor(edge / degree);
    const column = edge % degree;
    return column < row ? column : column + 1;
  });
  const weights = new Float32Array(neighbors.length).fill(1);
  const signal = new Float32Array(vertexCount);
  signal[0] = 1;
  const fixture = {offsets, neighbors, weights, signal};
  const settings = [{kind: 'heat', scale: 1}] as const;
  const harness = createFilterGraph(device, fixture, settings, 12, 4);
  try {
    const result = await harness.run();
    const eigenvalue = vertexCount / degree;
    const mean = 1 / vertexCount;
    // K_18 has one DC mode; all other modes share the eigenvalue 18/17.
    const exact = Float64Array.from(signal, value => mean + Math.exp(-eigenvalue) * (value - mean));
    expectFilterValues(result.filtered, exact, 0.0001);
    expectFilterValues(
      result.filtered,
      evaluateGraphSignalSpectrally(fixture, settings).filtered,
      0.0001
    );
    expect(result.bound).toBeGreaterThanOrEqual(eigenvalue);
    expect(result).toMatchObject({complete: 1, iterationCount: 1, converged: 1});
  } finally {
    harness.destroy();
  }
});

it.each([false, true])('publishes exact zero-spectrum responses (self loop: %s)', async loop => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = {
    offsets: Uint32Array.of(0, Number(loop), Number(loop)),
    neighbors: loop ? Uint32Array.of(0) : new Uint32Array(),
    weights: loop ? Float32Array.of(2) : new Float32Array(),
    signal: Float32Array.of(-5, 3)
  };
  const settings = [
    {kind: 'heat', scale: 1},
    {kind: 'wavelet', scale: 4}
  ] as const;
  const harness = createFilterGraph(device, fixture, settings, 4, 2);
  try {
    const result = await harness.run();
    expect(result).toMatchObject({
      bound: 0,
      complete: 1,
      approximation: 0,
      converged: 1,
      iterationCount: Number(loop),
      iterationLimitReached: 0,
      validity: [1, 1, 1, 1],
      filtered: [-5, 3, 0, 0]
    });
  } finally {
    harness.destroy();
  }
});
