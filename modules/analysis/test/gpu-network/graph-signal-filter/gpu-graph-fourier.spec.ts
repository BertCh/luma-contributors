// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUGraphCoarsening} from '../../../src/gpu-network/graph-coarsening/index';
import {GPUGraphFourier} from '../../../src/gpu-network/graph-signal-filter/graph-fourier/index';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {createCoarseningOutput} from '../graph-coarsening/graph-coarsening-fixture';
import {createOptimizationHarness} from '../network-optimization/optimization-test-harness';
import {
  getCycleFourierFixture,
  getWeightedPathFourierFixture,
  projectGraphSignal,
  reconstructGraphSignal
} from './graph-fourier-oracle';

const PADDING_WORD_COUNT = 2;
const PADDING_BYTE_LENGTH = PADDING_WORD_COUNT * Uint32Array.BYTES_PER_ELEMENT;
const GUARD_WORDS = [888, 999];
const SHARED_STATUS_BYTE_OFFSET = 256;

function createFourierGraph(
  device: Device,
  signalValues: Float32Array,
  basisValues: Float32Array,
  inputComplete?: number,
  shareValidityAndInvalidCount = false
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const modeCount = basisValues.length / signalValues.length;
  const createPort = <Format extends 'float32' | 'uint32'>(
    format: Format,
    length: number,
    values?: Float32Array | Uint32Array,
    extraWords = 0
  ): {view: GraphDataView<Format>; buffer: Buffer} => {
    const buffer = createOutputBuffer(device, length + 2 * PADDING_WORD_COUNT + extraWords);
    buffers.push(buffer);
    const guards =
      format === 'float32' ? Float32Array.from(GUARD_WORDS) : Uint32Array.from(GUARD_WORDS);
    buffer.write(guards);
    buffer.write(guards, PADDING_BYTE_LENGTH + length * Uint32Array.BYTES_PER_ELEMENT);
    if (values) buffer.write(values, PADDING_BYTE_LENGTH);
    const handle = importGraphBuffer(graph, `port-${buffers.length}`, buffer, format).buffer;
    return {
      buffer,
      view: graph.createDataView(handle, {format, length, byteOffset: PADDING_BYTE_LENGTH})
    };
  };
  const getPortValues = (view: GraphDataView, words: number[]) => {
    const first = view.byteOffset / Uint32Array.BYTES_PER_ELEMENT;
    const end = first + view.length;
    expect(words.slice(first - PADDING_WORD_COUNT, first)).toEqual(GUARD_WORDS);
    expect(words.slice(end, end + PADDING_WORD_COUNT)).toEqual(GUARD_WORDS);
    return words.slice(first, end);
  };
  const destroyBuffers = () => buffers.forEach(buffer => buffer.destroy());
  try {
    const signal = createPort('float32', signalValues.length, signalValues);
    const vectors = createPort('float32', basisValues.length, basisValues);
    const certificate =
      inputComplete === undefined
        ? undefined
        : createPort('uint32', 1, Uint32Array.of(inputComplete));
    const coefficients = createPort('float32', modeCount);
    const basisNormSquared = createPort('float32', modeCount);
    const validity = createPort(
      'uint32',
      modeCount,
      undefined,
      shareValidityAndInvalidCount ? SHARED_STATUS_BYTE_OFFSET / Uint32Array.BYTES_PER_ELEMENT : 0
    );
    const complete = createPort('uint32', 1);
    const invalidCount = shareValidityAndInvalidCount
      ? {
          buffer: validity.buffer,
          view: graph.createDataView(validity.view.buffer, {
            format: 'uint32',
            length: 1,
            byteOffset: SHARED_STATUS_BYTE_OFFSET + PADDING_BYTE_LENGTH
          })
        }
      : createPort('uint32', 1);
    if (shareValidityAndInvalidCount) {
      validity.buffer.write(
        Uint32Array.of(...GUARD_WORDS, 77, ...GUARD_WORDS),
        SHARED_STATUS_BYTE_OFFSET
      );
    }
    const inputIncomplete = createPort('uint32', 1, Uint32Array.of(77));
    graph.add(
      new GPUGraphFourier({
        signal: signal.view,
        basis: {
          vectors: vectors.view,
          status: certificate ? {complete: certificate.view} : undefined
        },
        output: {
          coefficients: coefficients.view,
          basisNormSquared: basisNormSquared.view,
          validity: validity.view,
          status: {
            complete: complete.view,
            invalidCount: invalidCount.view,
            inputIncomplete: inputIncomplete.view
          }
        }
      })
    );
    const compiled = graph.compile();
    return {
      signal: signal.buffer,
      basis: vectors.buffer,
      certificate: certificate?.buffer,
      async run() {
        submitGraph(device, compiled);
        const validityRead = readUint32(validity.buffer);
        const [values, norms, valid, completed, invalid, incomplete] = await Promise.all([
          readFloat32(coefficients.buffer),
          readFloat32(basisNormSquared.buffer),
          validityRead,
          readUint32(complete.buffer),
          shareValidityAndInvalidCount ? validityRead : readUint32(invalidCount.buffer),
          readUint32(inputIncomplete.buffer)
        ]);
        return {
          coefficients: getPortValues(coefficients.view, values),
          basisNormSquared: getPortValues(basisNormSquared.view, norms),
          validity: getPortValues(validity.view, valid),
          complete: getPortValues(complete.view, completed)[0],
          invalidCount: getPortValues(invalidCount.view, invalid)[0],
          inputIncomplete: getPortValues(inputIncomplete.view, incomplete)[0]
        };
      },
      destroy() {
        try {
          compiled.destroy();
        } finally {
          destroyBuffers();
        }
      }
    };
  } catch (error) {
    destroyBuffers();
    throw error;
  }
}

/** Absolute tolerance for the small, signed float32 reductions and CPU reconstruction. */
const PROJECTION_TOLERANCE = 2e-6;

function expectValues(actual: ArrayLike<number>, expected: ArrayLike<number>): void {
  expect(actual.length).toBe(expected.length);
  for (let index = 0; index < expected.length; index++) {
    if (Number.isNaN(expected[index])) {
      expect(actual[index]).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index])).toBe(true);
      expect(Math.abs(actual[index] - expected[index])).toBeLessThanOrEqual(PROJECTION_TOLERANCE);
    }
  }
}

type GPUResult = Awaited<ReturnType<ReturnType<typeof createFourierGraph>['run']>>;

function expectProjection(gpu: GPUResult, reference: ReturnType<typeof projectGraphSignal>): void {
  expectValues(gpu.coefficients, reference.coefficients);
  expectValues(gpu.basisNormSquared, reference.basisNormSquared);
  expect(gpu.validity).toEqual(Array.from(reference.validity));
  expect(gpu.complete).toBe(reference.complete);
  expect(gpu.invalidCount).toBe(reference.invalidCount);
  expect(gpu.inputIncomplete).toBe(reference.inputIncomplete);
}

it('projects and reconstructs a normalized weighted path with an isolated vertex', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {signal, basis} = getWeightedPathFourierFixture();
  const graph = createFourierGraph(device, signal, basis);
  try {
    const result = await graph.run();
    expectProjection(result, projectGraphSignal(signal, basis));
    expect(result.coefficients[1]).toBe(7);
    expectValues(reconstructGraphSignal(4, basis, result.coefficients), signal);
  } finally {
    graph.destroy();
  }
});

it('uses the requested basis coordinates within a repeated cycle eigenspace', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const original = getCycleFourierFixture(false);
  const rotated = getCycleFourierFixture(true);
  const graph = createFourierGraph(device, original.signal, original.basis, 1);
  try {
    const first = await graph.run();
    expectProjection(first, projectGraphSignal(original.signal, original.basis, 1));
    graph.basis.write(rotated.basis, PADDING_BYTE_LENGTH);
    const second = await graph.run();
    expectProjection(second, projectGraphSignal(rotated.signal, rotated.basis, 1));
    expect(second.coefficients).toEqual([3, -2, -4, 1]);
    expect(first.coefficients[1] ** 2 + first.coefficients[2] ** 2).toBeCloseTo(20, 5);
    expect(second.coefficients[1] ** 2 + second.coefficients[2] ** 2).toBe(20);
    expectValues(reconstructGraphSignal(4, original.basis, first.coefficients), original.signal);
    expectValues(reconstructGraphSignal(4, rotated.basis, second.coefficients), rotated.signal);
  } finally {
    graph.destroy();
  }
});

it('preserves mode strides and reduces the last vertex of a 257-vertex graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // An edgeless graph has zero Laplacian, so these two orthonormal modes belong to it.
  const vertexCount = 257;
  const signal = new Float32Array(vertexCount).fill(13);
  signal[0] = 2;
  signal[vertexCount - 1] = 8;
  const basis = new Float32Array(2 * vertexCount);
  basis[0] = Math.SQRT1_2;
  basis[vertexCount - 1] = -Math.SQRT1_2;
  basis[vertexCount] = Math.SQRT1_2;
  basis[2 * vertexCount - 1] = Math.SQRT1_2;
  const graph = createFourierGraph(device, signal, basis);
  try {
    const result = await graph.run();
    expectProjection(result, projectGraphSignal(signal, basis));
    expectValues(result.coefficients, [-6 * Math.SQRT1_2, 10 * Math.SQRT1_2]);
    const projected = new Float32Array(vertexCount);
    projected[0] = 2;
    projected[vertexCount - 1] = 8;
    expectValues(reconstructGraphSignal(vertexCount, basis, result.coefficients), projected);
  } finally {
    graph.destroy();
  }
});

it('rewrites per-mode and scalar status across invalid inputs and recovery', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const signal = Float32Array.of(7, -9, 4, 0);
  const basis = Float32Array.of(0.99999, 0, 0, 0, 0, 1, 0, 0);
  const graph = createFourierGraph(device, signal, basis, 1);
  try {
    expectProjection(await graph.run(), projectGraphSignal(signal, basis, 1));
    for (const badEntry of [0.9999, NaN, Infinity]) {
      const invalidBasis = basis.slice();
      invalidBasis[5] = badEntry;
      graph.basis.write(invalidBasis, PADDING_BYTE_LENGTH);
      const result = await graph.run();
      expectProjection(result, projectGraphSignal(signal, invalidBasis, 1));
      expect(result.validity).toEqual([1, 0]);
    }
    const invalidFirstMode = basis.slice();
    invalidFirstMode[0] = 0;
    graph.basis.write(invalidFirstMode, PADDING_BYTE_LENGTH);
    const invalidFirstResult = await graph.run();
    expectProjection(invalidFirstResult, projectGraphSignal(signal, invalidFirstMode, 1));
    expect(invalidFirstResult).toMatchObject({validity: [0, 1], complete: 0});
    graph.basis.write(basis, PADDING_BYTE_LENGTH);
    // Both modes have zero entries at the two bad vertices. Both coefficients still fail.
    const invalidSignal = Float32Array.of(7, -9, NaN, 2 ** 61);
    graph.signal.write(invalidSignal, PADDING_BYTE_LENGTH);
    expectProjection(await graph.run(), projectGraphSignal(invalidSignal, basis, 1));
    graph.signal.write(signal, PADDING_BYTE_LENGTH);
    for (const inputComplete of [0, 2, 1]) {
      graph.certificate!.write(Uint32Array.of(inputComplete), PADDING_BYTE_LENGTH);
      expectProjection(await graph.run(), projectGraphSignal(signal, basis, inputComplete));
    }
  } finally {
    graph.destroy();
  }
});

it('consumes the complete word from a coarsening status record across replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createOptimizationHarness(device);
  const nodeCount = 2;
  const slotCapacity = 2;
  const target = harness.input('uint32', Uint32Array.of(nodeCount));
  const coarseningOutput = createCoarseningOutput(harness.output, nodeCount, slotCapacity, 0);
  const coarsening = new GPUGraphCoarsening({
    topology: {
      offsets: harness.input('uint32', Uint32Array.of(0, 1, 2)),
      neighbors: harness.input('uint32', Uint32Array.of(1, 0)),
      weights: harness.input('float32', Float32Array.of(1, 1))
    },
    targetNodeCount: target,
    maximumIterations: 0,
    output: coarseningOutput
  });
  const modeCount = 2;
  const output = {
    coefficients: harness.output('float32', modeCount),
    basisNormSquared: harness.output('float32', modeCount),
    validity: harness.output('uint32', modeCount),
    status: {
      complete: harness.output('uint32', 1),
      invalidCount: harness.output('uint32', 1),
      inputIncomplete: harness.output('uint32', 1)
    }
  };
  const unit = Math.SQRT1_2;
  const fourier = new GPUGraphFourier({
    signal: harness.input('float32', Float32Array.of(3, 4)),
    basis: {
      vectors: harness.input('float32', Float32Array.of(unit, unit, unit, -unit)),
      status: coarseningOutput.status
    },
    output
  });
  const read = await harness.run(
    {
      getCommandNodes: graph => [
        ...coarsening.getCommandNodes(graph),
        ...fourier.getCommandNodes(graph)
      ]
    },
    first => {
      expect(first(coarseningOutput.status.complete)).toEqual([1]);
      expect(first(output.status.complete)).toEqual([1]);
      expect(first(output.status.inputIncomplete)).toEqual([0]);
      expect(first(output.validity)).toEqual([1, 1]);
      expectValues(first(output.coefficients), [7 * unit, -unit]);
      // The same source graph cannot reach one node with a zero contraction budget.
      harness.rewrite(target, Uint32Array.of(1));
    }
  );
  expect(read(coarseningOutput.status.complete)).toEqual([0]);
  expect(read(output.status.complete)).toEqual([0]);
  expect(read(output.status.inputIncomplete)).toEqual([1]);
  expect(read(output.status.invalidCount)).toEqual([0]);
  expect(read(output.validity)).toEqual([0, 0]);
  expectValues(read(output.coefficients), [NaN, NaN]);
  expectValues(read(output.basisNormSquared), [1, 1]);
});

it('writes validity and invalidCount through one physical buffer', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const nativeDevice = device.handle as GPUDevice;
  const signal = Float32Array.of(3, 4);
  const basis = Float32Array.of(1, 0, 0, 1);
  nativeDevice.pushErrorScope('validation');
  try {
    const graph = createFourierGraph(device, signal, basis, undefined, true);
    try {
      const first = await graph.run();
      expectProjection(first, projectGraphSignal(signal, basis));
      expect(first.inputIncomplete).toBe(0);
      const invalidSignal = Float32Array.of(3, Infinity);
      graph.signal.write(invalidSignal, PADDING_BYTE_LENGTH);
      expectProjection(await graph.run(), projectGraphSignal(invalidSignal, basis));
    } finally {
      graph.destroy();
    }
  } finally {
    try {
      await nativeDevice.queue.onSubmittedWorkDone();
    } finally {
      const error = await nativeDevice.popErrorScope();
      expect(error?.message, 'WebGPU validation').toBeUndefined();
    }
  }
});

it('applies the norm cutoff to the float32 reduction', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const signal = Float32Array.of(1, 2);
  const inside = Float32Array.of(1, 0.00999);
  const graph = createFourierGraph(device, signal, inside);
  try {
    const accepted = await graph.run();
    expect(accepted).toMatchObject({
      validity: [1],
      complete: 1,
      invalidCount: 0,
      inputIncomplete: 0
    });
    expectValues(accepted.coefficients, [1.01998]);
    // The squared norm of [1, 0.01] rounds to 839 ULPs above one. The first 838 ULPs pass.
    graph.basis.write(Float32Array.of(1, 0.01), PADDING_BYTE_LENGTH);
    const rejected = await graph.run();
    expect(rejected).toMatchObject({
      validity: [0],
      complete: 0,
      invalidCount: 0,
      inputIncomplete: 0
    });
    expect(rejected.coefficients[0]).toBeNaN();
    expect(rejected.basisNormSquared[0]).toBeNaN();
  } finally {
    graph.destroy();
  }
});
