// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUFiniteSizeLyapunovExponentParameterValues as packParameters,
  GPU_FINITE_SIZE_LYAPUNOV_PARAMETER_LENGTH,
  GPU_FINITE_SIZE_LYAPUNOV_STATUS as STATUS,
  GPUFiniteSizeLyapunovExponent,
  type GPUFiniteSizeLyapunovExponentSettings
} from '../../../src/gpu-spatial-analysis/finite-size-lyapunov';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeFiniteSizeLyapunovExponentReference,
  createDoubleGyreFixture,
  makeVelocityGrid
} from './finite-size-lyapunov-reference';
import {createFSLEReviewCases} from './finite-size-lyapunov-review-cases';

const SETTINGS: GPUFiniteSizeLyapunovExponentSettings = {
  fieldPlacement: {origin: [-4, 4], cellSize: [0.25, -0.25]},
  initialSeparation: 0.5,
  separationRatio: 2,
  timeBudget: 1.25
};

type ReferenceInput = Parameters<typeof computeFiniteSizeLyapunovExponentReference>[0];

/** Each case replays one compiled graph with new float32 parameter contents. */
async function compareReplays(
  device: Device,
  input: Omit<ReferenceInput, 'parameters'>,
  frames: readonly Float32Array[],
  tolerance: number,
  explicitStatus?: number
): Promise<number[][]> {
  const graph = new GPUCommandGraph(device, {id: 'fsle-test'});
  const buffers: Buffer[] = [];
  const track = (buffer: Buffer): Buffer => {
    buffers.push(buffer);
    return buffer;
  };
  const inputView = (id: string, data: Float32Array): GraphDataView<'float32x2'> =>
    importGraphBuffer(
      graph,
      id,
      track(createInputBuffer(device, data)),
      'float32x2',
      data.length / 2
    );
  const parameters = new GPUParameterBuffer(device, {
    id: 'parameters',
    format: 'float32',
    length: GPU_FINITE_SIZE_LYAPUNOV_PARAMETER_LENGTH
  });
  try {
    const {field, endField, seeds, maximumSteps} = input;
    const importValidity = (name: string, values: Uint32Array) =>
      importGraphBuffer(
        graph,
        name,
        track(createInputBuffer(device, values)),
        'uint32',
        values.length
      );
    const rowCount = seeds.length / 2;
    const exponents = track(createOutputBuffer(device, rowCount));
    const statuses = track(createOutputBuffer(device, rowCount));
    graph.add(
      new GPUFiniteSizeLyapunovExponent({
        fieldWidth: field.width,
        fieldHeight: field.height,
        maximumSteps,
        seeds: inputView('seeds', seeds),
        velocitiesStart: inputView('velocities-start', field.velocities),
        velocitiesEnd: endField && inputView('velocities-end', endField.velocities),
        validityStart: field.validity && importValidity('validity-start', field.validity),
        validityEnd: endField?.validity && importValidity('validity-end', endField.validity),
        parameters: parameters.importToGraph(graph),
        output: {
          fsle: importGraphBuffer(graph, 'exponents', exponents, 'float32', rowCount),
          status: importGraphBuffer(graph, 'statuses', statuses, 'uint32', rowCount)
        }
      })
    );
    const compiled = graph.compile();
    try {
      const results: number[][] = [];
      for (const frame of frames) {
        parameters.write(frame);
        submitGraph(device, compiled);
        const expected = computeFiniteSizeLyapunovExponentReference({...input, parameters: frame});
        const expectedStatuses =
          explicitStatus === undefined ? [...expected.status] : [explicitStatus];
        expect(await readUint32(statuses)).toEqual(expectedStatuses);
        const actual = await readFloat32(exponents);
        for (let seed = 0; seed < actual.length; seed++) {
          if (expectedStatuses[seed] === STATUS.reached) {
            expect(Number.isFinite(actual[seed]), `seed ${seed}`).toBe(true);
            expect(Math.abs(actual[seed] - expected.fsle[seed]), `seed ${seed}`).toBeLessThan(
              tolerance
            );
          } else {
            expect(actual[seed], `seed ${seed}`).toBeNaN();
          }
        }
        results.push(actual);
      }
      return results;
    } finally {
      compiled.destroy();
    }
  } finally {
    parameters.destroy();
    for (const buffer of buffers) {
      buffer.destroy();
    }
  }
}

it('matches the saddle reference and rewrites all result rows on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const parameters = packParameters(SETTINGS);
  const rate = 0.8;
  const field = makeVelocityGrid(32, 32, parameters, (x, y) => [rate * x, -rate * y]);
  const zeroBudget = packParameters({...SETTINGS, timeBudget: 0});
  const invalid = parameters.slice();
  invalid[5] = 1;
  const seeds = Float32Array.of(0, 0, 0, 0.75, -2.75, 0, 4, 0, Number.NaN, 0);

  const [first, ...replayed] = await compareReplays(
    device,
    {field, seeds, maximumSteps: 64},
    [parameters, zeroBudget, invalid, parameters],
    2e-4
  );
  expect(Math.abs(first[0] - rate)).toBeLessThan(2e-4);
  expect(Math.abs(first[1] - rate)).toBeLessThan(2e-4);
  expect(replayed[2]).toEqual(first);
});

it('finds the first crossing in a step that would otherwise leave the field', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const parameters = packParameters(SETTINGS);
  const field = makeVelocityGrid(32, 32, parameters, (x, y) => [x, -y]);
  const [[crossing, exit]] = await compareReplays(
    device,
    {field, seeds: Float32Array.of(1.25, 0, 2, 0), maximumSteps: 1},
    [parameters],
    5e-4
  );
  const closedForm = Math.log(2) / (Math.sqrt(3) - 1);
  expect(Math.abs(crossing - closedForm)).toBeLessThan(5e-4);
  expect(exit).toBeNaN();
});

it('interpolates two snapshots at midpoint time and watches vertically separating neighbours', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const parameters = packParameters({...SETTINGS, timeBudget: 2, snapshotDuration: 2});
  const field = makeVelocityGrid(32, 32, parameters, (x, y) => [-0.1 * x, 0.1 * y]);
  const endField = makeVelocityGrid(32, 32, parameters, (x, y) => [-1.3 * x, 1.3 * y]);
  const missingDuration = packParameters({...SETTINGS, timeBudget: 2});
  const [[result]] = await compareReplays(
    device,
    {field, endField, seeds: Float32Array.of(0, 0), maximumSteps: 128},
    [parameters, missingDuration],
    2e-4
  );
  // The vertical separation is delta0 * exp(0.1 * t + 0.3 * t²).
  const passageTime = (Math.sqrt(0.01 + 1.2 * Math.log(2)) - 0.1) / 0.6;
  expect(Math.abs(result - Math.log(2) / passageTime)).toBeLessThan(2e-4);
});

it('rejects missing velocities touched only by a neighbour', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const parameters = packParameters({
    ...SETTINGS,
    fieldPlacement: {origin: [0, 0], cellSize: [1, 1]},
    initialSeparation: 1
  });
  const field = makeVelocityGrid(8, 8, parameters, () => [0.125, 0]);
  field.velocities[(2 * field.width + 1) * 2] = Number.NaN;
  await compareReplays(
    device,
    {field, seeds: Float32Array.of(2.5, 2.5, 5, 5), maximumSteps: 8},
    [parameters],
    1e-5
  );
});

it('preserves the double-gyre ridge with a north-up grid', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const parameters = packParameters({
    fieldPlacement: {origin: [0, 1], cellSize: [1 / 48, -1 / 48]},
    initialSeparation: 0.015625,
    separationRatio: 1.25,
    timeBudget: 1.75
  });
  const [[west, ridge, east]] = await compareReplays(
    device,
    createDoubleGyreFixture(),
    [parameters],
    3e-4
  );
  expect(ridge).toBeGreaterThan(Math.max(west, east) + 0.15);
  expect(Math.abs(west - east)).toBeLessThan(3e-4);
});

it('includes exact endpoint crossings and censors the same seed under a shorter budget', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const parameters = packParameters({...SETTINGS, timeBudget: 0.5, separationRatio: 1.625});
  const shorter = packParameters({...SETTINGS, timeBudget: 0.5 - 1 / 1024, separationRatio: 1.625});
  const field = makeVelocityGrid(32, 32, parameters, (x, y) => [x, -y]);
  const [[exact], [censored]] = await compareReplays(
    device,
    {field, seeds: Float32Array.of(0, 0), maximumSteps: 1},
    [parameters, shorter],
    2e-4
  );
  expect(Math.abs(exact - 2 * Math.log(1.625))).toBeLessThan(2e-4);
  expect(censored).toBeNaN();
});

it('reports a float32 collapse of the initial cluster', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const coordinate = 2 ** 26;
  const parameters = packParameters({
    ...SETTINGS,
    fieldPlacement: {origin: [coordinate - 64, -64], cellSize: [64, 64]}
  });
  const field = makeVelocityGrid(2, 2, parameters, () => [0, 0]);
  const input = {field, seeds: Float32Array.of(coordinate, 0), maximumSteps: 4};
  const oracle = computeFiniteSizeLyapunovExponentReference({...input, parameters});
  expect(oracle.status[0]).toBe(STATUS.numericalFailure);
  await compareReplays(device, input, [parameters], 1e-5);
});

it.each(createFSLEReviewCases())('$name (WebGPU)', async ({
  input,
  expectedStatus,
  expectedExponent
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {parameters, ...fixture} = input;
  const tolerance = (expectedExponent ?? 1) * 3e-5;
  const [[exponent]] = await compareReplays(
    device,
    fixture,
    [parameters],
    tolerance,
    expectedStatus
  );
  if (expectedExponent === undefined) {
    expect(exponent).toBeNaN();
  } else {
    expect(Math.abs(exponent / expectedExponent - 1)).toBeLessThan(3e-5);
  }
});

it('reports numericalFailure when a swept footprint cannot be certified within the search budget', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const parameters = packParameters({
    ...SETTINGS,
    fieldPlacement: {origin: [0, 0], cellSize: [1, 1]},
    initialSeparation: 0.125,
    timeBudget: 1
  });
  const field = makeVelocityGrid(4096, 1, parameters, () => [3000, 0]);
  const [[exponent]] = await compareReplays(
    device,
    {field, seeds: Float32Array.of(1, 0.5), maximumSteps: 1},
    [parameters],
    1e-5,
    STATUS.numericalFailure
  );
  expect(exponent).toBeNaN();
});
