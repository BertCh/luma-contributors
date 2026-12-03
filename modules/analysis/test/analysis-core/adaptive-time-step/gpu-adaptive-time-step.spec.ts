// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getGPUAdaptiveTimeStepParameterValues,
  GPU_ADAPTIVE_TIME_STEP_PARAMETER_LENGTH,
  GPUAdaptiveTimeStep,
  type GPUAdaptiveTimeStepSettings
} from '../../../src/analysis-core/adaptive-time-step/index';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeAdaptiveTimeSteps,
  replayAcceptedTimeSteps,
  type AdaptiveTimeStepOracleInput
} from './adaptive-time-step-oracle';

const SETTINGS = {cellCrossingRate: 1, maximumTimeStep: 1, errorTolerance: 0.125};
const SCHEDULE = {maximumSteps: 2, maximumIterations: 6, maximumRetries: 1};

type Schedule = Pick<
  AdaptiveTimeStepOracleInput,
  'maximumSteps' | 'maximumIterations' | 'maximumRetries'
>;

type TestResult = {
  values: number[];
  acceptedTimeSteps: number[];
  status: Record<string, number>;
};

async function getDevice(): Promise<Device> {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  return device;
}

async function withSimulation(
  device: Device,
  cellCount: number,
  schedule: Schedule,
  exercise: (
    run: (
      values: readonly number[],
      settings: GPUAdaptiveTimeStepSettings | Float32Array
    ) => Promise<TestResult>
  ) => Promise<void>
): Promise<void> {
  const graph = new GPUCommandGraph(device, {id: 'adaptive-time-step-test'});
  const resources: {destroy: () => void}[] = [];
  function allocate<Format extends 'float32' | 'uint32'>(
    id: string,
    format: Format,
    length: number
  ) {
    const buffer = createOutputBuffer(device, length);
    resources.push(buffer);
    return {buffer, view: importGraphBuffer(graph, id, buffer, format, length)};
  }
  try {
    const initialValues = allocate('initial', 'float32', cellCount);
    const values = allocate('values', 'float32', cellCount);
    const acceptedTimeSteps = allocate('durations', 'float32', schedule.maximumSteps);
    const status = {
      stepCount: allocate('steps', 'uint32', 1),
      rejectionCount: allocate('rejections', 'uint32', 1),
      iterationCount: allocate('attempts', 'uint32', 1),
      converged: allocate('converged', 'uint32', 1),
      iterationLimitReached: allocate('attempt-limit', 'uint32', 1),
      retryLimitReached: allocate('retry-limit', 'uint32', 1),
      validity: allocate('validity', 'uint32', 1),
      approximation: allocate('approximation', 'uint32', 1)
    };
    const parameters = new GPUParameterBuffer(device, {
      id: 'parameters',
      format: 'float32',
      length: GPU_ADAPTIVE_TIME_STEP_PARAMETER_LENGTH
    });
    resources.push(parameters);
    graph.add(
      new GPUAdaptiveTimeStep({
        ...schedule,
        initialValues: initialValues.view,
        parameters: parameters.importToGraph(graph),
        output: {
          values: values.view,
          acceptedTimeSteps: acceptedTimeSteps.view,
          status: {
            stepCount: status.stepCount.view,
            rejectionCount: status.rejectionCount.view,
            iterationCount: status.iterationCount.view,
            converged: status.converged.view,
            iterationLimitReached: status.iterationLimitReached.view,
            retryLimitReached: status.retryLimitReached.view,
            validity: status.validity.view,
            approximation: status.approximation.view
          }
        }
      })
    );
    const compiled = graph.compile();
    resources.push(compiled);
    await exercise(async (input, settings) => {
      expect(input).toHaveLength(cellCount);
      initialValues.buffer.write(Float32Array.from(input));
      parameters.write(
        settings instanceof Float32Array
          ? settings
          : getGPUAdaptiveTimeStepParameterValues(settings)
      );
      submitGraph(device, compiled);
      return {
        values: await readFloat32(values.buffer),
        acceptedTimeSteps: await readFloat32(acceptedTimeSteps.buffer),
        status: Object.fromEntries(
          await Promise.all(
            Object.entries(status).map(
              async ([name, port]) => [name, (await readUint32(port.buffer))[0]] as const
            )
          )
        )
      };
    });
  } finally {
    for (const resource of resources.reverse()) resource.destroy();
  }
}

function expectFiniteArray(actual: readonly number[], expected: readonly number[]): void {
  expect(actual).toHaveLength(expected.length);
  expected.forEach((value, index) => {
    expect(Number.isFinite(actual[index]), `row ${index}`).toBe(true);
    expect(Math.abs(actual[index] - value), `row ${index}`).toBeLessThanOrEqual(2e-7);
  });
}

function compareToOracle(actual: TestResult, input: AdaptiveTimeStepOracleInput): void {
  const expected = computeAdaptiveTimeSteps(input);
  expect(actual.status).toEqual(expected.status);
  expectFiniteArray(actual.values, expected.values);
  expectFiniteArray(actual.acceptedTimeSteps, expected.acceptedTimeSteps);
  const accepted = actual.acceptedTimeSteps.slice(0, expected.status.stepCount);
  expectFiniteArray(
    actual.values,
    replayAcceptedTimeSteps(input.values, input.cellCrossingRate, accepted)
  );
}

it('rolls back and halves twice in one submission and publishes only accepted durations', async () => {
  const device = await getDevice();
  const values = [1, 0, 0, 0];
  await withSimulation(device, 4, SCHEDULE, async run => {
    const actual = await run(values, SETTINGS);
    compareToOracle(actual, {...SETTINGS, ...SCHEDULE, values});
    expect(actual.status).toMatchObject({stepCount: 2, rejectionCount: 2, iterationCount: 4});
    expect(actual.acceptedTimeSteps).toEqual([0.5, 0.5]);
    expect(actual.values).toEqual([82 / 256, 108 / 256, 54 / 256, 12 / 256]);
    expect(actual.values.reduce((sum, value) => sum + value, 0)).toBe(1);
  });
});

it('reduces the tail workgroup and wraps both upwind neighbors across the periodic seam', async () => {
  const device = await getDevice();
  const values = Array<number>(257).fill(0);
  values[255] = 1;
  const settings = {...SETTINGS, errorTolerance: 3 / 8};
  const schedule = {...SCHEDULE, maximumSteps: 1, maximumIterations: 3};
  await withSimulation(device, 257, schedule, async run => {
    const actual = await run(values, settings);
    compareToOracle(actual, {...settings, ...schedule, values});
    // At C=1, only index 256 exceeds the tolerance. Losing that lane accepts the wrong duration.
    expect(actual.status).toMatchObject({stepCount: 1, rejectionCount: 1, converged: 1});
    expect(actual.acceptedTimeSteps).toEqual([0.5]);
    expect([actual.values[255], actual.values[256], actual.values[0]]).toEqual([
      9 / 16,
      6 / 16,
      1 / 16
    ]);
  });
});

it('restores the accepted prefix when the final attempt is rejected and supports an empty schedule', async () => {
  const device = await getDevice();
  const values = [1, 0, 0, 0];
  const partial = {...SCHEDULE, maximumIterations: 3};
  await withSimulation(device, 4, partial, async run => {
    const actual = await run(values, SETTINGS);
    compareToOracle(actual, {...SETTINGS, ...partial, values});
    expect(actual.values).toEqual([9 / 16, 6 / 16, 1 / 16, 0]);
    expect(actual.acceptedTimeSteps).toEqual([0.5, 0]);
    expect(actual.status).toMatchObject({iterationLimitReached: 1, retryLimitReached: 0});
  });
  const empty = {...SCHEDULE, maximumIterations: 0};
  await withSimulation(device, 4, empty, async run => {
    const actual = await run(values, SETTINGS);
    compareToOracle(actual, {...SETTINGS, ...empty, values});
    expect(actual.status).toMatchObject({iterationCount: 0, iterationLimitReached: 1});
  });
});

it('replays with changed controls, clears prior status and restores the original float32 words', async () => {
  const device = await getDevice();
  const values = [1, -0, 0, 0];
  const schedule = {...SCHEDULE, maximumRetries: 0};
  await withSimulation(device, 4, schedule, async run => {
    const reverse = {
      cellCrossingRate: -2,
      maximumTimeStep: 8,
      courantFactor: 0.5,
      errorTolerance: 1
    };
    const reverseResult = await run(values, reverse);
    compareToOracle(reverseResult, {...reverse, ...schedule, values});
    expectFiniteArray(reverseResult.acceptedTimeSteps, [0.25, 0.25]);
    expectFiniteArray(reverseResult.values, [82 / 256, 12 / 256, 54 / 256, 108 / 256]);

    const rejected = await run(values, SETTINGS);
    compareToOracle(rejected, {...SETTINGS, ...schedule, values});
    expect(rejected.values).toEqual(values);
    expect(rejected.acceptedTimeSteps).toEqual([0, 0]);
    expect(rejected.status).toMatchObject({
      retryLimitReached: 1,
      rejectionCount: 1,
      iterationCount: 1
    });

    const invalid = await run(values, new Float32Array([1, 1, 1, NaN]));
    compareToOracle(invalid, {...SETTINGS, errorTolerance: NaN, ...schedule, values});
    expect(invalid.status).toMatchObject({validity: 0, retryLimitReached: 0, iterationCount: 0});

    const missingValues = [1, 0, NaN, 0];
    const missing = await run(missingValues, SETTINGS);
    expect(missing.values).toEqual(missingValues);
    expect(missing.acceptedTimeSteps).toEqual([0, 0]);
    expect(missing.status).toEqual(
      computeAdaptiveTimeSteps({...SETTINGS, ...schedule, values: missingValues}).status
    );

    const stationary = {cellCrossingRate: 0, maximumTimeStep: 0.75, errorTolerance: 0};
    const stationaryResult = await run(values, stationary);
    compareToOracle(stationaryResult, {...stationary, ...schedule, values});
    expect(stationaryResult.values).toEqual(values);
    expect(stationaryResult.acceptedTimeSteps).toEqual([0.75, 0.75]);
  });
});

it('restores the field when retrying would underflow the minimum normal duration', async () => {
  const device = await getDevice();
  const values = [1, 0, 0, 0];
  const settings = {
    cellCrossingRate: 2 ** 125,
    maximumTimeStep: 1.5 * 2 ** -126,
    errorTolerance: 0
  };
  await withSimulation(device, 4, SCHEDULE, async run => {
    const actual = await run(values, settings);
    compareToOracle(actual, {...settings, ...SCHEDULE, values});
    expect(actual.status).toMatchObject({
      validity: 0,
      stepCount: 0,
      iterationCount: 1,
      rejectionCount: 1,
      retryLimitReached: 0
    });
    expect(actual.values).toEqual(values);
  });
});

it('rejects the same trial after adding a large common background to the field', async () => {
  const device = await getDevice();
  const schedule = {maximumSteps: 1, maximumIterations: 1, maximumRetries: 1};
  const settings = {...SETTINGS, maximumTimeStep: 1 / 8, errorTolerance: 1 / 2048};
  await withSimulation(device, 2, schedule, async run => {
    for (const values of [
      [0, 1 / 8],
      [2 ** 20, 2 ** 20 + 1 / 8]
    ]) {
      const actual = await run(values, settings);
      compareToOracle(actual, {...settings, ...schedule, values});
      // The exact embedded error is 1/1024 in both cases, twice the tolerance.
      expect(actual.status).toMatchObject({stepCount: 0, rejectionCount: 1, validity: 1});
      expect(actual.acceptedTimeSteps).toEqual([0]);
      expect(actual.values).toEqual(values);
    }
  });
});

it('reports both exhausted budgets when the only trial rejects and rolls back', async () => {
  const device = await getDevice();
  const schedule = {maximumSteps: 1, maximumIterations: 1, maximumRetries: 0};
  const settings = {...SETTINGS, errorTolerance: 0};
  const values = [1, 0, 0, 0];
  await withSimulation(device, 4, schedule, async run => {
    const actual = await run(values, settings);
    compareToOracle(actual, {...settings, ...schedule, values});
    expect(actual.status).toEqual({
      stepCount: 0,
      rejectionCount: 1,
      iterationCount: 1,
      converged: 0,
      iterationLimitReached: 1,
      retryLimitReached: 1,
      validity: 1,
      approximation: 1
    });
    expect(actual.values).toEqual(values);
    expect(actual.acceptedTimeSteps).toEqual([0]);
  });
});

it('flags an underflowing half-Courant number before recording any accepted step', async () => {
  const device = await getDevice();
  const settings = {cellCrossingRate: 2 ** -80, maximumTimeStep: 2 ** -72, errorTolerance: 1};
  const values = [2 ** 127, 0, 0];
  // The real-valued transport into cell 1 is normal even though the float32 fraction is zero.
  const reference = replayAcceptedTimeSteps(values, settings.cellCrossingRate, [
    settings.maximumTimeStep
  ]);
  expect(reference[1]).toBe(2 ** -25);
  await withSimulation(device, 3, SCHEDULE, async run => {
    const actual = await run(values, settings);
    compareToOracle(actual, {...settings, ...SCHEDULE, values});
    expect(actual.status).toMatchObject({
      validity: 0,
      stepCount: 0,
      rejectionCount: 1,
      iterationCount: 1,
      converged: 0
    });
    expect(actual.acceptedTimeSteps).toEqual([0, 0]);
    expect(Math.abs(actual.values[1])).toBeLessThan(2 ** -27);
    expect(actual.values).toEqual(values);
  });
});

it('replays a stationary field from the actual float32 upload after the first slot converges', async () => {
  const device = await getDevice();
  const schedule = {maximumSteps: 1, maximumIterations: 5, maximumRetries: 0};
  const settings = {...SETTINGS, cellCrossingRate: 0, errorTolerance: 0};
  const values = [10.1];
  await withSimulation(device, 1, schedule, async run => {
    const actual = await run(values, settings);
    compareToOracle(actual, {...settings, ...schedule, values});
    expect(actual.values).toEqual([Math.fround(10.1)]);
    expect(actual.status).toMatchObject({stepCount: 1, iterationCount: 1, converged: 1});
    expect(actual.acceptedTimeSteps).toEqual([1]);
  });
});

it('doubles a successful quarter-cap duration instead of jumping directly to the cap', async () => {
  const device = await getDevice();
  const schedule = {maximumSteps: 2, maximumIterations: 5, maximumRetries: 2};
  const settings = {...SETTINGS, errorTolerance: 1 / 32};
  const values = [1, 0, 0, 0];
  await withSimulation(device, 4, schedule, async run => {
    const actual = await run(values, settings);
    compareToOracle(actual, {...settings, ...schedule, values});
    // Proposals are 1, 1/2, 1/4, 1/2, 1/4. Resetting to 1 adds one rejection.
    expect(actual.status).toMatchObject({
      stepCount: 2,
      rejectionCount: 3,
      iterationCount: 5,
      converged: 1,
      iterationLimitReached: 0
    });
    expect(actual.acceptedTimeSteps).toEqual([1 / 4, 1 / 4]);
    expect(actual.values).toEqual([2402, 1372, 294, 28].map(weight => weight / 4096));
  });
});
