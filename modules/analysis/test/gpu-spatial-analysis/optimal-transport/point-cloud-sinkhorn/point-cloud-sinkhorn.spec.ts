// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUPointCloudSinkhornParameterValues,
  GPUPointCloudSinkhorn,
  GPU_POINT_CLOUD_SINKHORN_DEFAULT_TOLERANCE,
  GPU_POINT_CLOUD_SINKHORN_MASKED_LOG_MASS,
  GPU_POINT_CLOUD_SINKHORN_PARAMETER_LENGTH
} from '../../../../src/gpu-spatial-analysis/optimal-transport/point-cloud-sinkhorn/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../../utils/require-test-device';
import {
  ANALYTIC_LINE_CLOUDS,
  computeDensePointCloudTransport,
  getAnalyticLineDiagonal,
  makeRectangularClouds,
  type PointCloudProblem
} from './point-cloud-sinkhorn-reference';

function createHarness(
  device: Device,
  problem: PointCloudProblem,
  maximumIterations: number,
  tolerance: number
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const parameterBuffer = new GPUParameterBuffer(device, {
    id: 'parameters',
    format: 'float32',
    length: GPU_POINT_CLOUD_SINKHORN_PARAMETER_LENGTH,
    values: getGPUPointCloudSinkhornParameterValues({epsilon: problem.epsilon, tolerance})
  });
  const input = (values: Float32Array) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return buffer;
  };
  const outputs: Record<string, Buffer> = {};
  const output = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number = 1
  ) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    outputs[name] = buffer;
    return importGraphBuffer(graph, name, buffer, format, length);
  };
  function positions(name: string, points: PointCloudProblem['sourcePositions']) {
    // One spare float32x2 row exercises offset-plus-two-components indexing in both directions.
    const buffer = input(Float32Array.of(10000, -10000, ...points.flat()));
    const view = importGraphBuffer(graph, name, buffer, 'float32x2', points.length + 1);
    return graph.createDataView(view.buffer, {
      format: 'float32x2',
      length: points.length,
      byteOffset: 8
    });
  }

  try {
    const sourceCount = problem.sourcePositions.length;
    const targetCount = problem.targetPositions.length;
    const sourceMass = input(Float32Array.from(problem.sourceMass));
    const targetMass = input(Float32Array.from(problem.targetMass));
    graph.add(
      new GPUPointCloudSinkhorn({
        sourcePositions: positions('source-positions', problem.sourcePositions),
        targetPositions: positions('target-positions', problem.targetPositions),
        sourceMass: importGraphBuffer(graph, 'source-mass', sourceMass, 'float32'),
        targetMass: importGraphBuffer(graph, 'target-mass', targetMass, 'float32'),
        parameters: parameterBuffer.importToGraph(graph),
        maximumIterations,
        output: {
          sourceLogMass: output('sourceLogMass', 'float32', sourceCount),
          sourcePotential: output('sourcePotential', 'float32', sourceCount),
          sourceMarginal: output('sourceMarginal', 'float32', sourceCount),
          targetLogMass: output('targetLogMass', 'float32', targetCount),
          targetPotential: output('targetPotential', 'float32', targetCount),
          targetMarginal: output('targetMarginal', 'float32', targetCount),
          transportCost: output('transportCost', 'float32'),
          marginalError: output('marginalError', 'float32'),
          validity: output('validity', 'uint32'),
          status: {
            converged: output('converged', 'uint32'),
            iterationCount: output('iterationCount', 'uint32'),
            iterationLimitReached: output('iterationLimitReached', 'uint32'),
            invalidCount: output('invalidCount', 'uint32')
          }
        }
      })
    );
    const compiled = graph.compile();
    return {
      sourceMass,
      targetMass,
      parameterBuffer,
      async submit() {
        submitGraph(device, compiled);
        const [
          sourceLogMass,
          sourcePotential,
          sourceMarginal,
          targetLogMass,
          targetPotential,
          targetMarginal
        ] = await Promise.all([
          readFloat32(outputs['sourceLogMass']),
          readFloat32(outputs['sourcePotential']),
          readFloat32(outputs['sourceMarginal']),
          readFloat32(outputs['targetLogMass']),
          readFloat32(outputs['targetPotential']),
          readFloat32(outputs['targetMarginal'])
        ]);
        const [
          [transportCost],
          [marginalError],
          [validity],
          [converged],
          [iterationCount],
          [iterationLimitReached],
          [invalidCount]
        ] = await Promise.all([
          readFloat32(outputs['transportCost']),
          readFloat32(outputs['marginalError']),
          readUint32(outputs['validity']),
          readUint32(outputs['converged']),
          readUint32(outputs['iterationCount']),
          readUint32(outputs['iterationLimitReached']),
          readUint32(outputs['invalidCount'])
        ]);
        return {
          sourceLogMass,
          sourcePotential,
          sourceMarginal,
          targetLogMass,
          targetPotential,
          targetMarginal,
          transportCost,
          marginalError,
          validity,
          converged,
          iterationCount,
          iterationLimitReached,
          invalidCount
        };
      },
      destroy() {
        compiled.destroy();
        parameterBuffer.destroy();
        for (const buffer of buffers) buffer.destroy();
      }
    };
  } catch (error) {
    parameterBuffer.destroy();
    for (const buffer of buffers) buffer.destroy();
    throw error;
  }
}

type GPUResult = Awaited<ReturnType<ReturnType<typeof createHarness>['submit']>>;

function expectNear(observed: number, expected: number, absoluteTolerance: number): void {
  expect(Number.isFinite(observed)).toBe(true);
  expect(Math.abs(observed - expected)).toBeLessThanOrEqual(absoluteTolerance);
}

function expectInvalid(result: GPUResult, invalidCount: number, iterationCount: number): void {
  expect(result).toMatchObject({
    validity: 0,
    converged: 0,
    iterationLimitReached: 0,
    iterationCount,
    invalidCount
  });
  for (const values of [
    result.sourceLogMass,
    result.targetLogMass,
    result.sourcePotential,
    result.targetPotential,
    result.sourceMarginal,
    result.targetMarginal,
    [result.transportCost, result.marginalError]
  ]) {
    expect(values.every(Number.isNaN)).toBe(true);
  }
}

/** CPU reconstruction from the public float32 rules, with the exponential evaluated in binary64. */
function reconstructRoundedEntry(
  problem: PointCloudProblem,
  result: GPUResult,
  row: number,
  column: number
): number {
  const sourceLogMass = result.sourceLogMass[row];
  const targetLogMass = result.targetLogMass[column];
  if (
    sourceLogMass === GPU_POINT_CLOUD_SINKHORN_MASKED_LOG_MASS ||
    targetLogMass === GPU_POINT_CLOUD_SINKHORN_MASKED_LOG_MASS
  ) {
    return 0;
  }
  const round = Math.fround;
  const source = problem.sourcePositions[row];
  const destination = problem.targetPositions[column];
  const differenceX = round(round(source[0]) - round(destination[0]));
  const differenceY = round(round(source[1]) - round(destination[1]));
  const cost = round(round(differenceX ** 2) + round(differenceY ** 2));
  const product = round(cost * round(1 / round(problem.epsilon)));
  const scaledCost = product >= 2 ** -126 ? product : 0;
  const high = Math.max(result.sourcePotential[row], result.targetPotential[column]);
  const low = Math.min(result.sourcePotential[row], result.targetPotential[column]);
  const shift =
    -low > scaledCost
      ? round(round(high + low) - scaledCost)
      : round(round(high - scaledCost) + low);
  return Math.exp(round(round(sourceLogMass + targetLogMass) + shift));
}

function compareToOracle(
  problem: PointCloudProblem,
  result: GPUResult,
  massTolerance: number,
  costTolerance: number
): void {
  expect(result.validity).toBe(1);
  expect(result.invalidCount).toBe(0);
  const reference = computeDensePointCloudTransport(problem, result.iterationCount);
  expectNear(result.transportCost, reference.transportCost, costTolerance);
  expectNear(result.marginalError, reference.marginalError, massTolerance);

  const reconstructedTargets = problem.targetMass.map(() => 0);
  for (const row of problem.sourcePositions.keys()) {
    let rowSum = 0;
    for (const column of problem.targetPositions.keys()) {
      const entry = reconstructRoundedEntry(problem, result, row, column);
      if (problem.sourceMass[row] > 0 && problem.targetMass[column] > 0) {
        expectNear(entry, reference.plan[row][column], massTolerance);
      }
      rowSum += entry;
      reconstructedTargets[column] += entry;
    }
    if (problem.sourceMass[row] === 0) {
      expect(result.sourceLogMass[row]).toBe(GPU_POINT_CLOUD_SINKHORN_MASKED_LOG_MASS);
      expect(rowSum).toBe(0);
      expect(result.sourceMarginal[row]).toBe(0);
      expect(result.sourcePotential[row]).toBe(0);
    } else {
      expectNear(Math.exp(result.sourceLogMass[row]), reference.sourceMass[row], massTolerance);
      expectNear(result.sourceMarginal[row], reference.sourceMarginal[row], massTolerance);
      expectNear(result.sourceMarginal[row], rowSum, massTolerance);
    }
  }
  for (const [column, mass] of problem.targetMass.entries()) {
    if (mass === 0) {
      expect(result.targetLogMass[column]).toBe(GPU_POINT_CLOUD_SINKHORN_MASKED_LOG_MASS);
      expect(reconstructedTargets[column]).toBe(0);
      expect(result.targetMarginal[column]).toBe(0);
      expect(result.targetPotential[column]).toBe(0);
    } else {
      expectNear(
        Math.exp(result.targetLogMass[column]),
        reference.targetMass[column],
        massTolerance
      );
      expectNear(result.targetMarginal[column], reference.targetMarginal[column], massTolerance);
      expectNear(result.targetMarginal[column], reconstructedTargets[column], massTolerance);
    }
  }
}

it('converges to the analytic 1D coupling with nonzero off-diagonal mass', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device, ANALYTIC_LINE_CLOUDS, 48, 2e-5);
  try {
    const result = await harness.submit();
    expect(result).toMatchObject({converged: 1, iterationLimitReached: 0});
    expect(result.iterationCount).toBeGreaterThan(1);
    expect(result.iterationCount).toBeLessThan(48);
    expect(result.marginalError).toBeLessThanOrEqual(Math.fround(2e-5));
    const diagonal = getAnalyticLineDiagonal();
    expectNear(result.transportCost, 5 * diagonal + 17 * (0.5 - diagonal), 2e-4);
    compareToOracle(ANALYTIC_LINE_CLOUDS, result, 3e-6, 3e-5);
  } finally {
    harness.destroy();
  }
});

it('stops on the first complete sweep that meets the tolerance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const problem = ANALYTIC_LINE_CLOUDS;
  const tolerance = 0.045;
  const references = Array.from(
    {length: 5},
    (_, index) => computeDensePointCloudTransport(problem, index + 1).marginalError
  );
  // Steps 4 and 5 have residuals about 0.057 and 0.033, well clear of float32 roundoff.
  expect(references.slice(0, 4).every(error => error > 0.05)).toBe(true);
  expect(references[4]).toBeLessThan(0.04);

  for (const maximumIterations of [4, 8]) {
    const beforeCrossing = maximumIterations === 4;
    const harness = createHarness(device, problem, maximumIterations, tolerance);
    try {
      const result = await harness.submit();
      expect(result).toMatchObject({
        validity: 1,
        converged: beforeCrossing ? 0 : 1,
        iterationCount: beforeCrossing ? 4 : 5,
        iterationLimitReached: beforeCrossing ? 1 : 0
      });
      expectNear(result.marginalError, references[beforeCrossing ? 3 : 4], 1e-6);
    } finally {
      harness.destroy();
    }
  }
});

it('retains log masses when the own potential cancels a large equal pair cost', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const problem: PointCloudProblem = {
    sourcePositions: [[0, 0]],
    targetPositions: [
      [100, 0],
      [100, 0]
    ],
    sourceMass: [1],
    targetMass: [1, 1],
    epsilon: 1
  };
  const harness = createHarness(device, problem, 4, GPU_POINT_CLOUD_SINKHORN_DEFAULT_TOLERANCE);
  try {
    const result = await harness.submit();
    expect(result).toMatchObject({
      validity: 1,
      converged: 1,
      iterationCount: 1,
      iterationLimitReached: 0
    });
    expectNear(result.sourceMarginal[0], 1, 1e-5);
    expectNear(result.targetMarginal[0], 0.5, 1e-5);
    expectNear(result.targetMarginal[1], 0.5, 1e-5);
    expectNear(result.transportCost, 10000, 0.05);
    expectNear(result.marginalError, 0, 1e-5);
  } finally {
    harness.destroy();
  }
});

it('certifies the reconstructed coupling at tolerance for a nonrepresentable scaled cost', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const problem: PointCloudProblem = {
    sourcePositions: [[0, 0]],
    targetPositions: [[100, 0]],
    sourceMass: [1],
    targetMass: [1],
    epsilon: 0.75
  };
  const tolerance = GPU_POINT_CLOUD_SINKHORN_DEFAULT_TOLERANCE;
  const harness = createHarness(device, problem, 4, tolerance);
  try {
    const result = await harness.submit();
    expect(result).toMatchObject({
      validity: 1,
      converged: 1,
      iterationCount: 1,
      iterationLimitReached: 0
    });
    const mass = reconstructRoundedEntry(problem, result, 0, 0);
    const reconstructedResidual = Math.abs(mass - 1);
    expect(reconstructedResidual).toBeLessThanOrEqual(tolerance);
    expectNear(result.sourceMarginal[0], mass, 1e-6);
    expectNear(result.targetMarginal[0], mass, 1e-6);
    expectNear(result.marginalError, reconstructedResidual, 1e-6);
    expectNear(result.transportCost, 10000, 0.05);
    const exactGeometryMass = Math.exp(
      result.sourceLogMass[0] +
        result.targetLogMass[0] +
        result.sourcePotential[0] +
        result.targetPotential[0] -
        40000 / 3
    );
    expect(Math.abs(exactGeometryMass - 1)).toBeGreaterThan(tolerance);
  } finally {
    harness.destroy();
  }
});

it('keeps the cost of separated clouds with negligible off-diagonal weights', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const problem: PointCloudProblem = {
    sourcePositions: [
      [0, 0],
      [11, 0]
    ],
    targetPositions: [
      [1, 0],
      [12, 0]
    ],
    sourceMass: [1, 1],
    targetMass: [1, 1],
    epsilon: 1
  };
  // The costs are [[1, 144], [100, 1]]. At epsilon 1 the off-diagonal
  // corrections to the half-mass diagonal and unit ground cost round away.
  const harness = createHarness(device, problem, 3, 1e-4);
  try {
    const result = await harness.submit();
    expect(result).toMatchObject({validity: 1, converged: 1, invalidCount: 0});
    for (const marginal of [...result.sourceMarginal, ...result.targetMarginal]) {
      expectNear(marginal, 0.5, 1e-6);
    }
    expectNear(result.transportCost, 1, 1e-6);
    compareToOracle(problem, result, 1e-6, 1e-6);
  } finally {
    harness.destroy();
  }
});

it('keeps normal ground cost from a pair whose mass is below float32 range', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const problem: PointCloudProblem = {
    sourcePositions: [[0, 0]],
    targetPositions: [
      [0, 0],
      [2 ** 48, 0]
    ],
    sourceMass: [1],
    targetMass: [2 ** 100, 2 ** -100],
    epsilon: 2 ** 96
  };
  // The unique coupling puts about 2^-200 on the second target, and its cost is 2^96.
  const reference = computeDensePointCloudTransport(problem, 1);
  expectNear(reference.transportCost / 2 ** -104, 1, 1e-12);
  const harness = createHarness(device, problem, 3, 1e-4);
  try {
    const result = await harness.submit();
    expect(result).toMatchObject({validity: 1, converged: 1, iterationCount: 1, invalidCount: 0});
    expectNear(result.transportCost / reference.transportCost, 1, 1e-4);
  } finally {
    harness.destroy();
  }
});

it('checks cost range after summing rows whose individual costs are subnormal', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const problem: PointCloudProblem = {
    sourcePositions: [
      [0, 0],
      [0, 0],
      [0, 0],
      [0, 0]
    ],
    targetPositions: [
      [0, 0],
      [2 ** 16, 0]
    ],
    sourceMass: [1, 1, 1, 1],
    targetMass: [2 ** 100, 2 ** -57],
    epsilon: 2 ** 32
  };
  // Equal source rows split the distant target's 2^-157 mass four ways. Multiplying
  // by its 2^32 cost gives 2^-127 per row, with a normal 2^-125 total.
  const reference = computeDensePointCloudTransport(problem, 1);
  expectNear(reference.transportCost / 2 ** -125, 1, 1e-12);
  const harness = createHarness(device, problem, 3, 1e-4);
  try {
    const result = await harness.submit();
    expect(result).toMatchObject({validity: 1, converged: 1, iterationCount: 1, invalidCount: 0});
    expectNear(result.transportCost / reference.transportCost, 1, 1e-4);

    // An eightfold decrease makes the total subnormal. The coupling remains usable.
    harness.targetMass.write(Float32Array.of(2 ** 100, 2 ** -60));
    const underflowed = await harness.submit();
    expect(underflowed).toMatchObject({validity: 1, converged: 1, transportCost: 0});
  } finally {
    harness.destroy();
  }
});

it('publishes zero when all supported pair distances are zero', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const problem: PointCloudProblem = {
    sourcePositions: [[2, 3]],
    targetPositions: [[2, 3]],
    sourceMass: [1],
    targetMass: [1],
    epsilon: 1
  };
  const harness = createHarness(device, problem, 2, 1e-4);
  try {
    const result = await harness.submit();
    expect(result).toMatchObject({validity: 1, converged: 1, iterationCount: 1, transportCost: 0});
  } finally {
    harness.destroy();
  }
});

it('invalidates a nonzero displacement whose square could flush to zero', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const points = [
    [0, 0],
    [2 ** -64, 0]
  ] as const;
  const problem: PointCloudProblem = {
    sourcePositions: points,
    targetPositions: points,
    sourceMass: [1, 1],
    targetMass: [1, 1],
    epsilon: 2 ** -126
  };
  // Subnormal squared distances would change this diagonal to 0.25 on flush-to-zero devices.
  const diagonal = 0.5 / (1 + Math.exp(-0.25));
  expectNear(computeDensePointCloudTransport(problem, 1).plan[0][0], diagonal, 1e-12);
  const harness = createHarness(device, problem, 3, 1e-4);
  try {
    expectInvalid(await harness.submit(), 0, 1);
  } finally {
    harness.destroy();
  }
});

it('streams rectangular clouds and transposes the pair traversal with a partial last tile', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rectangular = makeRectangularClouds();
  const reversed = {
    sourcePositions: rectangular.targetPositions,
    targetPositions: rectangular.sourcePositions,
    sourceMass: rectangular.targetMass,
    targetMass: rectangular.sourceMass,
    epsilon: rectangular.epsilon
  };
  for (const problem of [rectangular, reversed]) {
    const harness = createHarness(device, problem, 48, 1e-5);
    try {
      const result = await harness.submit();
      expect(result).toMatchObject({converged: 1, iterationLimitReached: 0});
      expect(result.marginalError).toBeLessThanOrEqual(Math.fround(1e-5));
      compareToOracle(problem, result, 3e-6, 3e-5);
      if (problem === rectangular) {
        // Making a previously masked, nonfinite position carry mass rejects exactly that row.
        const invalidMass = Float32Array.from(problem.targetMass);
        invalidMass[1] = 1;
        harness.targetMass.write(invalidMass);
        expectInvalid(await harness.submit(), 1, 0);
      }
    } finally {
      harness.destroy();
    }
  }
});

it('solves an underflowing Gibbs row with subnormal input masses and stops after one sweep', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const smallestMass = 2 ** -149;
  const problem: PointCloudProblem = {
    sourcePositions: [[0, 0]],
    targetPositions: [
      [30, 0],
      [31, 0]
    ],
    sourceMass: [smallestMass],
    targetMass: [2 * smallestMass, 6 * smallestMass],
    epsilon: 1
  };
  const harness = createHarness(device, problem, 3, 3e-4);
  try {
    const result = await harness.submit();
    expect(result).toMatchObject({converged: 1, iterationCount: 1, iterationLimitReached: 0});
    expectNear(result.transportCost, 945.75, 0.1);
    compareToOracle(problem, result, 1e-4, 0.1);
  } finally {
    harness.destroy();
  }
});

it('replays changed masses and parameters, publishing budget exits and invalid results', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const problem = ANALYTIC_LINE_CLOUDS;
  const harness = createHarness(device, problem, 1, 2);
  try {
    const first = await harness.submit();
    expect(first).toMatchObject({
      validity: 1,
      converged: 1,
      iterationCount: 1,
      iterationLimitReached: 0
    });

    harness.sourceMass.write(Float32Array.of(-1, Infinity));
    expectInvalid(await harness.submit(), 2, 0);

    harness.sourceMass.write(Float32Array.of(0, 0));
    expectInvalid(await harness.submit(), 0, 0);

    // Max-float masses would overflow with a direct float32 sum.
    const sourceMass = [Math.fround(2 ** 127), Math.fround(3 * 2 ** 126)];
    harness.sourceMass.write(Float32Array.from(sourceMass));
    harness.parameterBuffer.write(Float32Array.of(0, 0.01));
    expectInvalid(await harness.submit(), 0, 0);
    harness.parameterBuffer.write(Float32Array.of(3, 0.01, 1, 0));
    expectInvalid(await harness.submit(), 0, 0);
    harness.parameterBuffer.write(Float32Array.of(3, 0.01, 1 / 3, 1));
    expectInvalid(await harness.submit(), 0, 0);

    // The settings are individually valid; these coordinates exceed the supported cost ratio.
    harness.parameterBuffer.write(getGPUPointCloudSinkhornParameterValues({epsilon: 2 ** -20}));
    expectInvalid(await harness.submit(), 0, 1);

    harness.parameterBuffer.write(
      getGPUPointCloudSinkhornParameterValues({
        epsilon: problem.epsilon,
        tolerance: 1e-6
      })
    );
    const stopped = await harness.submit();
    expect(stopped).toMatchObject({
      validity: 1,
      converged: 0,
      iterationCount: 1,
      iterationLimitReached: 1,
      invalidCount: 0
    });
    expect(stopped.marginalError).toBeGreaterThan(0.01);
    compareToOracle({...problem, sourceMass}, stopped, 3e-6, 3e-5);
  } finally {
    harness.destroy();
  }
});
