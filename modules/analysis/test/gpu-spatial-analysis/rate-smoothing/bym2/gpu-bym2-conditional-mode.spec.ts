// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {importGraphBuffer} from '../../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUBYM2ConditionalMode} from '../../../../src/gpu-spatial-analysis/rate-smoothing/bym2/gpu-bym2-conditional-mode';
import {getGPUBYM2ConditionalModeParameterValues} from '../../../../src/gpu-spatial-analysis/rate-smoothing/bym2/bym2-parameters';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../../utils/require-test-device';
import {computeBYM2Binary64Oracle, type BYM2OracleInput} from './bym2-binary64-oracle';
import {
  BYM2_ANALYTIC_FIXTURE,
  BYM2_WEIGHTED_PATH,
  createBYM2FixtureGraph,
  getRecordedBYM2INLAFixture,
  hasRecordedBYM2INLAFixture
} from './bym2-fixtures';

const EFFECT_FIELDS = [
  'structuredEffects',
  'unstructuredEffects',
  'logRelativeRisks',
  'fittedCounts'
] as const;
const STATUS_FIELDS = [
  'validity',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'inputIncomplete'
] as const;
type Results = Record<(typeof EFFECT_FIELDS)[number], number[]>;

function createFit(
  device: NonNullable<Awaited<ReturnType<typeof getWebGPUTestDevice>>>,
  fixture: BYM2OracleInput & {offsets: number[]; neighbors: number[]; weights: number[]},
  maximumIterations = 24,
  graph = new GPUCommandGraph(device, {id: 'bym2-test'})
) {
  const buffers: Buffer[] = [];
  const track = (buffer: Buffer) => {
    buffers.push(buffer);
    return buffer;
  };
  const allocateInput = (values: Float32Array | Uint32Array) =>
    track(createInputBuffer(device, values));
  const allocateOutput = (length: number) => track(createOutputBuffer(device, length));
  const destroyBuffers = () => {
    for (const buffer of buffers) buffer.destroy();
  };
  try {
    const rows = fixture.counts.length;
    const counts = allocateInput(Uint32Array.from(fixture.counts));
    const expectedCounts = allocateInput(Float32Array.from(fixture.expectedCounts));
    const offsets = allocateInput(Uint32Array.from(fixture.offsets));
    const neighbors = allocateInput(Uint32Array.from(fixture.neighbors));
    const weights = allocateInput(Float32Array.from(fixture.weights));
    const complete = allocateInput(Uint32Array.of(1));
    const overflow = allocateInput(Uint32Array.of(0));
    const candidateOverflow = allocateInput(Uint32Array.of(0));
    const inheritedIncomplete = allocateInput(Uint32Array.of(0));
    const parameters = allocateInput(getGPUBYM2ConditionalModeParameterValues(fixture));
    const structuredEffects = allocateOutput(rows);
    const unstructuredEffects = allocateOutput(rows);
    const logRelativeRisks = allocateOutput(rows);
    const fittedCounts = allocateOutput(rows);
    const validity = allocateOutput(1);
    const iterationCount = allocateOutput(1);
    const converged = allocateOutput(1);
    const iterationLimitReached = allocateOutput(1);
    const inputIncomplete = allocateOutput(1);
    const effectBuffers = {structuredEffects, unstructuredEffects, logRelativeRisks, fittedCounts};
    const statusBuffers = {
      validity,
      iterationCount,
      converged,
      iterationLimitReached,
      inputIncomplete
    };
    graph.add(
      new GPUBYM2ConditionalMode({
        counts: importGraphBuffer(graph, 'counts', counts, 'uint32', rows),
        expectedCounts: importGraphBuffer(graph, 'exposure', expectedCounts, 'float32', rows),
        parameters: importGraphBuffer(graph, 'parameters', parameters, 'float32', 3),
        weights: {
          offsets: importGraphBuffer(graph, 'offsets', offsets, 'uint32', rows + 1),
          neighbors: importGraphBuffer(
            graph,
            'neighbors',
            neighbors,
            'uint32',
            fixture.neighbors.length
          ),
          weights: importGraphBuffer(graph, 'weights', weights, 'float32', fixture.weights.length),
          status: {
            complete: importGraphBuffer(graph, 'complete', complete, 'uint32', 1),
            overflow: importGraphBuffer(graph, 'overflow', overflow, 'uint32', 1),
            candidateOverflow: importGraphBuffer(
              graph,
              'candidate-overflow',
              candidateOverflow,
              'uint32',
              1
            ),
            inputIncomplete: importGraphBuffer(
              graph,
              'inherited-incomplete',
              inheritedIncomplete,
              'uint32',
              1
            )
          }
        },
        maximumIterations,
        output: {
          structuredEffects: importGraphBuffer(
            graph,
            'structured',
            structuredEffects,
            'float32',
            rows
          ),
          unstructuredEffects: importGraphBuffer(
            graph,
            'independent',
            unstructuredEffects,
            'float32',
            rows
          ),
          logRelativeRisks: importGraphBuffer(graph, 'log-risk', logRelativeRisks, 'float32', rows),
          fittedCounts: importGraphBuffer(graph, 'fitted', fittedCounts, 'float32', rows),
          validity: importGraphBuffer(graph, 'validity', validity, 'uint32', 1),
          status: {
            iterationCount: importGraphBuffer(graph, 'iterations', iterationCount, 'uint32', 1),
            converged: importGraphBuffer(graph, 'converged', converged, 'uint32', 1),
            iterationLimitReached: importGraphBuffer(
              graph,
              'limit',
              iterationLimitReached,
              'uint32',
              1
            ),
            inputIncomplete: importGraphBuffer(graph, 'incomplete', inputIncomplete, 'uint32', 1)
          }
        }
      })
    );
    const compiled = graph.compile();
    const inputs = {
      counts,
      expectedCounts,
      offsets,
      neighbors,
      weights,
      parameters,
      complete,
      overflow,
      candidateOverflow,
      inheritedIncomplete
    };
    return {
      inputs,
      seedOutputs() {
        for (const buffer of Object.values(effectBuffers))
          buffer.write(new Float32Array(rows).fill(123));
        for (const buffer of Object.values(statusBuffers)) buffer.write(Uint32Array.of(0xffffffff));
      },
      async run() {
        submitGraph(device, compiled, undefined);
        const [structured, independent, logRisk, fitted] = await Promise.all(
          EFFECT_FIELDS.map(field => readFloat32(effectBuffers[field]))
        );
        const [valid, iterations, convergedFlag, limit, incomplete] = await Promise.all(
          STATUS_FIELDS.map(async field => (await readUint32(statusBuffers[field]))[0])
        );
        return {
          structuredEffects: structured,
          unstructuredEffects: independent,
          logRelativeRisks: logRisk,
          fittedCounts: fitted,
          status: {
            validity: valid,
            iterationCount: iterations,
            converged: convergedFlag,
            iterationLimitReached: limit,
            inputIncomplete: incomplete
          }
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

function expectMode(actual: Results, expected: Results) {
  // Absolute floor near zero, with relative allowance for fitted counts.
  for (const field of EFFECT_FIELDS) {
    expect(actual[field]).toHaveLength(expected[field].length);
    for (const [row, value] of expected[field].entries()) {
      expect(Math.abs(actual[field][row] - value), `${field} row ${row}`).toBeLessThanOrEqual(
        3e-5 * (1 + Math.abs(value))
      );
    }
  }
  expect(Math.abs(actual.structuredEffects.reduce((sum, value) => sum + value, 0))).toBeLessThan(
    5e-6
  );
}

it('fits the analytic two-area mode and both additive components', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fit = createFit(device, BYM2_ANALYTIC_FIXTURE);
  try {
    const result = await fit.run();
    expect(result.status).toEqual({
      validity: 1,
      iterationCount: expect.any(Number),
      converged: 1,
      iterationLimitReached: 0,
      inputIncomplete: 0
    });
    expect(result.status.iterationCount).toBeGreaterThan(0);
    expect(result.status.iterationCount).toBeLessThan(24);
    expectMode(result, BYM2_ANALYTIC_FIXTURE);
    expectMode(result, computeBYM2Binary64Oracle(BYM2_ANALYTIC_FIXTURE));
  } finally {
    fit.destroy();
  }
});

// Needs R with INLA to record the fixture once (see verify-bym2-inla.R); skipped until recorded.
it.skipIf(!hasRecordedBYM2INLAFixture())(
  'matches the recorded R-INLA conditional joint mode at asymmetric mixing',
  async () => {
    const {input, reference} = getRecordedBYM2INLAFixture();
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fit = createFit(device, input);
    try {
      const result = await fit.run();
      expect(result.status).toMatchObject({validity: 1, converged: 1});
      expectMode(result, reference);
    } finally {
      fit.destroy();
    }
  }
);

it('resolves low-count contrasts regardless of which area grounds the spatial prior', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const adjacency = [
    [0, 1, 1],
    [1, 0, 1],
    [1, 1, 0]
  ];
  const fixture = {
    ...createBYM2FixtureGraph(adjacency),
    counts: [3_000_000, 2, 0],
    expectedCounts: [3_000_000, 1, 1],
    mixing: 1,
    precision: 1
  };
  const fit = createFit(device, fixture);
  try {
    for (const permutation of [
      [0, 1, 2],
      [1, 0, 2],
      [1, 2, 0]
    ]) {
      const input = {
        ...fixture,
        counts: permutation.map(row => fixture.counts[row]),
        expectedCounts: permutation.map(row => fixture.expectedCounts[row])
      };
      fit.inputs.counts.write(Uint32Array.from(input.counts));
      fit.inputs.expectedCounts.write(Float32Array.from(input.expectedCounts));
      const result = await fit.run();
      expect(result.status).toMatchObject({validity: 1, converged: 1});
      expect(result.status.iterationCount).toBeGreaterThan(0);
      expectMode(result, computeBYM2Binary64Oracle(input));
    }
  } finally {
    fit.destroy();
  }
});

it('fits the independent endpoint even when the spatial precision loses a pivot in float32', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const weakWeight = 2 ** -26;
  const fixture = {
    ...createBYM2FixtureGraph([
      [0, 1, 0],
      [1, 0, weakWeight],
      [0, weakWeight, 0]
    ]),
    counts: [1, 1, 1],
    expectedCounts: [1, 1, 1],
    mixing: 0,
    precision: 1
  };
  const fit = createFit(device, fixture);
  try {
    const stationary = await fit.run();
    expect(stationary.status).toMatchObject({validity: 1, converged: 1, iterationCount: 0});
    expectMode(stationary, {
      structuredEffects: [0, 0, 0],
      unstructuredEffects: [0, 0, 0],
      logRelativeRisks: [0, 0, 0],
      fittedCounts: [1, 1, 1]
    });

    // A nonzero update also exercises the neutral spatial block in the Hessian and line search.
    const counts = [2, 1, 1];
    fit.inputs.counts.write(Uint32Array.from(counts));
    const updated = await fit.run();
    expect(updated.status).toMatchObject({validity: 1, converged: 1});
    expect(updated.status.iterationCount).toBeGreaterThan(0);
    expectMode(updated, computeBYM2Binary64Oracle({...fixture, counts}));

    // A truly disconnected graph still fails the input contract at zero mixing.
    fit.inputs.weights.write(Float32Array.of(1, 1, 0, 0));
    expect((await fit.run()).status).toMatchObject({validity: 0, converged: 0, iterationCount: 0});
  } finally {
    fit.destroy();
  }
});

it('rejects raw precision below the documented floor before forming the Hessian', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = {
    ...BYM2_ANALYTIC_FIXTURE,
    counts: [8, 4],
    expectedCounts: [4, 4],
    mixing: 0,
    precision: 2 ** -96
  };
  const fit = createFit(device, fixture);
  try {
    const atFloor = await fit.run();
    expect(atFloor.status).toMatchObject({validity: 1, converged: 1});
    expect(atFloor.logRelativeRisks[0]).toBeCloseTo(Math.log(2), 5);

    fit.seedOutputs();
    fit.inputs.parameters.write(Float32Array.of(0, 2 ** -126, 2e-6));
    const invalid = await fit.run();
    expect(invalid.status).toEqual({
      validity: 0,
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 0,
      inputIncomplete: 0
    });
    for (const field of EFFECT_FIELDS) expect(invalid[field].every(Number.isNaN)).toBe(true);
  } finally {
    fit.destroy();
  }
});

it('destroys every allocated fixture buffer when graph compilation throws', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const failure = new Error('Intentional BYM2 compile failure');
  const compile = vi.spyOn(graph, 'compile').mockImplementationOnce(() => {
    throw failure;
  });
  const allocations = vi.spyOn(device, 'createBuffer');
  try {
    expect(() => createFit(device, BYM2_ANALYTIC_FIXTURE, 0, graph)).toThrow(failure.message);
    const allocated = allocations.mock.results.filter(result => result.type === 'return');
    expect(allocated).toHaveLength(19);
    expect(allocated.every(result => result.value.destroyed)).toBe(true);
  } finally {
    allocations.mockRestore();
    compile.mockRestore();
  }
});

it('matches the constrained oracle for unequal weights and replays both mixing endpoints', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = BYM2_WEIGHTED_PATH;
  const fit = createFit(device, fixture);
  try {
    const ordinary = await fit.run();
    expect(ordinary.status.converged).toBe(1);
    expectMode(ordinary, computeBYM2Binary64Oracle(fixture));
    fit.inputs.weights.write(Float32Array.from(fixture.weights, weight => 8 * weight));
    const rescaled = await fit.run();
    expect(rescaled.status.converged).toBe(1);
    expectMode(rescaled, ordinary);

    const expectedCounts = [0, 4, 0.25];
    fit.inputs.expectedCounts.write(Float32Array.from(expectedCounts));
    for (const mixing of [0, 1]) {
      const input = {...fixture, mixing, expectedCounts};
      fit.inputs.parameters.write(getGPUBYM2ConditionalModeParameterValues(input));
      const result = await fit.run();
      expect(result.status.converged).toBe(1);
      expectMode(result, computeBYM2Binary64Oracle(input));
      expect(result.fittedCounts[0]).toBe(0);
      const absentEffects = mixing === 0 ? result.structuredEffects : result.unstructuredEffects;
      expect(absentEffects.every(value => value === 0)).toBe(true);
      if (mixing === 1) expect(Math.abs(result.logRelativeRisks[0])).toBeGreaterThan(0.1);
    }
  } finally {
    fit.destroy();
  }
});

it('clears all row values and status on malformed inputs and inherited graph loss', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = BYM2_WEIGHTED_PATH;
  const fit = createFit(device, fixture);
  try {
    const verifyInvalid = async (inputIncomplete = 0) => {
      fit.seedOutputs();
      const invalid = await fit.run();
      expect(invalid.status).toEqual({
        validity: 0,
        iterationCount: 0,
        converged: 0,
        iterationLimitReached: 0,
        inputIncomplete
      });
      for (const field of EFFECT_FIELDS) {
        expect(
          invalid[field].every(value => Number.isNaN(value)),
          field
        ).toBe(true);
      }
    };
    expect((await fit.run()).status.converged).toBe(1);
    for (const field of [
      'complete',
      'overflow',
      'candidateOverflow',
      'inheritedIncomplete'
    ] as const) {
      const complete = field === 'complete';
      fit.inputs[field].write(Uint32Array.of(complete ? 0 : 1));
      await verifyInvalid(1);
      fit.inputs[field].write(Uint32Array.of(complete ? 1 : 0));
    }
    // Keep the same offsets and scratch shape while disconnecting area 2.
    fit.inputs.weights.write(Float32Array.of(1, 0, 1, 0, 0, NaN));
    await verifyInvalid();
    fit.inputs.weights.write(Float32Array.of(1, 0, 2, 3, 3, NaN));
    await verifyInvalid(); // asymmetric active edge weights
    fit.inputs.weights.write(Float32Array.from(fixture.weights));
    fit.inputs.neighbors.write(Uint32Array.of(1, 1, 0, 2, 1, 0xffffffff));
    await verifyInvalid(); // duplicate slot even if its weight is zero
    fit.inputs.neighbors.write(Uint32Array.from(fixture.neighbors));
    fit.inputs.offsets.write(Uint32Array.of(0, 2, 7, 5));
    await verifyInvalid();
    fit.inputs.offsets.write(Uint32Array.from(fixture.offsets));
    fit.inputs.expectedCounts.write(Float32Array.of(0, 0, 0.25));
    await verifyInvalid(); // positive observed count with zero expectation
    fit.inputs.expectedCounts.write(Float32Array.from(fixture.expectedCounts));
    fit.inputs.counts.write(Uint32Array.of(0, 16_777_217, 2));
    await verifyInvalid();
    fit.inputs.counts.write(Uint32Array.from(fixture.counts));
    fit.inputs.parameters.write(Float32Array.of(0.65, 0, 2e-6));
    await verifyInvalid();
    fit.inputs.parameters.write(getGPUBYM2ConditionalModeParameterValues(fixture));

    const recovered = await fit.run();
    expect(recovered.status.converged).toBe(1);
    expectMode(recovered, computeBYM2Binary64Oracle(fixture));
  } finally {
    fit.destroy();
  }
});

it('publishes the zero start and the first Newton update at exhausted budgets', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // For area 0 with IID variance 1, gradient = -1 and Hessian = 2 at the origin.
  const fixture = {
    ...BYM2_ANALYTIC_FIXTURE,
    counts: [2, 1],
    expectedCounts: [1, 1],
    mixing: 0,
    precision: 1
  };
  for (const maximumIterations of [0, 1]) {
    const fit = createFit(device, fixture, maximumIterations);
    try {
      const result = await fit.run();
      const firstEffect = 0.5 * maximumIterations;
      expect(result.status).toEqual({
        validity: 1,
        iterationCount: maximumIterations,
        converged: 0,
        iterationLimitReached: 1,
        inputIncomplete: 0
      });
      expectMode(result, {
        structuredEffects: [0, 0],
        unstructuredEffects: [firstEffect, 0],
        logRelativeRisks: [firstEffect, 0],
        fittedCounts: [Math.exp(firstEffect), 1]
      });
    } finally {
      fit.destroy();
    }
  }
});

it('backtracks when a full Newton update increases the Poisson objective', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = {
    ...BYM2_ANALYTIC_FIXTURE,
    counts: [8, 1],
    expectedCounts: [1, 1],
    mixing: 0,
    precision: 1
  };
  const fit = createFit(device, fixture, 1);
  try {
    // At zero, the first area's direction is 7/2. The objective exp(x) - 8x + x²/2
    // increases at x = 3.5 and decreases at x = 1.75. Area 1 stays at zero.
    const result = await fit.run();
    expect(result.status.iterationLimitReached).toBe(1);
    expect(result.status.iterationCount).toBe(1);
    expectMode(result, {
      structuredEffects: [0, 0],
      unstructuredEffects: [1.75, 0],
      logRelativeRisks: [1.75, 0],
      fittedCounts: [Math.exp(1.75), 1]
    });
  } finally {
    fit.destroy();
  }
});
