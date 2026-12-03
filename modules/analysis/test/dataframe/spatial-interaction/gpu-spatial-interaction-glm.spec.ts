// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUParameterBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUSpatialInteractionGLM,
  getGPUSpatialInteractionGLMParameterValues,
  type SpatialInteractionGLMFamily
} from '../../../src/dataframe-analysis/spatial-interaction/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  fitInteractionGLMOnCPU,
  INTERACTION_CELLS,
  INTERACTION_OFFSETS,
  type InteractionCell
} from './spatial-interaction-glm-oracle';

async function createFixture(
  cells: readonly InteractionCell[],
  family: SpatialInteractionGLMFamily,
  dispersion: number,
  maximumIterations = 48
) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let compiled: CompiledGPUCommandGraph | undefined;
  let parameterBuffer: GPUParameterBuffer<'float32'> | undefined;
  const pairCount = cells.length;
  const covariateCount = cells[0].covariates.length;
  const coefficientCount = covariateCount + 1;
  const byteOffset = 4;
  const floatSentinel = -123;
  const uintSentinel = 0xffffffff;
  const allocate = <Format extends 'uint32' | 'float32'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length + 1);
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    buffer.write(
      format === 'float32' ? Float32Array.of(floatSentinel) : Uint32Array.of(uintSentinel)
    );
    return {buffer, view: graph.createDataView(handle, {format, length, byteOffset})};
  };
  const destroy = () => {
    compiled?.destroy();
    parameterBuffer?.destroy();
    buffers.forEach(buffer => buffer.destroy());
  };
  try {
    const flows = allocate('flows', 'float32', pairCount);
    flows.buffer.write(new Float32Array(cells.map(cell => cell.flow)), byteOffset);
    const covariates = allocate('covariates', 'float32', pairCount * covariateCount);
    covariates.buffer.write(new Float32Array(cells.flatMap(cell => cell.covariates)), byteOffset);
    const offset = cells.some(cell => cell.offset !== undefined)
      ? allocate('offset', 'float32', pairCount)
      : undefined;
    offset?.buffer.write(new Float32Array(cells.map(cell => cell.offset ?? 0)), byteOffset);
    const pairState = cells.some(cell => cell.state !== undefined)
      ? allocate('pair-state', 'uint32', pairCount)
      : undefined;
    pairState?.buffer.write(new Uint32Array(cells.map(cell => cell.state ?? 1)), byteOffset);
    const parameters = new GPUParameterBuffer<'float32'>(device, {
      id: 'glm-parameters',
      format: 'float32',
      length: 3,
      values: Float32Array.of(
        floatSentinel,
        ...getGPUSpatialInteractionGLMParameterValues(family, {dispersion})
      )
    });
    parameterBuffer = parameters;
    const parameterView = graph.createDataView(parameters.importToGraph(graph).buffer, {
      format: 'float32',
      length: 2,
      byteOffset
    });

    const predictions = allocate('predictions', 'float32', pairCount + 1);
    const coefficients = allocate('coefficients', 'float32', coefficientCount + 1);
    const standardErrors = allocate('standard-errors', 'float32', coefficientCount + 1);
    for (const {buffer, view} of [predictions, coefficients, standardErrors]) {
      buffer.write(Float32Array.of(floatSentinel), view.byteOffset + (view.length - 1) * 4);
    }
    const validity = allocate('validity', 'uint32', 1);
    const validCount = allocate('valid-count', 'uint32', 1);
    const invalidCount = allocate('invalid-count', 'uint32', 1);
    const iterationCount = allocate('iteration-count', 'uint32', 1);
    const converged = allocate('converged', 'uint32', 1);
    const limitReached = allocate('iteration-limit', 'uint32', 1);
    graph.add(
      new GPUSpatialInteractionGLM({
        family,
        flows: flows.view,
        covariateCount,
        covariates: covariates.view,
        offset: offset?.view,
        pairState: pairState?.view,
        parameters: parameterView,
        maximumIterations,
        output: {
          predictions: predictions.view,
          coefficients: coefficients.view,
          coefficientStandardErrors: standardErrors.view,
          validity: validity.view,
          status: {
            validCount: validCount.view,
            invalidCount: invalidCount.view,
            iterationCount: iterationCount.view,
            converged: converged.view,
            iterationLimitReached: limitReached.view
          }
        }
      })
    );
    const execution = graph.compile();
    compiled = execution;

    const readResult = async (buffer: Buffer) => {
      const [prefix, ...values] = await readFloat32(buffer);
      expect(prefix).toBe(floatSentinel);
      expect(values.pop()).toBe(floatSentinel);
      return values;
    };
    const readStatus = async (buffer: Buffer) => {
      const [prefix, value] = await readUint32(buffer);
      expect(prefix).toBe(uintSentinel);
      return value;
    };
    return {
      destroy,
      writeFlows: (values: Float32Array) => flows.buffer.write(values, byteOffset),
      writeCovariates: (values: Float32Array) => covariates.buffer.write(values, byteOffset),
      writeParameters: (values: Float32Array) => parameters.write(values, 1),
      async run() {
        submitGraph(device, execution);
        const [
          predicted,
          fitted,
          uncertainty,
          valid,
          admitted,
          invalid,
          rounds,
          convergence,
          exhausted
        ] = await Promise.all([
          readResult(predictions.buffer),
          readResult(coefficients.buffer),
          readResult(standardErrors.buffer),
          readStatus(validity.buffer),
          readStatus(validCount.buffer),
          readStatus(invalidCount.buffer),
          readStatus(iterationCount.buffer),
          readStatus(converged.buffer),
          readStatus(limitReached.buffer)
        ]);
        return {
          predictions: predicted,
          coefficients: fitted,
          standardErrors: uncertainty,
          valid,
          admitted,
          invalid,
          rounds,
          convergence,
          exhausted
        };
      }
    };
  } catch (error) {
    destroy();
    throw error;
  }
}

function expectNear(result: readonly number[], expected: readonly number[], tolerance: number) {
  expect(result).toHaveLength(expected.length);
  for (const [index, value] of expected.entries()) {
    if (Number.isNaN(value)) {
      expect(result[index]).toBeNaN();
    } else {
      expect(Number.isFinite(result[index])).toBe(true);
      expect(Math.abs(result[index] - value)).toBeLessThanOrEqual(
        tolerance * Math.max(1, Math.abs(value))
      );
    }
  }
}

it.each([
  'poisson',
  'negative-binomial'
] as const)('fits two covariates and publishes final Fisher standard errors for %s across tree levels', async family => {
  const dispersion = family === 'poisson' ? 0 : 0.5;
  const cells = Array.from({length: 65}, () => INTERACTION_CELLS).flat();
  cells.push(
    {flow: 0, covariates: [NaN, NaN], state: 0},
    {flow: NaN, covariates: [NaN, NaN], state: 2}
  );
  const reference = fitInteractionGLMOnCPU(cells, dispersion);
  const fixture = await createFixture(cells, family, dispersion);
  try {
    const result = await fixture.run();
    expect(result).toMatchObject({
      valid: 1,
      admitted: 260,
      invalid: 0,
      convergence: 1,
      exhausted: 0
    });
    expect(result.rounds).toBeGreaterThan(1);
    expect(result.rounds).toBeLessThan(48);
    expectNear(result.predictions, reference.predictions, 8e-5);
    expectNear(result.coefficients, reference.coefficients, 8e-5);
    expectNear(result.standardErrors, reference.standardErrors, 8e-5);
    expect(result.predictions[260]).toBe(0);
    if (family === 'negative-binomial') {
      fixture.writeParameters(getGPUSpatialInteractionGLMParameterValues(family, {dispersion: 1}));
      const replay = await fixture.run();
      const refit = fitInteractionGLMOnCPU(cells, 1);
      expect(replay).toMatchObject({valid: 1, convergence: 1, exhausted: 0});
      expectNear(replay.coefficients, refit.coefficients, 8e-5);
      expectNear(replay.standardErrors, refit.standardErrors, 8e-5);
      expect(Math.abs(replay.coefficients[0] - result.coefficients[0])).toBeGreaterThan(0.05);
    }
  } finally {
    fixture.destroy();
  }
});

it('uses offsets, includes observed zeros, and clears stale fits on replay', async () => {
  const fixture = await createFixture(INTERACTION_OFFSETS, 'poisson', 0);
  try {
    const first = await fixture.run();
    const reference = fitInteractionGLMOnCPU(INTERACTION_OFFSETS);
    expect(first).toMatchObject({valid: 1, admitted: 5, invalid: 0, convergence: 1, exhausted: 0});
    expectNear(first.predictions, [4, 4, 6, 24, 4], 8e-5);
    expectNear(first.standardErrors, reference.standardErrors, 8e-5);

    fixture.writeFlows(Float32Array.of(8, 4, 6, 24, 0.5));
    const malformed = await fixture.run();
    expect(malformed).toMatchObject({
      valid: 0,
      admitted: 4,
      invalid: 1,
      rounds: 0,
      convergence: 0,
      exhausted: 0
    });
    expect(malformed.coefficients.every(Number.isNaN)).toBe(true);
    expect(malformed.standardErrors.every(Number.isNaN)).toBe(true);
    expect(malformed.predictions.every(Number.isNaN)).toBe(true);

    fixture.writeFlows(Float32Array.of(0, 0, 0, 0, 0));
    const noMass = await fixture.run();
    expect(noMass).toMatchObject({
      valid: 0,
      admitted: 5,
      invalid: 0,
      rounds: 0,
      convergence: 0,
      exhausted: 0
    });

    fixture.writeFlows(Float32Array.of(8, 4, 6, 24, 0));
    fixture.writeParameters(Float32Array.of(NaN, 0));
    expect(await fixture.run()).toMatchObject({valid: 0, admitted: 5, invalid: 0, rounds: 0});

    fixture.writeParameters(getGPUSpatialInteractionGLMParameterValues('poisson'));
    const restored = await fixture.run();
    expect(restored).toMatchObject({valid: 1, convergence: 1});
    expectNear(restored.coefficients, first.coefficients, 1e-6);
  } finally {
    fixture.destroy();
  }
});

it('publishes the current iterate on a budget exit and withholds uncertainty', async () => {
  for (const budget of [0, 1]) {
    const fixture = await createFixture(INTERACTION_CELLS, 'poisson', 0, budget);
    try {
      const result = await fixture.run();
      expect(result).toMatchObject({
        valid: 1,
        admitted: 4,
        rounds: budget,
        convergence: 0,
        exhausted: 1
      });
      expect(result.standardErrors.every(Number.isNaN)).toBe(true);
      if (budget === 0) {
        expectNear(result.coefficients, [Math.log(6.5), 0, 0], 1e-6);
        expectNear(result.predictions, [6.5, 6.5, 6.5, 6.5], 1e-6);
      } else {
        // At mu=6.5 the Fisher step gives slopes 14/13 and 16/13. The summed
        // intercept-and-slopes change is 15/13, so the half-log-unit bound scales by 13/30.
        expectNear(result.coefficients, [Math.log(6.5) - 0.5, 14 / 30, 16 / 30], 1e-5);
      }
    } finally {
      fixture.destroy();
    }
  }
});

it('withholds convergence and uncertainty for separated Poisson cells', async () => {
  const cells = [
    {flow: 0, covariates: [-1]},
    {flow: 0, covariates: [-1]},
    {flow: 2, covariates: [1]},
    {flow: 2, covariates: [1]}
  ];
  const fixture = await createFixture(cells, 'poisson', 0, 8);
  try {
    fixture.writeParameters(
      getGPUSpatialInteractionGLMParameterValues('poisson', {tolerance: 1e-3})
    );
    const bounded = await fixture.run();
    // The positive group can stay at 2 while the zero group falls toward zero indefinitely.
    expect(bounded).toMatchObject({valid: 1, admitted: 4, rounds: 8, convergence: 0, exhausted: 1});
    expect(bounded.predictions[0]).toBeGreaterThan(0);
    expect(bounded.predictions[0]).toBeLessThan(0.1);
    expect(bounded.standardErrors).toEqual([NaN, NaN]);

    // An untyped parameter upload must also reject the old tolerance of one.
    fixture.writeParameters(Float32Array.of(1, 0));
    const invalidTolerance = await fixture.run();
    expect(invalidTolerance).toMatchObject({
      valid: 0,
      admitted: 4,
      rounds: 0,
      convergence: 0,
      exhausted: 0
    });
    expect(invalidTolerance.standardErrors).toEqual([NaN, NaN]);
  } finally {
    fixture.destroy();
  }
});

it('starts inside the log-mean range when the mass-based intercept is infeasible', async () => {
  const fixture = await createFixture(
    [
      {flow: 1, covariates: [1], offset: -31},
      {flow: 1, covariates: [0], offset: 31},
      {flow: NaN, covariates: [NaN], offset: -60, state: 2}
    ],
    'poisson',
    0,
    1
  );
  try {
    const result = await fixture.run();
    expect(result).toMatchObject({
      valid: 1,
      admitted: 2,
      invalid: 0,
      rounds: 1,
      convergence: 0,
      exhausted: 1
    });
    // Clamp the initial intercept to -29, giving log means [-60, 2]. The first cell
    // alone controls the half-unit step bound. The intercept change rounds to zero.
    expectNear(result.coefficients, [-29, 0.5], 1e-5);
    expect(Math.log(result.predictions[0])).toBeCloseTo(-59.5, 3);
    expectNear([result.predictions[1]], [Math.exp(2)], 1e-5);
    expect(result.predictions[2]).toBeNaN();
    expect(result.standardErrors).toEqual([NaN, NaN]);
  } finally {
    fixture.destroy();
  }
});

it('damps the first round by the sole largest step in row 256', async () => {
  const cells = Array.from({length: 256}, (_, row) => ({
    flow: 1,
    covariates: [row % 2 === 0 ? -1 : 1]
  }));
  cells.push({flow: 258, covariates: [2]});
  const fixture = await createFixture(cells, 'poisson', 0, 1);
  try {
    const result = await fixture.run();
    expect(result).toMatchObject({
      valid: 1,
      admitted: 257,
      rounds: 1,
      convergence: 0,
      exhausted: 1
    });
    // The initial mean is 2. The intercept score vanishes, so the direction satisfies
    // 257 * interceptChange + 2 * slopeChange = 0. Row 256 has |x - 2/257| = 512/257,
    // larger than either value in tile zero. Capping its change at 1/2 gives these coefficients.
    expectNear(result.coefficients, [Math.log(2) - 1 / 512, 257 / 1024], 1e-5);
    expectNear([result.predictions[256]], [2 * Math.exp(0.5)], 1e-5);
  } finally {
    fixture.destroy();
  }
});

it('admits the covariate endpoints and rejects extreme magnitudes before forming products', async () => {
  const fixture = await createFixture(
    [
      {flow: 1, covariates: [-1024]},
      {flow: 1, covariates: [1024]}
    ],
    'poisson',
    0,
    1
  );
  try {
    const accepted = await fixture.run();
    expect(accepted).toMatchObject({valid: 1, admitted: 2, invalid: 0, rounds: 1, convergence: 1});
    expect(accepted.standardErrors[1]).toBeCloseTo(Math.SQRT1_2 / 1024, 8);

    fixture.writeCovariates(Float32Array.of(-(2 ** 65), 2 ** 65));
    const refused = await fixture.run();
    expect(refused).toMatchObject({valid: 0, admitted: 0, invalid: 2, rounds: 0, convergence: 0});
    expect(refused.standardErrors).toEqual([NaN, NaN]);
  } finally {
    fixture.destroy();
  }
});

it('rejects an unidentified design and fits the maximum covariate count', async () => {
  const collinear = INTERACTION_CELLS.map(cell => ({
    ...cell,
    covariates: [cell.covariates[0], cell.covariates[0]]
  }));
  const singular = await createFixture(collinear, 'poisson', 0);
  try {
    const result = await singular.run();
    expect(result).toMatchObject({
      valid: 0,
      admitted: 4,
      invalid: 0,
      rounds: 1,
      convergence: 0,
      exhausted: 0
    });
    expect(result.standardErrors.every(Number.isNaN)).toBe(true);
  } finally {
    singular.destroy();
  }
  const full = Array.from({length: 9}, (_, row) => ({
    flow: row + 2,
    covariates: Array.from({length: 8}, (_, column) => Number(row === column + 1))
  }));
  const maximal = await createFixture(full, 'poisson', 0);
  try {
    const result = await maximal.run();
    const reference = fitInteractionGLMOnCPU(full);
    expect(result).toMatchObject({valid: 1, admitted: 9, invalid: 0, convergence: 1, exhausted: 0});
    expectNear(
      result.predictions,
      full.map(cell => cell.flow),
      8e-5
    );
    expectNear(result.coefficients, reference.coefficients, 8e-5);
    expectNear(result.standardErrors, reference.standardErrors, 8e-5);
  } finally {
    maximal.destroy();
  }
});
