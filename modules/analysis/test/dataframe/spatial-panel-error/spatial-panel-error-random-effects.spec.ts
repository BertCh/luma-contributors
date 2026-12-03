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
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  CPUSpatialPanelErrorRandomEffectsMaximumLikelihoodOperation,
  GPUSpatialPanelErrorRandomEffectsMaximumLikelihood,
  GPUSpatialPanelErrorRandomEffectsMaximumLikelihoodOperation,
  GPU_PANEL_ERROR_RANDOM_EFFECTS_PARAMETER_LENGTH,
  GPU_PANEL_ERROR_RANDOM_EFFECTS_STATUS as STATUS,
  GPU_PANEL_ERROR_RANDOM_EFFECTS_SUMMARY as SUMMARY,
  GPU_PANEL_ERROR_RANDOM_EFFECTS_SUMMARY_LENGTH,
  getGPUSpatialPanelErrorRandomEffectsParameterValues,
  type SpatialPanelErrorRandomEffectsMaximumLikelihoodOperationProps
} from '../../../src/gpu-spatial-analysis/spatial-panel-error/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {
  ASYMMETRIC_FIXTURE,
  computePanelErrorProfileOracle,
  LAMBDA_SCALE_FIXTURE,
  POOLED_FIXTURE,
  TIME_CLUSTER_QUASI_DEMEANING_FIXTURE,
  type PanelErrorFixture,
  VARIANCE_COMPONENTS_FIXTURE
} from './spatial-panel-error-random-effects-oracle';

type PanelFrame = {
  parameters: Float32Array;
  response?: Float32Array;
  predictors?: Float32Array;
  weights?: Float32Array;
  offsets?: Uint32Array;
  complete?: number;
};

async function runPanelFrames(
  device: Device,
  fixture: PanelErrorFixture,
  frames: PanelFrame[],
  axis: 'entity' | 'time',
  maximumIterations = 5
) {
  const graph = new GPUCommandGraph(device, {id: 'panel-error-random-effects-test'});
  const parameters = new GPUParameterBuffer(device, {
    id: 'panel-parameters',
    format: 'float32',
    length: GPU_PANEL_ERROR_RANDOM_EFFECTS_PARAMETER_LENGTH
  });
  const buffers: Buffer[] = [];
  const input = <Format extends 'float32' | 'uint32'>(
    name: string,
    values: Float32Array | Uint32Array,
    format: Format
  ) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, values.length)};
  };
  const output = <Format extends 'float32' | 'uint32'>(
    name: string,
    length: number,
    format: Format
  ) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return {
      view: importGraphBuffer(graph, name, buffer, format, length),
      read: () => (format === 'float32' ? readFloat32(buffer, length) : readUint32(buffer, length))
    };
  };
  try {
    const predictors = input('predictors', fixture.predictors, 'float32');
    const response = input('response', fixture.response, 'float32');
    const offsets = input('offsets', fixture.offsets, 'uint32');
    const neighbors = input('neighbors', fixture.neighbors, 'uint32');
    const weights = input('weights', fixture.weights, 'float32');
    const complete = input('complete', Uint32Array.of(1), 'uint32');
    const side = fixture.predictorCount + 1;
    const coefficients = output('coefficients', side, 'float32');
    const summary = output('summary', GPU_PANEL_ERROR_RANDOM_EFFECTS_SUMMARY_LENGTH, 'float32');
    const residuals = output('residuals', fixture.response.length, 'float32');
    const covariance = output('covariance', side ** 2, 'float32');
    const covarianceValidity = output('covariance-validity', 1, 'uint32');
    const code = output('code', 1, 'uint32');
    const approximation = output('approximation', 1, 'uint32');
    const iterationCount = output('iteration-count', 1, 'uint32');
    const converged = output('converged', 1, 'uint32');
    const iterationLimitReached = output('iteration-limit-reached', 1, 'uint32');
    graph.add(
      new GPUSpatialPanelErrorRandomEffectsMaximumLikelihood({
        periodCount: fixture.periodCount,
        predictorCount: fixture.predictorCount,
        maximumIterations,
        predictors: predictors.view,
        response: response.view,
        weights: {
          offsets: offsets.view,
          neighbors: neighbors.view,
          weights: weights.view,
          status: {complete: complete.view}
        },
        parameters: parameters.importToGraph(graph),
        output: {
          coefficients: coefficients.view,
          summary: summary.view,
          residuals: residuals.view,
          clusteredCovariance: {axis, matrix: covariance.view, validity: covarianceValidity.view},
          status: {
            code: code.view,
            approximation: approximation.view,
            iterationCount: iterationCount.view,
            converged: converged.view,
            iterationLimitReached: iterationLimitReached.view
          }
        }
      })
    );
    const compiled = graph.compile();
    try {
      const results = [];
      for (const frame of frames) {
        parameters.write(frame.parameters);
        response.buffer.write(frame.response ?? fixture.response);
        predictors.buffer.write(frame.predictors ?? fixture.predictors);
        weights.buffer.write(frame.weights ?? fixture.weights);
        offsets.buffer.write(frame.offsets ?? fixture.offsets);
        complete.buffer.write(Uint32Array.of(frame.complete ?? 1));
        submitGraph(device, compiled, undefined);
        results.push({
          coefficients: await coefficients.read(),
          summary: await summary.read(),
          residuals: await residuals.read(),
          covariance: await covariance.read(),
          covarianceValidity: (await covarianceValidity.read())[0],
          code: (await code.read())[0],
          approximation: (await approximation.read())[0],
          iterationCount: (await iterationCount.read())[0],
          converged: (await converged.read())[0],
          iterationLimitReached: (await iterationLimitReached.read())[0]
        });
      }
      return results;
    } finally {
      compiled.destroy();
    }
  } finally {
    parameters.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}

function expectNear(actual: number, expected: number, absoluteTolerance: number) {
  expect(Number.isFinite(actual)).toBe(true);
  expect(Math.abs(actual - expected), `${actual} versus ${expected}`).toBeLessThanOrEqual(
    absoluteTolerance
  );
}

function expectVectorNear(actual: number[], expected: number[], absoluteTolerance: number) {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of expected.entries())
    expectNear(actual[index], value, absoluteTolerance);
}

it('recovers the hand-solvable variance components, refits at the zero boundary, and clears stale data on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const parameters = getGPUSpatialPanelErrorRandomEffectsParameterValues({
    maximumScaledLambda: 0,
    maximumVarianceRatio: 8
  });
  const base = {parameters};
  const zeroRatio = {
    parameters: getGPUSpatialPanelErrorRandomEffectsParameterValues({
      maximumScaledLambda: 0,
      maximumVarianceRatio: 0
    })
  };
  const [
    first,
    incomplete,
    pooled,
    invalidCSR,
    beforeData,
    invalidData,
    beforeParameters,
    invalidParameters,
    replay
  ] = await runPanelFrames(
    device,
    VARIANCE_COMPONENTS_FIXTURE,
    [
      base,
      {...base, complete: 0},
      zeroRatio,
      {...base, offsets: Uint32Array.of(0, 2, 1, 3, 4)},
      base,
      {...base, response: Float32Array.of(4, 6, 10, 12, 10, 12, 12, NaN)},
      base,
      {parameters: Float32Array.of(0.96, 2, 0.001)},
      base
    ],
    'entity'
  );
  expect(first).toMatchObject({
    code: STATUS.OK,
    approximation: 1,
    converged: 1,
    iterationLimitReached: 0,
    covarianceValidity: 1
  });
  expect(first.iterationCount).toBeGreaterThan(1);
  expect(first.iterationCount).toBeLessThan(5);
  expectNear(first.summary[SUMMARY.lambda], 0, 0);
  expectNear(first.summary[SUMMARY.varianceRatio], 2, 0.025);
  expectNear(first.summary[SUMMARY.innovationVariance], 2, 0.015);
  expectNear(first.summary[SUMMARY.randomEffectVariance], 4, 0.05);
  expect(first.summary[SUMMARY.boundary]).toBe(0);
  const oracle = computePanelErrorProfileOracle(VARIANCE_COMPONENTS_FIXTURE, 0, 2);
  expectVectorNear(first.coefficients, oracle.coefficients, 2e-4);
  expectVectorNear(first.residuals, oracle.residuals, 2e-4);
  expectVectorNear(first.covariance, oracle.clusteredCovariance, 2e-4);
  expectNear(first.summary[SUMMARY.logLikelihood], oracle.logLikelihood, 2e-4);

  expect(pooled).toMatchObject({code: STATUS.OK, iterationCount: 1, converged: 1});
  expect(pooled.summary[SUMMARY.varianceRatio]).toBe(0);
  expect(pooled.summary[SUMMARY.boundary]).toBe(2);
  expectNear(pooled.summary[SUMMARY.innovationVariance], 6, 2e-4);
  expectNear(
    pooled.summary[SUMMARY.logLikelihood],
    computePanelErrorProfileOracle(VARIANCE_COMPONENTS_FIXTURE, 0, 0).logLikelihood,
    2e-4
  );
  for (const [frame, code, work] of [
    [incomplete, STATUS.INCOMPLETE_WEIGHTS, 0],
    [invalidCSR, STATUS.INVALID_INPUT, 0],
    [invalidData, STATUS.NUMERICAL_FAILURE, 1],
    [invalidParameters, STATUS.INVALID_INPUT, 0]
  ] as const) {
    expect(frame).toMatchObject({
      code,
      iterationCount: work,
      converged: 0,
      approximation: 0,
      iterationLimitReached: 0,
      covarianceValidity: 0
    });
    for (const values of [frame.coefficients, frame.summary, frame.residuals, frame.covariance]) {
      expect(values.every(Number.isNaN)).toBe(true);
    }
  }
  expect(beforeData).toEqual(first);
  expect(beforeParameters).toEqual(first);
  expect(replay).toEqual(first);
});

it('matches the full asymmetric panel covariance and time-clustered GLS scores at a near-optimal fit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const [result] = await runPanelFrames(
    device,
    ASYMMETRIC_FIXTURE,
    [
      {
        parameters: getGPUSpatialPanelErrorRandomEffectsParameterValues({
          maximumScaledLambda: 0.8,
          maximumVarianceRatio: 16
        })
      }
    ],
    'time'
  );
  expect(result).toMatchObject({code: STATUS.OK, covarianceValidity: 1, converged: 1});
  const lambda = result.summary[SUMMARY.lambda];
  const ratio = result.summary[SUMMARY.varianceRatio];
  expect(Math.abs(lambda)).toBeLessThanOrEqual(Math.fround(0.8));
  expect(ratio).toBeGreaterThan(0);
  expect(ratio).toBeLessThanOrEqual(16);
  const oracle = computePanelErrorProfileOracle(ASYMMETRIC_FIXTURE, lambda, ratio, 'time');
  expectNear(result.summary[SUMMARY.innovationVariance], oracle.innovationVariance, 2e-4);
  expectNear(result.summary[SUMMARY.randomEffectVariance], ratio * oracle.innovationVariance, 8e-4);
  expectNear(result.summary[SUMMARY.logLikelihood], oracle.logLikelihood, 4e-4);
  expectVectorNear(result.coefficients, oracle.coefficients, 2e-4);
  expectVectorNear(result.residuals, oracle.residuals, 3e-4);
  expectVectorNear(result.covariance, oracle.clusteredCovariance, 3e-4);
  // Independently bracket the reported solution with a grid on the raw ratio axis.
  for (const scale of [-0.8, -0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8]) {
    for (const candidateRatio of [0, 0.25, 0.5, 1, 2, 4, 8, 16]) {
      const candidate = computePanelErrorProfileOracle(ASYMMETRIC_FIXTURE, scale, candidateRatio);
      expect(oracle.logLikelihood).toBeGreaterThanOrEqual(candidate.logLikelihood - 0.002);
    }
  }
});

it('publishes a usable one-iteration result and identifies the upper ratio boundary', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const parameters = getGPUSpatialPanelErrorRandomEffectsParameterValues({
    maximumScaledLambda: 0,
    maximumVarianceRatio: 0.5
  });
  const [result] = await runPanelFrames(
    device,
    VARIANCE_COMPONENTS_FIXTURE,
    [{parameters}],
    'entity',
    1
  );
  expect(result).toMatchObject({
    code: STATUS.OK,
    covarianceValidity: 1,
    approximation: 1,
    converged: 0,
    iterationCount: 1,
    iterationLimitReached: 1
  });
  expect(result.summary[SUMMARY.boundary]).toBe(4);
  expectNear(result.summary[SUMMARY.varianceRatio], 0.5, 2e-6);
  expectNear(
    result.summary[SUMMARY.logLikelihood],
    computePanelErrorProfileOracle(VARIANCE_COMPONENTS_FIXTURE, 0, 0.5).logLikelihood,
    2e-4
  );
});

it('fits the quasi-demeaning counterexample through both named graph operations', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = TIME_CLUSTER_QUASI_DEMEANING_FIXTURE;
  const parameters = getGPUSpatialPanelErrorRandomEffectsParameterValues({
    maximumScaledLambda: 0,
    maximumVarianceRatio: 2
  });
  const props: SpatialPanelErrorRandomEffectsMaximumLikelihoodOperationProps = {
    entityCount: 3,
    periodCount: 2,
    predictorCount: 1,
    predictors: 'predictors',
    response: 'response',
    parameters: 'parameters',
    weights: {
      offsets: 'offsets',
      neighbors: 'neighbors',
      weights: 'weights',
      status: {complete: 'complete'}
    },
    output: {
      coefficients: 'coefficients',
      summary: 'summary',
      residuals: 'residuals',
      clusteredCovariance: {axis: 'time', matrix: 'covariance', validity: 'covarianceValidity'},
      status: {
        code: 'code',
        converged: 'converged',
        iterationCount: 'iterationCount',
        iterationLimitReached: 'iterationLimitReached',
        approximation: 'approximation'
      }
    }
  };
  const outputs = [
    'coefficients',
    'summary',
    'residuals',
    'covariance',
    'covarianceValidity',
    'code',
    'converged',
    'iterationCount',
    'iterationLimitReached',
    'approximation'
  ];
  for (const complete of [1, 0]) {
    const inputs = {
      predictors: {format: 'float32', values: fixture.predictors},
      response: {format: 'float32', values: fixture.response},
      parameters: {format: 'float32', values: parameters},
      offsets: {format: 'uint32', values: fixture.offsets},
      neighbors: {format: 'uint32', values: fixture.neighbors},
      weights: {format: 'float32', values: fixture.weights},
      complete: {format: 'uint32', values: Uint32Array.of(complete)}
    } as const;
    const gpu = await runOperationGraph(device, {
      inputs,
      outputs,
      operations: [new GPUSpatialPanelErrorRandomEffectsMaximumLikelihoodOperation(props)]
    });
    const cpu = await runOperationGraph(device, {
      inputs,
      outputs,
      operations: [new CPUSpatialPanelErrorRandomEffectsMaximumLikelihoodOperation(props)]
    });
    for (const name of outputs.slice(4)) expect(gpu[name]).toEqual(cpu[name]);
    if (complete === 1) {
      const oracle = computePanelErrorProfileOracle(fixture, 0, 0.5, 'time');
      expect(gpu['code']).toEqual(Uint32Array.of(STATUS.OK));
      expect(gpu['covarianceValidity']).toEqual(Uint32Array.of(1));
      expectNear(gpu['summary'][SUMMARY.varianceRatio], 0.5, 0.005);
      expectNear(gpu['summary'][SUMMARY.innovationVariance], 2, 0.005);
      expectNear(gpu['covariance'][0], 1, 0.005);
      expectNear(cpu['covariance'][0], 1, 0.005);
      expectVectorNear(Array.from(gpu['coefficients']), oracle.coefficients, 2e-5);
      expectVectorNear(Array.from(gpu['residuals']), oracle.residuals, 2e-5);
      expectVectorNear(Array.from(gpu['covariance']), oracle.clusteredCovariance, 0.005);
      for (const name of outputs.slice(0, 4)) {
        expectVectorNear(Array.from(gpu[name]), Array.from(cpu[name]), 0.005);
      }
    } else {
      expect(gpu['code']).toEqual(Uint32Array.of(STATUS.INCOMPLETE_WEIGHTS));
      expect(gpu['covarianceValidity']).toEqual(Uint32Array.of(0));
      for (const name of outputs.slice(0, 4)) {
        expect(gpu[name].every(Number.isNaN)).toBe(true);
        expect(cpu[name].every(Number.isNaN)).toBe(true);
      }
    }
  }
});

it('profiles exactly represented small response residuals independently of response origin', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const parameters = getGPUSpatialPanelErrorRandomEffectsParameterValues({
    maximumScaledLambda: 0,
    maximumVarianceRatio: 0
  });
  const delta = 2 ** -20;
  const [original, shifted, excessive] = await runPanelFrames(
    device,
    POOLED_FIXTURE,
    [
      {parameters, response: Float32Array.of(-delta, delta, -delta, delta)},
      {parameters, response: Float32Array.of(1 - delta, 1 + delta, 1 - delta, 1 + delta)},
      {parameters, response: Float32Array.of(1e19, -1e19, 1e19, -1e19)}
    ],
    'entity'
  );
  expect(original.code).toBe(STATUS.OK);
  expect(shifted.code).toBe(STATUS.OK);
  expectNear(shifted.coefficients[0], 1, 1e-7);
  expectNear(shifted.coefficients[1], 0, 1e-7);
  expectVectorNear(shifted.residuals, [-delta, delta, -delta, delta], 1e-12);
  expectNear(shifted.summary[SUMMARY.innovationVariance], delta ** 2, 1e-17);
  expect(shifted.summary).toEqual(original.summary);
  expect(excessive).toMatchObject({
    code: STATUS.NUMERICAL_FAILURE,
    covarianceValidity: 0,
    iterationCount: 1
  });
  expect(excessive.summary.every(Number.isNaN)).toBe(true);
});

it('maps the fitted intercept and both covariance indices back to shifted predictor units', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const pooled = getGPUSpatialPanelErrorRandomEffectsParameterValues({
    maximumScaledLambda: 0,
    maximumVarianceRatio: 0
  });
  const [shiftedPooled] = await runPanelFrames(
    device,
    POOLED_FIXTURE,
    [
      {
        parameters: pooled,
        predictors: Float32Array.from(POOLED_FIXTURE.predictors, value => value + 1000)
      }
    ],
    'entity'
  );
  expect(shiftedPooled.code).toBe(STATUS.OK);
  expectVectorNear(shiftedPooled.coefficients, [-2000, 2], 0.002);
  expectVectorNear(shiftedPooled.residuals, [-1, 1, -1, 1], 2e-6);
  const fixture = VARIANCE_COMPONENTS_FIXTURE;
  const parameters = getGPUSpatialPanelErrorRandomEffectsParameterValues({
    maximumScaledLambda: 0,
    maximumVarianceRatio: 8
  });
  const [shiftedRandom] = await runPanelFrames(
    device,
    fixture,
    [
      {
        parameters,
        predictors: Float32Array.from(fixture.predictors, value => value + 1000)
      }
    ],
    'entity'
  );
  expect(shiftedRandom).toMatchObject({code: STATUS.OK, covarianceValidity: 1});
  expectVectorNear(shiftedRandom.coefficients, [-1990, 2], 0.002);
  expectNear(shiftedRandom.covariance[0], 251001.25, 0.6);
  expectNear(shiftedRandom.covariance[1], -250.5, 0.002);
  expectNear(shiftedRandom.covariance[2], -250.5, 0.002);
  expectNear(shiftedRandom.covariance[3], 0.25, 2e-5);
});

it('returns lambda in caller weight units while preserving the fit under weight rescaling', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = LAMBDA_SCALE_FIXTURE;
  const parameters = getGPUSpatialPanelErrorRandomEffectsParameterValues({
    maximumScaledLambda: 0.8,
    maximumVarianceRatio: 16
  });
  const [original, scaled] = await runPanelFrames(
    device,
    fixture,
    [{parameters}, {parameters, weights: Float32Array.from(fixture.weights, value => 4 * value)}],
    'entity'
  );
  expect(original).toMatchObject({code: STATUS.OK, covarianceValidity: 1});
  expect(scaled).toMatchObject({code: STATUS.OK, covarianceValidity: 1});
  expect(Math.abs(original.summary[SUMMARY.lambda])).toBeGreaterThan(0.05);
  expectNear(scaled.summary[SUMMARY.lambda], original.summary[SUMMARY.lambda] / 4, 2e-6);
  expectVectorNear(scaled.summary.slice(1), original.summary.slice(1), 2e-5);
  expectVectorNear(scaled.coefficients, original.coefficients, 2e-5);
  expectVectorNear(scaled.covariance, original.covariance, 2e-5);
});
