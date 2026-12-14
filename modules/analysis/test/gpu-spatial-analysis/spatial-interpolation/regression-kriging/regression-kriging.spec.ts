// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import meusePositionsUrl from '../../../../../../examples/deck/spatial-analysis-showcase/public/data/meuse-validation/samplePositionRD.bin?url';
import meuseDistanceUrl from '../../../../../../examples/deck/spatial-analysis-showcase/public/data/meuse-validation/sampleDist.bin?url';
import meuseLogZincUrl from '../../../../../../examples/deck/spatial-analysis-showcase/public/data/meuse-validation/logZinc.bin?url';
import {importGraphBuffer} from '../../../../src/analysis-core/kernels/gpu-contributor-utils';
import {getGPUVariogramParameterValues} from '../../../../src/dataframe-analysis/pair-statistics/variogram-parameters';
import {
  addRegressionKrigingRecipe,
  GPU_REGRESSION_KRIGING_STATUS,
  type GPURegressionKrigingRecipeProps
} from '../../../../src/gpu-spatial-analysis/spatial-interpolation/regression-kriging/index';
import {
  createRegressionKrigingModelNode,
  createRegressionKrigingPredictionNode
} from '../../../../src/gpu-spatial-analysis/spatial-interpolation/regression-kriging/regression-kriging-kernels';
import {createInputBuffer, submitGraph} from '../../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../../utils/require-test-device';
import {createPaddedQueryFixture} from '../../linear-referencing/gpu-linear-referencing-chunks.test-utils';
import {
  MEUSE_FROZEN,
  MEUSE_MODEL,
  MEUSE_ORIGIN,
  MEUSE_QUERIES,
  MEUSE_SAMPLE_COUNT,
  predictRegressionKrigingReference,
  PURE_TREND_LIMIT,
  PURE_TREND_SAMPLES,
  RAMP_FROZEN,
  RAMP_MODEL,
  RAMP_QUERIES,
  RAMP_SAMPLES,
  type Query,
  type Sample
} from './regression-kriging-reference';

function expectNear(actual: number, expected: number, tolerance: number) {
  expect(Number.isFinite(actual)).toBe(true);
  expect(Math.abs(actual - expected)).toBeLessThanOrEqual(tolerance);
}

it('fits the residual ramp, invalidates stale outputs, and recovers on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  const {graph, input, output, read} = fixture;
  const samples: readonly Sample[] = [
    ...RAMP_SAMPLES,
    {position: [0.5, 0], predictor: 200, response: 999, keep: false},
    {position: [NaN, 0], predictor: -200, response: -999}
  ];
  const queries: readonly Query[] = [
    ...RAMP_QUERIES,
    {position: [NaN, 0], predictor: 2},
    {position: [2.25, 0], predictor: NaN}
  ];
  const initialResponse = Float32Array.from(samples, ({response}) => response);
  const bounds = [-1, -1, 4, 1] as const;
  const normalParameters = getGPUVariogramParameterValues({bounds, maximumDistance: 3.5});
  const responseBuffer = createInputBuffer(device, initialResponse);
  const parameterBuffer = createInputBuffer(device, normalParameters);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const prediction = output('prediction', 'float32', queries.length + 1);
    const variance = output('variance', 'float32', queries.length + 1);
    const validity = output('validity', 'uint32', queries.length + 1);
    const fittedVariogram = output('fitted-variogram', 'float32x4', 1);
    const code = output('model-code', 'uint32', 1);
    const predictionTail = (await read(prediction)).at(-1);
    const varianceTail = (await read(variance)).at(-1);
    addRegressionKrigingRecipe(graph, {
      positions: input(
        'positions',
        'float32x2',
        Float32Array.from(samples.flatMap(({position}) => [...position]))
      ),
      predictors: input(
        'predictors',
        'float32',
        Float32Array.from(samples, ({predictor}) => predictor)
      ),
      observations: importGraphBuffer(graph, 'response', responseBuffer, 'float32', samples.length),
      mask: input(
        'mask',
        'uint32',
        Uint32Array.from(samples, ({keep}) => Number(keep !== false))
      ),
      queries: input(
        'queries',
        'float32x2',
        Float32Array.from(queries.flatMap(({position}) => [...position]))
      ),
      queryPredictors: input(
        'query-predictors',
        'float32',
        Float32Array.from(queries, ({predictor}) => predictor)
      ),
      predictorCount: 1,
      covariance: importGraphBuffer(
        graph,
        'variogram-parameters',
        parameterBuffer,
        'float32',
        normalParameters.length
      ),
      gridSize: [2, 2],
      lagCount: 3,
      weighting: 'none',
      rangeSteps: 3,
      maximumIterations: 0,
      neighborCount: 2,
      output: {values: prediction, variance, validity, fittedVariogram, status: {code}}
    });
    compiled = graph.compile();
    const executable = compiled;
    const reference = predictRegressionKrigingReference(samples, queries, RAMP_MODEL);
    const readResult = async () => {
      const [values, variances, flags, codes] = await Promise.all([
        read(prediction),
        read(variance),
        read(validity),
        read(code)
      ]);
      expect(values.at(-1)).toBe(predictionTail);
      expect(variances.at(-1)).toBe(varianceTail);
      expect(flags.at(-1)).toBe(0xa5a5a5a5);
      return {values, variances, flags: flags.slice(0, queries.length), code: codes[0]};
    };
    const spatial = await fixture.submitTwice(executable, readResult);
    expect(spatial.code).toBe(GPU_REGRESSION_KRIGING_STATUS.success);
    expect(spatial.flags).toEqual([1, 1, 1, 0, 0]);
    for (const [index, frozen] of RAMP_FROZEN.entries()) {
      expectNear(spatial.values[index], reference[index].prediction, 3e-4);
      expectNear(spatial.variances[index], reference[index].variance, 3e-4);
      expectNear(spatial.values[index], frozen.prediction, 3e-4);
      expectNear(spatial.variances[index], frozen.variance, 3e-4);
    }
    for (const index of [3, 4]) {
      expect(spatial.values[index]).toBeNaN();
      expect(spatial.variances[index]).toBeNaN();
    }
    const [nugget, sill, range] = await read(fittedVariogram);
    expectNear(nugget, RAMP_MODEL.nugget, 2e-5);
    expectNear(sill, RAMP_MODEL.sill, 3e-4);
    expectNear(range, RAMP_MODEL.range, 3e-4);

    parameterBuffer.write(getGPUVariogramParameterValues({bounds, maximumDistance: 1.25}));
    submitGraph(device, executable, undefined);
    const unusableFit = await readResult();
    expect(unusableFit.code).toBe(GPU_REGRESSION_KRIGING_STATUS.invalidResidualModel);
    expect(unusableFit.flags).toEqual([0, 0, 0, 0, 0]);
    expect(unusableFit.values.slice(0, 5).every(Number.isNaN)).toBe(true);
    expect(unusableFit.variances.slice(0, 5).every(Number.isNaN)).toBe(true);

    // Same sparse empirical bins, but every eligible residual is now exactly zero.
    const pureResponse = initialResponse.slice();
    pureResponse.set(Float32Array.from(PURE_TREND_SAMPLES, ({response}) => response));
    responseBuffer.write(pureResponse);
    submitGraph(device, executable, undefined);
    const pure = await readResult();
    expect(pure.code).toBe(GPU_REGRESSION_KRIGING_STATUS.success);
    expect(pure.flags).toEqual([1, 1, 1, 0, 0]);
    expect(pure.values.slice(0, 5)).toEqual([...PURE_TREND_LIMIT.predictions, NaN, NaN]);
    expect(pure.variances.slice(0, 5)).toEqual([0, 0, 0, NaN, NaN]);

    responseBuffer.write(new Float32Array(samples.length).fill(NaN));
    submitGraph(device, executable, undefined);
    const failedTrend = await readResult();
    expect(failedTrend.code).toBe(GPU_REGRESSION_KRIGING_STATUS.trendFailure);
    expect(failedTrend.flags).toEqual([0, 0, 0, 0, 0]);
    expect(failedTrend.values.slice(0, 5).every(Number.isNaN)).toBe(true);
    expect(failedTrend.variances.slice(0, 5).every(Number.isNaN)).toBe(true);

    responseBuffer.write(initialResponse);
    parameterBuffer.write(normalParameters);
    submitGraph(device, executable, undefined);
    expect(await readResult()).toEqual(spatial);
  } finally {
    compiled?.destroy();
    responseBuffer.destroy();
    parameterBuffer.destroy();
    fixture.destroy();
  }
});

function addLineFixture(
  fixture: ReturnType<typeof createPaddedQueryFixture>,
  props: {
    samples: readonly number[];
    queries: readonly number[];
    predictors: readonly number[];
    queryPredictors: readonly number[];
    observations: GraphDataView<'float32'>;
    predictorCount: number;
    lagCount: number;
    model?: GPURegressionKrigingRecipeProps['model'];
  }
) {
  const {graph, input, output} = fixture;
  const prediction = output('prediction', 'float32', props.queries.length);
  const variance = output('variance', 'float32', props.queries.length);
  const validity = output('validity', 'uint32', props.queries.length);
  const code = output('model-code', 'uint32', 1);
  const fittedVariogram = output('fitted-variogram', 'float32x4', 1);
  const recipe = addRegressionKrigingRecipe(graph, {
    positions: input(
      'positions',
      'float32x2',
      Float32Array.from(props.samples.flatMap(east => [east, 0]))
    ),
    queries: input(
      'queries',
      'float32x2',
      Float32Array.from(props.queries.flatMap(east => [east, 0]))
    ),
    predictors: input('predictors', 'float32', Float32Array.from(props.predictors)),
    queryPredictors: input('query-predictors', 'float32', Float32Array.from(props.queryPredictors)),
    observations: props.observations,
    predictorCount: props.predictorCount,
    covariance: input(
      'variogram-parameters',
      'float32',
      getGPUVariogramParameterValues({
        bounds: [-1, -1, 4, 1],
        maximumDistance: 3.5
      })
    ),
    gridSize: [2, 2],
    lagCount: props.lagCount,
    model: props.model,
    weighting: 'none',
    rangeSteps: 3,
    maximumIterations: 0,
    neighborCount: 1,
    output: {values: prediction, variance, validity, fittedVariogram, status: {code}}
  });
  return {recipe, prediction, variance, validity, code, fittedVariogram};
}

it('returns the original response at a noiseless hit only when the drift matches', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  const {graph, input, read} = fixture;
  const originalResponse = 2 ** -26;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const result = addLineFixture(fixture, {
      samples: [0, 1, 2, 3],
      queries: [-0, 0],
      predictors: [-1, 1, 1, -1],
      queryPredictors: [-1, 1],
      observations: input('response', 'float32', new Float32Array([originalResponse, 6, 8, 6])),
      predictorCount: 1,
      lagCount: 3
    });
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    expect(await read(result.code)).toEqual([GPU_REGRESSION_KRIGING_STATUS.success]);
    expect(await read(result.validity)).toEqual([1, 1]);
    const [matchingDrift, differentDrift] = await read(result.prediction);
    // The first stored trend and residual round to 3 and -3.
    expect(matchingDrift).toBe(originalResponse);
    expectNear(differentDrift, 4, 2e-5);
    const [matchingVariance, differentVariance] = await read(result.variance);
    expect(matchingVariance).toBe(0);
    expectNear(differentVariance, 0, 2e-5);
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});

it('certifies an exact 1/7 trend but rejects a noncollinear response with one bin', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  const {graph, output, read} = fixture;
  const pureResponse = new Float32Array([-7, -1, 1, 7]);
  const responseBuffer = createInputBuffer(device, pureResponse);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const result = addLineFixture(fixture, {
      samples: [0, 1, 2, 3],
      queries: [0.5, 3.5],
      predictors: [-49, -7, 7, 49],
      queryPredictors: [14, -21],
      observations: importGraphBuffer(graph, 'response', responseBuffer, 'float32', 4),
      predictorCount: 1,
      lagCount: 1
    });
    const approximation = output('approximation', 'uint32', 1);
    const approximationSource = result.recipe.status.stages.find(
      stage => stage.stage === 'residual-model'
    )?.status.approximation;
    if (!approximationSource) throw new Error('Missing residual-model approximation status');
    graph.add(
      new GPUReduction({input: approximationSource, output: approximation, operation: 'sum'})
    );
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    expect(await read(result.code)).toEqual([GPU_REGRESSION_KRIGING_STATUS.success]);
    expect(await read(approximation)).toEqual([1]);
    expect(await read(result.validity)).toEqual([1, 1]);
    const [first, second] = await read(result.prediction);
    expectNear(first, 2, 3e-6);
    expectNear(second, -3, 3e-6);
    expect(await read(result.variance)).toEqual([0, 0]);

    // The perturbation breaks collinearity of the original predictor-response rows.
    responseBuffer.write(new Float32Array([-7, -1, 1, 7 + 2 ** -15]));
    submitGraph(device, compiled, undefined);
    expect(await read(result.code)).toEqual([GPU_REGRESSION_KRIGING_STATUS.invalidResidualModel]);
    expect(await read(approximation)).toEqual([0]);
    expect(await read(result.validity)).toEqual([0, 0]);
    expect(await read(result.prediction)).toEqual([NaN, NaN]);
    expect(await read(result.variance)).toEqual([NaN, NaN]);
  } finally {
    compiled?.destroy();
    responseBuffer.destroy();
    fixture.destroy();
  }
});

it('leaves variance invalid for resolved residuals with or without a large response offset', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  const {graph, read} = fixture;
  const centeredResponse = [-0.5, 0.5, -0.5, 0.5];
  const shiftedResponse = Float32Array.from(centeredResponse, value => 1_000_000 + value);
  const responseBuffer = createInputBuffer(device, shiftedResponse);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const result = addLineFixture(fixture, {
      samples: [0, 1, 2, 3],
      queries: [0.5],
      predictors: [-1, 1, 1, -1],
      queryPredictors: [0],
      observations: importGraphBuffer(graph, 'response', responseBuffer, 'float32', 4),
      predictorCount: 1,
      lagCount: 1
    });
    compiled = graph.compile();
    // Both frames have slope zero and residuals of exactly ±0.5. For the shifted frame,
    // the former 2^-20 * abs(response) bound was about 0.95 and masked this variation.
    for (const response of [shiftedResponse, Float32Array.from(centeredResponse)]) {
      responseBuffer.write(response);
      submitGraph(device, compiled, undefined);
      expect(await read(result.code)).toEqual([GPU_REGRESSION_KRIGING_STATUS.invalidResidualModel]);
      expect(await read(result.validity)).toEqual([0]);
      expect(await read(result.prediction)).toEqual([NaN]);
      expect(await read(result.variance)).toEqual([NaN]);
    }
  } finally {
    compiled?.destroy();
    responseBuffer.destroy();
    fixture.destroy();
  }
});

it('applies Gaussian residual kriging to two unequal slopes with packed predictor rows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  const {graph, input, read} = fixture;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const result = addLineFixture(fixture, {
      samples: [0, 2, 3, 1],
      queries: [0.5, 3.5],
      predictors: [1, 1, 1, -1, -1, 1, -1, -1],
      queryPredictors: [3, -2, -2, 4],
      observations: input('response', 'float32', new Float32Array([7, 11, 1, 9])),
      predictorCount: 2,
      lagCount: 3,
      model: 'gaussian'
    });
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    expect(await read(result.code)).toEqual([GPU_REGRESSION_KRIGING_STATUS.success]);
    expect(await read(result.validity)).toEqual([1, 1]);
    // OLS is 7 + 2*first - 3*second, so the two query trends are 19 and -9.
    // Spatial residuals [1, 1, -1, -1] give bins [2/3, 2, 2] at lags [1, 2, 3].
    // The lower initial golden-section point wins the unweighted Gaussian fit.
    const range = 2.240517616016502;
    const sill = 2.035036656443951;
    const [fittedNugget, fittedSill, fittedRange] = await read(result.fittedVariogram);
    expectNear(fittedNugget, 0, 2e-5);
    expectNear(fittedSill, sill, 2e-5);
    expectNear(fittedRange, range, 2e-5);
    // Each site is 0.5 from its retained neighbor, whose residual is +1 or -1.
    const weight = Math.exp(-3 * (0.5 / range) ** 2);
    const [first, second] = await read(result.prediction);
    expectNear(first, 19 + weight, 3e-5);
    expectNear(second, -9 - weight, 3e-5);
    for (const value of await read(result.variance))
      expectNear(value, sill * (1 - weight ** 2), 3e-5);
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});

it('suppresses a usable fitted model on empirical overflow and recovers when the flag clears', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  const {graph, input, output, read} = fixture;
  const overflowBuffer = createInputBuffer(device, new Uint32Array([1]));
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const empiricalOverflow = importGraphBuffer(graph, 'overflow', overflowBuffer, 'uint32', 1);
    const localParameters = output('parameters', 'float32', 8);
    const residualModelCode = output('model-code', 'uint32', 1);
    const approximation = output('approximation', 'uint32', 1);
    graph.add(
      createRegressionKrigingModelNode(graph, 'adapt-model', 0, {
        // Successful OLS with material residuals and a usable model.
        trendEvidence: input('trend-evidence', 'uint32x2', new Uint32Array([0, 0])),
        empiricalOverflow,
        fitCode: input('fit-code', 'uint32', new Uint32Array([0])),
        fittedVariogram: input('fit', 'float32x4', new Float32Array([1, 2, 4, 0])),
        localParameters,
        residualModelCode,
        approximation
      })
    );
    const prediction = output('prediction', 'float32', 1);
    const variance = output('variance', 'float32', 1);
    const validity = output('validity', 'uint32', 1);
    graph.add(
      createRegressionKrigingPredictionNode(
        graph,
        'publish',
        {
          trend: input('trend', 'float32x2', new Float32Array([10, NaN])),
          kriging: input('kriging', 'float32x4', new Float32Array([2, 1, 1, 1])),
          krigingCode: input('kriging-code', 'uint32', new Uint32Array([0])),
          localParameters,
          residualModelCode
        },
        {values: prediction, variance, validity}
      )
    );
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    expect(await read(residualModelCode)).toEqual([
      GPU_REGRESSION_KRIGING_STATUS.variogramOverflow
    ]);
    expect((await read(localParameters))[0]).toBe(0);
    expect(await read(approximation)).toEqual([0]);
    expect(await read(validity)).toEqual([0]);
    expect(await read(prediction)).toEqual([NaN]);
    expect(await read(variance)).toEqual([NaN]);

    overflowBuffer.write(new Uint32Array([0]));
    submitGraph(device, compiled, undefined);
    expect(await read(residualModelCode)).toEqual([GPU_REGRESSION_KRIGING_STATUS.success]);
    expect(await read(localParameters)).toEqual([3, 0, 0, 0, 0, 1, 2, 4]);
    expect(await read(validity)).toEqual([1]);
    expect(await read(prediction)).toEqual([12]);
    expect(await read(variance)).toEqual([1]);
  } finally {
    compiled?.destroy();
    overflowBuffer.destroy();
    fixture.destroy();
  }
});

async function readMeusePrefix(url: string, length: number): Promise<Float32Array> {
  const response = await fetch(url);
  expect(response.ok).toBe(true);
  const bytes = new DataView(await response.arrayBuffer());
  expect(bytes.byteLength).toBeGreaterThanOrEqual(length * 4);
  return Float32Array.from({length}, (_, index) => bytes.getFloat32(index * 4, true));
}

it('matches fixed-trend simple kriging for a Meuse subset in its projected coordinates', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // sp 2.2-4 Meuse field data: Ruud van Rijn and Mathieu Rikken, compiled by Edzer
  // Pebesma. Reuse the showcase binaries and their README/THIRD-PARTY-DATA attribution.
  const sampleCount = MEUSE_SAMPLE_COUNT;
  const [positions, predictors, response] = await Promise.all([
    readMeusePrefix(meusePositionsUrl, sampleCount * 2),
    readMeusePrefix(meuseDistanceUrl, sampleCount),
    readMeusePrefix(meuseLogZincUrl, sampleCount)
  ]);
  const samples: Sample[] = Array.from({length: sampleCount}, (_, index) => {
    positions[index * 2] -= MEUSE_ORIGIN[0];
    positions[index * 2 + 1] -= MEUSE_ORIGIN[1];
    return {
      position: [positions[index * 2], positions[index * 2 + 1]],
      predictor: predictors[index],
      response: response[index]
    };
  });
  const queries = MEUSE_QUERIES;
  const fixture = createPaddedQueryFixture(device);
  const {graph, input, output, read} = fixture;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const prediction = output('prediction', 'float32', queries.length);
    const variance = output('variance', 'float32', queries.length);
    const validity = output('validity', 'uint32', queries.length);
    const fittedVariogram = output('fitted-variogram', 'float32x4', 1);
    const code = output('model-code', 'uint32', 1);
    addRegressionKrigingRecipe(graph, {
      positions: input('positions', 'float32x2', positions),
      predictors: input('predictors', 'float32', predictors),
      observations: input('response', 'float32', response),
      queries: input(
        'queries',
        'float32x2',
        Float32Array.from(queries.flatMap(({position}) => [...position]))
      ),
      queryPredictors: input(
        'query-predictors',
        'float32',
        Float32Array.from(queries, ({predictor}) => predictor)
      ),
      predictorCount: 1,
      covariance: input(
        'variogram-parameters',
        'float32',
        getGPUVariogramParameterValues({
          bounds: [0, 0, 400, 650],
          maximumDistance: 550
        })
      ),
      gridSize: [4, 4],
      lagCount: 5,
      weighting: 'none',
      rangeSteps: 3,
      maximumIterations: 0,
      neighborCount: 2,
      output: {values: prediction, variance, validity, fittedVariogram, status: {code}}
    });
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    const [values, variances, flags, fitted, codes] = await Promise.all([
      read(prediction),
      read(variance),
      read(validity),
      read(fittedVariogram),
      read(code)
    ]);
    expect(codes).toEqual([GPU_REGRESSION_KRIGING_STATUS.success]);
    expect(flags).toEqual([1, 1, 1]);
    expectNear(fitted[0], MEUSE_MODEL.nugget, 3e-5);
    expectNear(fitted[1], MEUSE_MODEL.sill, 3e-5);
    expectNear(fitted[2], MEUSE_MODEL.range, 0.01);
    const reference = predictRegressionKrigingReference(samples, queries, MEUSE_MODEL);
    for (const [index, frozen] of MEUSE_FROZEN.entries()) {
      expectNear(reference[index].prediction, frozen.prediction, 1e-10);
      expectNear(reference[index].variance, frozen.variance, 1e-10);
      expectNear(values[index], frozen.prediction, 3e-4);
      expectNear(variances[index], frozen.variance, 3e-5);
    }
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});
