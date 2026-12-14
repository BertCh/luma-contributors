// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {computeLocalRegressionPredictionOnCPU} from '../../../src/gpu-spatial-analysis/spatial-regression-capabilities/cpu-local-regression-prediction-operation';
import {
  GPULocalRegressionPrediction,
  type GPULocalRegressionPredictionModel,
  type GPULocalRegressionPredictionProps
} from '../../../src/gpu-spatial-analysis/spatial-regression-capabilities/gpu-local-regression-prediction';
import {GPULocalRegressionPredictionOperation} from '../../../src/gpu-spatial-analysis/spatial-regression-capabilities/gpu-local-regression-prediction-operation';
import {getGTWRGridAdaptiveBandwidthWGSL} from '../../../src/gpu-spatial-analysis/spatial-regression/gtwr-adaptive-grid-wgsl';
import {
  getGTWRAdaptiveBandwidthWGSL,
  GTWR_FINISH_ADAPTIVE_BANDWIDTH_WGSL,
  GTWR_INITIALIZE_ADAPTIVE_DISTANCES_WGSL,
  GTWR_INSERT_ADAPTIVE_DISTANCE_WGSL
} from '../../../src/gpu-spatial-analysis/spatial-regression/gtwr-bandwidth-search';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  GTWR_PREDICTION_CASES,
  makeGTWRIneligibleNeighborsScene,
  makeGTWRPredictionReviewCases,
  makeGTWRPredictionScene,
  predictGTWROnCPU,
  type GTWRPredictionCase,
  type GTWRPredictionScene
} from './gtwr-prediction-oracle';

it('derives bisquare predictions on an affine scene and distinguishes space, time and rank', () => {
  const scene = makeGTWRPredictionScene();
  // At times 0 and 4 each query sees one affine line: 1 + 2x or 10 + x.
  // At time 2 the two populations have equal weights and give their mean at x = 3.
  // At time 8 both supported rows have x = 1, so their two-parameter fit is deficient.
  // The offset query is at distance sqrt(2.5² + 2²) > 3, and the final query
  // lies exactly 3 ticks from time 4, at the excluded bisquare boundary.
  const bisquare = predictGTWROnCPU(scene, GTWR_PREDICTION_CASES.fixedBisquare);
  [7, 13, 10, NaN, NaN, NaN, NaN, 7].forEach((prediction, query) => {
    if (Number.isFinite(prediction)) expect(bisquare[query]).toBeCloseTo(prediction, 10);
    else expect(bisquare[query]).toBeNaN();
  });
  const spatial = predictGTWROnCPU(scene, GTWR_PREDICTION_CASES.spatialOnly);
  [14, 14, 14, 14, NaN, NaN, 14, 14].forEach((prediction, query) => {
    if (Number.isFinite(prediction)) expect(spatial[query]).toBeCloseTo(prediction, 10);
    else expect(spatial[query]).toBeNaN();
  });
  expect(predictGTWROnCPU(scene, GTWR_PREDICTION_CASES.adaptiveTies)[2]).toBeCloseTo(10, 10);
  expect(predictGTWROnCPU(scene, GTWR_PREDICTION_CASES.truncatedGaussian)[7]).toBeGreaterThan(7);
});

function computePrediction(scene: GTWRPredictionScene, settings: GTWRPredictionCase) {
  return computeLocalRegressionPredictionOnCPU(
    {
      ...scene,
      model: {
        kind: 'gtwr',
        response: scene.response,
        mask: scene.mask,
        times: scene.times,
        queryTimes: scene.queryTimes,
        temporalContext: scene.temporalContext,
        kernel: settings.kernel,
        adaptive: settings.adaptive,
        parameters: Float32Array.of(settings.bandwidth, settings.timeScale)
      }
    },
    {predictorCount: scene.predictorCount, gaussianCutoff: settings.gaussianCutoff}
  );
}

function expectCPUPrediction(
  result: ReturnType<typeof computePrediction>,
  expected: readonly number[]
) {
  expected.forEach((prediction, query) => {
    const valid = Number.isFinite(prediction);
    expect(result.validity[query]).toBe(Number(valid));
    if (valid) expect(result.predictions[query]).toBeCloseTo(prediction, 5);
    else expect(result.predictions[query]).toBeNaN();
  });
}

const cases: [string, GTWRPredictionCase][] = Object.entries(GTWR_PREDICTION_CASES);
it.each(
  cases
)('compares the float64 prediction twin with independent WLS for %s', (_, settings) => {
  const scene = makeGTWRPredictionScene();
  const result = computePrediction(scene, settings);
  expectCPUPrediction(result, predictGTWROnCPU(scene, settings));
  expect(Array.from(result.approximation)).toEqual([
    Number(settings.gaussianCutoff !== undefined && settings.kernel !== 'bisquare')
  ]);
  expect(Array.from(result.iterationLimitReached)).toEqual([0]);
});

it.each(makeGTWRPredictionReviewCases())('pins the hand-derived result for $name', ({
  scene,
  settings,
  expected
}) => {
  if (scene.predictorCount === 1) {
    predictGTWROnCPU(scene, settings).forEach((value, query) => {
      if (Number.isFinite(expected[query])) expect(value).toBeCloseTo(expected[query], 6);
      else expect(value).toBeNaN();
    });
  }
  expectCPUPrediction(computePrediction(scene, settings), expected);
});

it('excludes unusable nearest rows before choosing an adaptive bandwidth', () => {
  const scene = makeGTWRIneligibleNeighborsScene();
  const settings = {bandwidth: 4, timeScale: 1, adaptive: true};
  const expected = predictGTWROnCPU(scene, settings);
  const eligibleRows = {
    ...scene,
    positions: scene.positions.slice(0, 8),
    times: scene.times.slice(0, 4),
    predictors: scene.predictors.slice(0, 4),
    response: scene.response.slice(0, 4),
    mask: scene.mask.slice(0, 4)
  };
  expect(Number.isFinite(expected[0])).toBe(true);
  expect(expected).toEqual(predictGTWROnCPU(eligibleRows, settings));
  const narrowerBandwidth = predictGTWROnCPU(eligibleRows, {...settings, bandwidth: 3});
  expect(Math.abs(expected[0] - narrowerBandwidth[0])).toBeGreaterThan(1);
  expectCPUPrediction(computePrediction(scene, settings), expected);
});

it('validates GTWR time ports, parameter layout, contexts and model options at construction', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let viewIndex = 0;
  const view = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `gtwr-prediction-view-${viewIndex++}`, format, length);
  const temporalContext = makeGTWRPredictionScene().temporalContext;
  const model: Extract<GPULocalRegressionPredictionModel, {kind: 'gtwr'}> = {
    kind: 'gtwr',
    times: view('float32', 4),
    queryTimes: view('float32', 2),
    temporalContext,
    response: view('float32', 4),
    mask: view('uint32', 4),
    parameters: view('float32', 2),
    adaptive: true,
    kernel: 'bisquare'
  };
  const props: GPULocalRegressionPredictionProps = {
    positions: view('float32x2', 4),
    queryPositions: view('float32x2', 2),
    predictors: view('float32', 4),
    queryPredictors: view('float32', 2),
    predictorCount: 1,
    model,
    output: {
      predictions: view('float32', 2),
      validity: view('uint32', 2),
      status: {approximation: view('uint32', 1), iterationLimitReached: view('uint32', 1)}
    }
  };
  const rejectModel = (overrides: Partial<typeof model>, message: string) =>
    expect(
      () => new GPULocalRegressionPrediction({...props, model: {...model, ...overrides}})
    ).toThrow(`local-regression-prediction ${message}`);
  try {
    rejectModel({times: view('float32', 3)}, 'model.times must have 4 rows');
    rejectModel({queryTimes: view('float32', 3)}, 'model.queryTimes must have 2 rows');
    const missingView = undefined as unknown as GraphDataView<'float32'>;
    rejectModel({times: missingView}, 'model.times must be one packed view');
    rejectModel({queryTimes: missingView}, 'model.queryTimes must be one packed view');
    const wrongFormat = (length: number) =>
      view('uint32', length) as unknown as GraphDataView<'float32'>;
    rejectModel(
      {times: wrongFormat(4)},
      'model.times must be packed, uint32-aligned float32 GPU data'
    );
    rejectModel(
      {queryTimes: wrongFormat(2)},
      'model.queryTimes must be packed, uint32-aligned float32 GPU data'
    );
    rejectModel(
      {parameters: wrongFormat(2)},
      'model.parameters must be packed, uint32-aligned float32 GPU data'
    );
    rejectModel(
      {parameters: view('float32', 1)},
      'model.parameters.length must be an integer in [2,'
    );
    rejectModel({adaptive: 1 as unknown as boolean}, 'model.adaptive must be a boolean');
    rejectModel({kernel: 'uniform' as 'gaussian'}, 'model.kernel must be gaussian or bisquare');
    rejectModel(
      {temporalContext: undefined as unknown as typeof temporalContext},
      'model.temporalContext must declare a shared float32-relative time context'
    );
    rejectModel(
      {temporalContext: {...temporalContext, epoch: 'unix'}},
      'model.temporalContext float32-relative times need a bigint origin epoch'
    );
    rejectModel(
      {temporalContext: {...temporalContext, encoding: 'int64-words'}},
      'model.temporalContext does not support int64-words times; it reads float32-relative'
    );
    expect(() => new GPULocalRegressionPrediction({...props, predictorCount: 12})).toThrow(
      'local-regression-prediction predictorCount must be an integer in [1, 11]'
    );
    expect(
      () =>
        new GPULocalRegressionPrediction({
          ...props,
          spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
        })
    ).toThrow('local-regression-prediction does not support longitude-latitude coordinates');
    expect(
      () =>
        new GPULocalRegressionPrediction({
          ...props,
          output: {...props.output, predictions: model.queryTimes}
        })
    ).toThrow('output.predictions conflicts with model.queryTimes');

    const prediction = new GPULocalRegressionPrediction(props);
    const trainingTimes = model.times;
    temporalContext.epoch = 0n;
    model.times = view('float32', 1);
    model.adaptive = false;
    if (prediction.props.model.kind !== 'gtwr') throw new Error('expected a captured GTWR model');
    expect(prediction.props.model.temporalContext.epoch).toBe(1700000000n);
    expect(prediction.props.model.times).toBe(trainingTimes);
    const nodes = prediction.getCommandNodes(graph);
    expect(nodes).toHaveLength(3);
    const source = Array.from(getParsedKernelSources(nodes).values()).join('\n');
    expect(source).toContain('training[base + 5u] = time;');
    expect(source).toContain('const TRAINING_STRIDE = 6u;');
    expect(source).toContain('queryTimes[queryTimesOffset + query]');
    expect(source).toContain('!isFiniteValue(position.z)');
    expect(source).toContain('adaptiveBandwidth(origin, selected, timeScale)');
    expect(source).toContain('getGTWRKernelWeight(distance, bandwidth, true)');
    expect(source).toContain('selected > f32(MAXIMUM_NEIGHBORS)');
    const denseFitSource = getGTWRAdaptiveBandwidthWGSL(4);
    const indexedFitSource = getGTWRGridAdaptiveBandwidthWGSL();
    for (const adaptiveSource of [source, denseFitSource, indexedFitSource]) {
      // Keep the closest-k update and the boundary convention identical across traversals.
      expect(adaptiveSource).toContain(GTWR_INITIALIZE_ADAPTIVE_DISTANCES_WGSL.trim());
      expect(adaptiveSource).toContain(GTWR_INSERT_ADAPTIVE_DISTANCE_WGSL.trim());
      expect(adaptiveSource).toContain(GTWR_FINISH_ADAPTIVE_BANDWIDTH_WGSL.trim());
    }
    expect(source).toContain('getAdditionRoundingError(matrix[entry], term, next)');
    expect(source).toContain('max(responseMinimum, min(0.0, responseMaximum))');
    expect(source).toContain('factorEquilibrated_1(&matrix, &scale)');
    const gaussian = new GPULocalRegressionPrediction({
      ...props,
      id: 'gtwr-gaussian-prediction',
      gaussianCutoff: 3,
      model: {...model, times: trainingTimes, kernel: 'gaussian'}
    });
    const gaussianSource = Array.from(
      getParsedKernelSources(gaussian.getCommandNodes(graph)).values()
    ).join('\n');
    expect(gaussianSource).toContain(
      'gtwrGaussianPredictionWeight(distance, bandwidth, nearestDistance, runtimeZero)'
    );
    expect(gaussianSource).toContain('distanceExponent > supportExponent');
  } finally {
    device.destroy();
  }
});

it('declares the GTWR graph values with the existing prediction result ports', () => {
  const model = {
    kind: 'gtwr' as const,
    response: 'observed',
    parameters: 'fitted-bandwidth-time-scale',
    times: 'training-times',
    queryTimes: 'query-times',
    temporalContext: makeGTWRPredictionScene().temporalContext
  };
  const props = {
    model,
    positions: 'training-positions',
    predictors: 'training-predictors',
    trainingRowCount: 4,
    queryPositions: 'query-positions',
    queryPredictors: 'query-predictors',
    queryRowCount: 2,
    predictorCount: 1,
    output: {predictions: 'prediction', validity: 'validity'}
  };
  const operation = new GPULocalRegressionPredictionOperation(props);
  expect(operation.inputs).toEqual({
    positions: 'training-positions',
    predictors: 'training-predictors',
    queryPositions: 'query-positions',
    queryPredictors: 'query-predictors',
    response: 'observed',
    parameters: 'fitted-bandwidth-time-scale',
    times: 'training-times',
    queryTimes: 'query-times'
  });
  expect(operation.outputs).toEqual({
    predictions: {value: 'prediction', format: 'float32', length: 2},
    validity: {value: 'validity', format: 'uint32', length: 2}
  });
  expect(
    () => new GPULocalRegressionPredictionOperation({...props, model: {...model, queryTimes: ''}})
  ).toThrow('local-regression-prediction inputs.queryTimes must be a non-empty graph value name');
});
