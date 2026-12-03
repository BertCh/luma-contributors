// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {CPULocalRegressionPredictionOperation} from '../../../src/gpu-spatial-analysis/spatial-regression-capabilities/cpu-local-regression-prediction-operation';
import {GPULocalRegressionPrediction} from '../../../src/gpu-spatial-analysis/spatial-regression-capabilities/gpu-local-regression-prediction';
import {
  GPULocalRegressionPredictionOperation,
  type LocalRegressionPredictionOperationProps
} from '../../../src/gpu-spatial-analysis/spatial-regression-capabilities/gpu-local-regression-prediction-operation';
import {getGPUGTWRParameterValues} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-geographically-temporally-weighted-regression';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  GTWR_PREDICTION_CASES,
  makeGTWRIneligibleNeighborsScene,
  makeGTWRPredictionReviewCases,
  makeGTWRPredictionScene,
  predictGTWROnCPU,
  type GTWRPredictionCase,
  type GTWRPredictionScene
} from './gtwr-prediction-oracle';

function expectPrediction(
  predictions: ArrayLike<number>,
  validity: ArrayLike<number>,
  expected: readonly number[]
) {
  expect(predictions.length).toBe(expected.length);
  expect(validity.length).toBe(expected.length);
  expected.forEach((prediction, query) => {
    const valid = Number.isFinite(prediction);
    expect(validity[query], `validity at query ${query}`).toBe(Number(valid));
    if (valid) {
      expect(Number.isFinite(predictions[query])).toBe(true);
      // Absolute tolerance 2e-4 for the GPU's float32 moments, weights and solve.
      expect(
        Math.abs(predictions[query] - prediction),
        `prediction at query ${query}`
      ).toBeLessThanOrEqual(2e-4);
    } else {
      expect(predictions[query], `prediction at query ${query}`).toBeNaN();
    }
  });
}

async function expectBothPredictionOperations(
  device: Device,
  scene: GTWRPredictionScene,
  settings: GTWRPredictionCase,
  expected: readonly number[]
) {
  const props: LocalRegressionPredictionOperationProps = {
    positions: 'positions',
    predictors: 'predictors',
    trainingRowCount: scene.times.length,
    queryPositions: 'queryPositions',
    queryPredictors: 'queryPredictors',
    queryRowCount: scene.queryTimes.length,
    predictorCount: scene.predictorCount,
    gaussianCutoff: settings.gaussianCutoff,
    model: {
      kind: 'gtwr',
      times: 'times',
      queryTimes: 'queryTimes',
      temporalContext: scene.temporalContext,
      response: 'response',
      mask: 'mask',
      parameters: 'parameters',
      adaptive: settings.adaptive,
      kernel: settings.kernel
    },
    output: {
      predictions: 'predictions',
      validity: 'validity',
      status: {approximation: 'approximation', iterationLimitReached: 'iterationLimitReached'}
    }
  };
  const inputs = {
    positions: {format: 'float32x2', values: scene.positions},
    predictors: {format: 'float32', values: scene.predictors},
    times: {format: 'float32', values: scene.times},
    response: {format: 'float32', values: scene.response},
    mask: {format: 'uint32', values: scene.mask},
    queryPositions: {format: 'float32x2', values: scene.queryPositions},
    queryPredictors: {format: 'float32', values: scene.queryPredictors},
    queryTimes: {format: 'float32', values: scene.queryTimes},
    parameters: {format: 'float32', values: Float32Array.of(settings.bandwidth, settings.timeScale)}
  } as const;
  for (const Operation of [
    GPULocalRegressionPredictionOperation,
    CPULocalRegressionPredictionOperation
  ]) {
    const result = await runOperationGraph(device, {
      inputs,
      operations: [new Operation(props)],
      outputs: ['predictions', 'validity', 'approximation', 'iterationLimitReached']
    });
    expectPrediction(result['predictions'], result['validity'], expected);
    expect(Array.from(result['approximation'])).toEqual([
      Number(settings.gaussianCutoff !== undefined && settings.kernel !== 'bisquare')
    ]);
    expect(Array.from(result['iterationLimitReached'])).toEqual([0]);
  }
}

const cases: [string, GTWRPredictionCase][] = Object.entries(GTWR_PREDICTION_CASES);
it.each(cases)('matches independent space-time WLS through both graph operations for %s', async (
  _,
  settings
) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeGTWRPredictionScene();
  await expectBothPredictionOperations(device, scene, settings, predictGTWROnCPU(scene, settings));
});

it.each(makeGTWRPredictionReviewCases())('matches the hand-derived result for $name', async ({
  scene,
  settings,
  expected
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await expectBothPredictionOperations(device, scene, settings, expected);
});

it('matches WLS after excluding ineligible rows from the adaptive neighbor list', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeGTWRIneligibleNeighborsScene();
  const settings = {bandwidth: 4, timeScale: 1, adaptive: true};
  const expected = predictGTWROnCPU(scene, settings);
  expect(Number.isFinite(expected[0])).toBe(true);
  await expectBothPredictionOperations(device, scene, settings, expected);
});

it('replays caller-owned query times and GTWR fit parameters from shifted views', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const scene = makeGTWRPredictionScene();
  const settings = GTWR_PREDICTION_CASES.fixedBisquare;
  const queryCount = scene.queryTimes.length;
  const buffers: Buffer[] = [];
  const input = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    name: string,
    values: Float32Array | Uint32Array,
    format: Format
  ) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return importGraphBuffer(graph, name, buffer, format);
  };
  const shiftedFloatInput = (name: string, values: Float32Array) => {
    const padded = new Float32Array(values.length + 1);
    padded[0] = NaN;
    padded.set(values, 1);
    const buffer = createInputBuffer(device, padded);
    buffers.push(buffer);
    const parent = importGraphBuffer(graph, name, buffer, 'float32');
    return {
      buffer,
      view: graph.createDataView(parent.buffer, {
        format: 'float32',
        byteOffset: 4,
        length: values.length
      })
    };
  };
  const output = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length = queryCount
  ) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
  };
  try {
    const predictions = output('predictions', 'float32');
    const validity = output('validity', 'uint32');
    const approximation = output('approximation', 'uint32', 1);
    const iterationLimitReached = output('iterationLimitReached', 'uint32', 1);
    const times = shiftedFloatInput('times', scene.times);
    const queryTimes = shiftedFloatInput('queryTimes', scene.queryTimes);
    const parameters = shiftedFloatInput('parameters', getGPUGTWRParameterValues(settings));
    graph.add(
      new GPULocalRegressionPrediction({
        positions: input('positions', scene.positions, 'float32x2'),
        predictors: input('predictors', scene.predictors, 'float32'),
        queryPositions: input('queryPositions', scene.queryPositions, 'float32x2'),
        queryPredictors: input('queryPredictors', scene.queryPredictors, 'float32'),
        predictorCount: 1,
        model: {
          kind: 'gtwr',
          response: input('response', scene.response, 'float32'),
          mask: input('mask', scene.mask, 'uint32'),
          times: times.view,
          queryTimes: queryTimes.view,
          temporalContext: scene.temporalContext,
          parameters: parameters.view,
          kernel: settings.kernel
        },
        output: {
          predictions: predictions.view,
          validity: validity.view,
          status: {
            approximation: approximation.view,
            iterationLimitReached: iterationLimitReached.view
          }
        }
      })
    );
    const compiled = graph.compile();
    try {
      const compareSubmission = async (frameSettings: GTWRPredictionCase) => {
        approximation.buffer.write(Uint32Array.of(7));
        iterationLimitReached.buffer.write(Uint32Array.of(9));
        submitGraph(device, compiled, undefined);
        expectPrediction(
          await readFloat32(predictions.buffer, queryCount),
          await readUint32(validity.buffer, queryCount),
          predictGTWROnCPU(scene, frameSettings)
        );
        expect(Array.from(await readUint32(approximation.buffer, 1))).toEqual([0]);
        expect(Array.from(await readUint32(iterationLimitReached.buffer, 1))).toEqual([0]);
      };
      await compareSubmission(settings);
      const changedTimes = Float32Array.of(4, NaN);
      scene.queryTimes.set(changedTimes);
      queryTimes.buffer.write(changedTimes, 4);
      await compareSubmission(settings);
      parameters.buffer.write(Float32Array.of(0), 8);
      await compareSubmission({...settings, timeScale: 0});
      parameters.buffer.write(Float32Array.of(NaN), 8);
      await compareSubmission({...settings, timeScale: NaN});
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
});
