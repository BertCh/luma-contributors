// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  CPULocalRegressionPredictionOperation,
  GPULocalRegressionPredictionOperation,
  type LocalRegressionPredictionOperationProps
} from '../../../src/gpu-spatial-analysis/spatial-regression-capabilities/index';
import {CPUMultiscaleGeographicallyWeightedRegressionOperation} from '../../../src/gpu-spatial-analysis/spatial-regression/cpu-multiscale-geographically-weighted-regression-operation';
import {
  GPUMultiscaleGeographicallyWeightedRegressionOperation,
  type MultiscaleGeographicallyWeightedRegressionOperationProps
} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-multiscale-geographically-weighted-regression-operation';
import {getGPUGeographicallyWeightedRegressionParameterValues} from '../../../src/gpu-spatial-analysis/spatial-regression/geographically-weighted-regression-parameters';
import {runOperationGraph, type OperationGraphInput} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {fitMultiscaleSweepsOnCPU} from './spatial-regression-capabilities-oracle';

const FORMS = [
  {
    fit: GPUMultiscaleGeographicallyWeightedRegressionOperation,
    predict: GPULocalRegressionPredictionOperation
  },
  {
    fit: CPUMultiscaleGeographicallyWeightedRegressionOperation,
    predict: CPULocalRegressionPredictionOperation
  }
];
const PREDICTION_OUTPUT = {
  predictions: 'prediction',
  validity: 'validity',
  status: {
    approximation: 'approximation',
    iterationLimitReached: 'iterationLimitReached'
  }
};
const PREDICTION_NAMES = ['prediction', 'validity', 'approximation', 'iterationLimitReached'];

function predictionProps(trainingRowCount: number, queryRowCount: number) {
  return {
    trainingRowCount,
    queryRowCount,
    predictorCount: 1,
    positions: 'positions',
    predictors: 'predictors',
    queryPositions: 'queryPositions',
    queryPredictors: 'queryPredictors',
    output: PREDICTION_OUTPUT
  };
}

function points(values: readonly number[]): OperationGraphInput {
  return {format: 'float32x2', values: Float32Array.from(values.flatMap(value => [value, 0]))};
}
function floats(values: readonly number[]): OperationGraphInput {
  return {format: 'float32', values: Float32Array.from(values)};
}
function uints(values: readonly number[]): OperationGraphInput {
  return {format: 'uint32', values: Uint32Array.from(values)};
}

it('predicts the same affine response in both GWR training orders', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const {predict} of FORMS) {
    for (const outlierFirst of [true, false]) {
      const positions = outlierFirst ? [8, 1, 1, 1, 1] : [1, 1, 1, 1, 8];
      const values = outlierFirst ? [4096, 0, 1, 2, 3] : [0, 1, 2, 3, 4096];
      const result = await runOperationGraph(device, {
        inputs: {
          positions: points(positions),
          predictors: floats(values),
          response: floats(values.map(value => 1 + 2 * value)),
          queryPositions: points([0]),
          queryPredictors: floats([3]),
          parameters: {
            format: 'float32',
            values: getGPUGeographicallyWeightedRegressionParameterValues(
              {
                kernel: 'gaussian',
                bandwidths: [1]
              },
              1
            )
          },
          selectedBandwidth: floats([0, 1])
        },
        operations: [
          new predict({
            ...predictionProps(5, 1),
            model: {
              kind: 'gwr',
              response: 'response',
              parameters: 'parameters',
              selectedBandwidth: 'selectedBandwidth'
            }
          })
        ],
        outputs: PREDICTION_NAMES
      });
      expect(result['prediction'][0]).toBeCloseTo(7, 5);
      expect(Array.from(result['validity'])).toEqual([1]);
      expect(Array.from(result['approximation'])).toEqual([0]);
      expect(Array.from(result['iterationLimitReached'])).toEqual([0]);
    }
  }
});

it.each([
  'gwr',
  'mgwr'
] as const)('retains remote Gaussian support and respects a cutoff for %s', async kind => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const values = [0, 1, 2, 3, 0, 1, 2, 3];
  const locations = [kind === 'gwr' ? -40 : 0, -40, -40, -40, 40, 40, 40, 40];
  const inputs: Record<string, OperationGraphInput> = {
    positions: points(locations),
    predictors: floats(values),
    queryPositions: points([0]),
    queryPredictors: floats([3]),
    ...(kind === 'gwr'
      ? {
          response: floats(values.map(value => 1 + 2 * value)),
          parameters: {
            format: 'float32' as const,
            values: getGPUGeographicallyWeightedRegressionParameterValues(
              {
                kernel: 'gaussian',
                bandwidths: [1]
              },
              1
            )
          },
          selectedBandwidth: floats([0, 1])
        }
      : {
          // At the closest row the slope has zero design value. Its contributing rows at +/-40
          // share an e^-1250 factor, which cancels independently of the intercept's weights.
          bandwidths: floats([1, 0.8]),
          partials: floats(values.flatMap(value => [1, 2 * value])),
          codes: uints(values.map(() => 0))
        })
  };
  const model: LocalRegressionPredictionOperationProps['model'] =
    kind === 'gwr'
      ? {
          kind,
          response: 'response',
          parameters: 'parameters',
          selectedBandwidth: 'selectedBandwidth'
        }
      : {kind, selectedBandwidths: 'bandwidths', partialResponses: 'partials', codes: 'codes'};
  for (const {predict} of FORMS) {
    for (const gaussianCutoff of [undefined, 5]) {
      const result = await runOperationGraph(device, {
        inputs,
        operations: [new predict({...predictionProps(8, 1), model, gaussianCutoff})],
        outputs: PREDICTION_NAMES
      });
      if (gaussianCutoff === undefined) expect(result['prediction'][0]).toBeCloseTo(7, 5);
      else expect(result['prediction'][0]).toBeNaN();
      expect(Array.from(result['validity'])).toEqual([gaussianCutoff === undefined ? 1 : 0]);
      expect(Array.from(result['approximation'])).toEqual([gaussianCutoff === undefined ? 0 : 1]);
      expect(Array.from(result['iterationLimitReached'])).toEqual([0]);
    }
  }
});

it('connects the second MGWR sweep to the named CPU and GPU prediction forms', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const locations = [0, 1, 2, 3, 4, 5];
  const predictors = [0, 1, 2, 3, 4, 5];
  const response = [3, 1, 2, 6, 4, 9];
  const bandwidths = [0.9, 1.8] as const;
  const reference = fitMultiscaleSweepsOnCPU(locations, predictors, response, bandwidths, 2);
  const fitProps: MultiscaleGeographicallyWeightedRegressionOperationProps = {
    id: 'fit',
    rowCount: 6,
    predictorCount: 1,
    maximumIterations: 2,
    positions: 'positions',
    predictors: 'predictors',
    response: 'response',
    parameters: 'parameters',
    output: {
      coefficients: 'coefficients',
      fitted: 'fitted',
      status: {codes: 'codes', iterationCount: 'iterationCount'},
      partialResponses: 'partials',
      selectedBandwidths: 'bandwidths'
    }
  };
  for (const {fit, predict} of FORMS) {
    const result = await runOperationGraph(device, {
      inputs: {
        positions: points(locations),
        predictors: floats(predictors),
        response: floats(response),
        parameters: floats([1e-12, ...bandwidths]),
        queryPositions: points([1.25, 4.25, 3]),
        queryPredictors: floats([4, -1, NaN])
      },
      operations: [
        new fit(fitProps),
        new predict({
          ...predictionProps(6, 3),
          model: {
            kind: 'mgwr',
            selectedBandwidths: 'bandwidths',
            partialResponses: 'partials',
            codes: 'codes'
          }
        })
      ],
      outputs: [...PREDICTION_NAMES, 'partials', 'iterationCount']
    });
    expect(Array.from(result['iterationCount'])).toEqual([2]);
    expect(Array.from(result['iterationLimitReached'])).toEqual([1]);
    expect(Array.from(result['approximation'])).toEqual([0]);
    expect(Array.from(result['validity'])).toEqual([1, 1, 0]);
    expect(result['prediction'][0]).toBeCloseTo(reference.predict(1.25, 4), 3);
    expect(result['prediction'][1]).toBeCloseTo(reference.predict(4.25, -1), 3);
    expect(result['prediction'][2]).toBeNaN();
    reference.partialResponses.forEach((expected, index) =>
      expect(result['partials'][index]).toBeCloseTo(expected, 3)
    );
  }
});

it('uses both predictor columns and all three MGWR partial-response columns in GPU prediction', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const base = {
    positions: points([0, 0, 0, 0]),
    predictors: floats([0, 0, 1, 0, 0, 1, 1, 1]),
    queryPositions: points([0]),
    queryPredictors: floats([3, 4])
  };
  for (const kind of ['gwr', 'mgwr'] as const) {
    const model: LocalRegressionPredictionOperationProps['model'] =
      kind === 'gwr'
        ? {kind, response: 'response', parameters: 'parameters', selectedBandwidth: 'bandwidth'}
        : {kind, selectedBandwidths: 'bandwidths', partialResponses: 'partials', codes: 'codes'};
    const inputs: Record<string, OperationGraphInput> =
      kind === 'gwr'
        ? {
            ...base,
            response: floats([5, 7, 2, 4]),
            parameters: floats([0, 0, 1, 0, 1]),
            bandwidth: floats([0, 1])
          }
        : {
            ...base,
            bandwidths: floats([1, 2, 3]),
            codes: uints([0, 0, 0, 0]),
            partials: floats([5, 0, 0, 5, 2, 0, 5, 0, -3, 5, 2, -3])
          };
    const result = await runOperationGraph(device, {
      inputs,
      operations: [
        new GPULocalRegressionPredictionOperation({
          ...predictionProps(4, 1),
          predictorCount: 2,
          model
        })
      ],
      outputs: PREDICTION_NAMES
    });
    expect(result['prediction'][0]).toBeCloseTo(-1, 5);
    expect(Array.from(result['validity'])).toEqual([1]);
  }
});
