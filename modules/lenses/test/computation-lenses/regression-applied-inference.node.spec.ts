// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {getOLSInferenceLabel} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/regression/regression-inference';
import {
  computeOrdinaryLeastSquaresOnCPU,
  getGPUOrdinaryLeastSquaresModelResult,
  getGPUOrdinaryLeastSquaresParameterValues,
  GPU_ORDINARY_LEAST_SQUARES_SUMMARY_RIDGE_LAMBDA
} from '@luma-contributors/analysis/gpu-spatial-analysis';

test('OLS report uses applied ridge metadata and resets inference with each readback', () => {
  const fit = (ridgeLambda: number) =>
    computeOrdinaryLeastSquaresOnCPU(
      {
        predictors: Float32Array.of(0, 1, 2, 3),
        response: Float32Array.of(1, 3, 4, 8),
        parameters: getGPUOrdinaryLeastSquaresParameterValues({ridgeLambda})
      },
      1
    );
  const readback = fit(0.1);
  expect(readback.summary[GPU_ORDINARY_LEAST_SQUARES_SUMMARY_RIDGE_LAMBDA]).toBe(Math.fround(0.1));
  expect(getOLSInferenceLabel(getGPUOrdinaryLeastSquaresModelResult(readback))).toMatch(
    /approximate.*inverse-penalized-normal-matrix/
  );
  const ordinary = fit(0);
  expect(ordinary.summary[GPU_ORDINARY_LEAST_SQUARES_SUMMARY_RIDGE_LAMBDA]).toBe(0);
  ordinary.summary[GPU_ORDINARY_LEAST_SQUARES_SUMMARY_RIDGE_LAMBDA] = NaN;
  expect(getOLSInferenceLabel(getGPUOrdinaryLeastSquaresModelResult(ordinary))).toBe(
    'inference convention unavailable'
  );
});
