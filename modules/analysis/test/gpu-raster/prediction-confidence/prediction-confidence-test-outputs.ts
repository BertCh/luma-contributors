// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterPredictionConfidenceOutput} from '../../../src/raster-analysis/prediction-confidence/gpu-raster-prediction-confidence';

export function makeConfidenceOutput(
  view: <Format extends 'uint32' | 'float32'>(
    format: Format,
    length: number,
    name: string
  ) => GraphDataView<Format>,
  cellCount: number,
  classCount: number,
  ensemble: boolean,
  binCount = 0,
  fit = false
): GPURasterPredictionConfidenceOutput {
  const floats = (name: string, length = cellCount) => view('float32', length, name);
  const integers = (name: string, length = cellCount) => view('uint32', length, name);
  return {
    argmaxClass: integers('argmaxClass'),
    validity: integers('validity'),
    maximumProbability: floats('maximumProbability'),
    margin: floats('margin'),
    normalizedEntropy: floats('normalizedEntropy'),
    ensemble: ensemble
      ? {
          meanProbability: floats('meanProbability', cellCount * classCount),
          predictiveEntropy: floats('predictiveEntropy'),
          expectedEntropy: floats('expectedEntropy'),
          mutualInformation: floats('mutualInformation'),
          variationRatio: floats('variationRatio')
        }
      : undefined,
    calibration: binCount
      ? {
          binCounts: integers('binCounts', binCount),
          meanConfidence: floats('meanConfidence', binCount),
          accuracy: floats('accuracy', binCount),
          validCount: integers('validCount', 1),
          expectedCalibrationError: floats('expectedCalibrationError', 1),
          maximumCalibrationError: floats('maximumCalibrationError', 1),
          brierScore: floats('brierScore', 1),
          temperatureScaling: fit
            ? {
                temperature: floats('temperature', 1),
                negativeLogLikelihood: floats('negativeLogLikelihood', 1),
                status: {
                  validity: integers('fitValidity', 1),
                  iterationCount: integers('iterationCount', 1),
                  converged: integers('converged', 1),
                  iterationLimitReached: integers('iterationLimitReached', 1)
                }
              }
            : undefined
        }
      : undefined
  };
}
