// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {
  GPUEnsembleReliabilityOutput,
  GPUEnsembleReliabilityProps
} from '../../../src/dataframe-analysis/ensemble-reliability';

export function createEnsembleReliabilityOutputViews(
  shape: Pick<
    GPUEnsembleReliabilityProps,
    'cellCount' | 'memberCount' | 'spreadBinCount' | 'probabilityBinCount'
  >,
  view: <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => GraphDataView<Format>
): GPUEnsembleReliabilityOutput {
  const {cellCount, memberCount, spreadBinCount, probabilityBinCount} = shape;
  return {
    validity: view('validity', 'uint32', cellCount),
    mean: view('mean', 'float32', cellCount),
    standardDeviation: view('standardDeviation', 'float32', cellCount),
    empiricalCRPS: view('empiricalCRPS', 'float32', cellCount),
    gaussianCRPS: view('gaussianCRPS', 'float32', cellCount),
    rankHistogram: view('rankHistogram', 'uint32', memberCount + 1),
    spreadSkill: {
      cellCount: view('spreadCellCount', 'uint32', spreadBinCount),
      rootMeanSquareSpread: view('rootMeanSquareSpread', 'float32', spreadBinCount),
      rootMeanSquaredError: view('rootMeanSquaredError', 'float32', spreadBinCount)
    },
    reliability: {
      cellCount: view('probabilityCellCount', 'uint32', probabilityBinCount),
      meanProbability: view('meanProbability', 'float32', probabilityBinCount),
      observedFrequency: view('observedFrequency', 'float32', probabilityBinCount)
    },
    chiSquareStatistic: view('chiSquareStatistic', 'float32', 1),
    pValue: view('pValue', 'float32', 1),
    status: {
      validCount: view('validCount', 'uint32', 1),
      invalidCount: view('invalidCount', 'uint32', 1),
      complete: view('complete', 'uint32', 1),
      approximation: view('approximation', 'uint32', 1),
      verdict: view('verdict', 'uint32', 1)
    }
  };
}
