// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUCartogramQualityReportOutput} from '../../../src/gpu-spatial-analysis/cartogram-quality';

export function createCartogramOutputViews(
  view: <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    rows: number
  ) => GraphDataView<Format>,
  regionCount: number,
  maximumCrossingPairs: number,
  tissot: boolean,
  paper = false
): GPUCartogramQualityReportOutput {
  return {
    relativeAreaError: view('relativeAreaError', 'float32', regionCount),
    shapeError: view('shapeError', 'float32', regionCount),
    positionError: view('positionError', 'float32', regionCount),
    validity: view('validity', 'uint32', regionCount),
    meanAreaError: view('meanAreaError', 'float32', 1),
    maximumAreaError: view('maximumAreaError', 'float32', 1),
    status: {
      invalidCount: view('invalidCount', 'uint32', 1),
      approximation: view('approximation', 'uint32', 1)
    },
    crossings: {
      leftRows: view('leftRows', 'uint32', maximumCrossingPairs),
      rightRows: view('rightRows', 'uint32', maximumCrossingPairs),
      status: {
        count: view('count', 'uint32', 1),
        requiredCount: view('requiredCount', 'uint32', 1),
        overflow: view('overflow', 'uint32', 1),
        complete: view('complete', 'uint32', 1),
        unresolvedCount: view('unresolvedCount', 'uint32', 1)
      }
    },
    tissot: tissot
      ? {
          meanLogAxisRatio: view('meanLogAxisRatio', 'float32', 1),
          maximumLogAxisRatio: view('maximumLogAxisRatio', 'float32', 1),
          meanAngularDistortion: view('meanAngularDistortion', 'float32', 1),
          maximumAngularDistortion: view('maximumAngularDistortion', 'float32', 1),
          validCount: view('validCount', 'uint32', 1),
          unresolvedCount: view('tissotUnresolvedCount', 'uint32', 1),
          complete: view('tissotComplete', 'uint32', 1)
        }
      : undefined,
    paper: paper
      ? {
          totalShapeError: view('paperShapeError', 'float32', 1),
          relativePositionError: view('paperPositionError', 'float32', 1),
          shapeValidCount: view('paperShapeValidCount', 'uint32', 1),
          positionPairCount: view('paperPositionPairCount', 'uint32', 1)
        }
      : undefined
  };
}
