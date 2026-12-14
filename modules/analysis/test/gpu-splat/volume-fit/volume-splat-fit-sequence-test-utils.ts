// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUVolumeSplatFitSequenceOutput} from '../../../src/splat-analysis/volume-fit/sequence/index';

export type VolumeFitTestFormat = 'float32' | 'float32x3' | 'float32x4' | 'uint32';

export function makeSequenceOutput(
  view: <Format extends VolumeFitTestFormat>(
    format: Format,
    length: number
  ) => GraphDataView<Format>,
  splatCount: number,
  tileCount: number
): GPUVolumeSplatFitSequenceOutput {
  const errorViews = (length: number) => ({
    maximumAbsoluteError: view('float32', length),
    rootMeanSquaredError: view('float32', length),
    peakSignalToNoiseRatio: view('float32', length),
    validCount: view('uint32', length),
    precisionLimited: view('uint32', length)
  });
  return {
    splats: {
      positions: view('float32x3', splatCount),
      scales: view('float32x3', splatCount),
      rotations: view('float32x4', splatCount),
      opacities: view('float32', splatCount)
    },
    densityScale: view('float32', 1),
    error: errorViews(tileCount),
    frameError: errorViews(1),
    status: {
      validity: view('uint32', 1),
      iterationCount: view('uint32', 1),
      converged: view('uint32', 1),
      iterationLimitReached: view('uint32', 1),
      invalidCount: view('uint32', 1),
      approximation: view('uint32', 1)
    }
  };
}
