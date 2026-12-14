// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPURasterSuperpixelsOutput} from '../../../src/raster-analysis/superpixels/index';

export function makeGrid(width: number, height: number): GPURasterMetadata {
  // An asymmetric, sheared affine should neither flip the rows nor affect pixel-index distances.
  return {width, height, affine: [1.5, 0.5, 100, 0.25, -3, 200], pixelInterpretation: 'area'};
}

export function makeOutput(
  view: (length: number) => GraphDataView<'uint32'>,
  cellCount: number
): GPURasterSuperpixelsOutput {
  return {
    labels: view(cellCount),
    validity: view(cellCount),
    status: {
      iterationCount: view(1),
      converged: view(1),
      iterationLimitReached: view(1),
      complete: view(1),
      approximation: view(1)
    }
  };
}
