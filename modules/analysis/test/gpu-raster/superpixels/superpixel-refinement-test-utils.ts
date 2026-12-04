// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GraphDataView} from '@luma.gl/graph/gpu-core';
import type {GPURasterSuperpixelRefinementOutput} from '../../../src/raster-analysis/superpixels/gpu-raster-superpixels';

export function makeRefinementOutput(
  view: (length: number) => GraphDataView<'uint32'>,
  cellCount: number
): GPURasterSuperpixelRefinementOutput {
  return {
    classLabels: view(cellCount),
    validity: view(cellCount),
    diagnostics: view(cellCount),
    status: {
      iterationCount: view(1),
      converged: view(1),
      iterationLimitReached: view(1),
      complete: view(1),
      unresolvedCount: view(1),
      invalidCount: view(1)
    }
  };
}
