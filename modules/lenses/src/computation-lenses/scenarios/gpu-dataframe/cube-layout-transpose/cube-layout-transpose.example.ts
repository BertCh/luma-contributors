// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPUCubeLayoutTranspose,
  type GPUCubeLayoutTransposeProps
} from '@luma-contributors/analysis/dataframe-analysis';

/** Convert the caller's dense count cube into a period-major view. */
export async function runExample(
  graph: GPUCommandGraph<undefined>,
  {values, cellCount, periodCount, output}: Omit<GPUCubeLayoutTransposeProps, 'from' | 'id'>
) {
  // #region example
  graph.add(
    new GPUCubeLayoutTranspose({values, from: 'cell-major', cellCount, periodCount, output})
  );
  return output;
  // #endregion example
}
