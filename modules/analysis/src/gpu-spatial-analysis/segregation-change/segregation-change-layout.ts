// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getGPUSegregationLayout} from '../segregation/segregation-layout';

/** Selects one result table of GPUSegregation for decomposition and inference. */
export type GPUSegregationChangeScope =
  | 'global'
  | 'localEnvironment'
  | 'localEntropy'
  | 'localDissimilarity'
  | 'localTheil';

/** Number of values in one scenario or draw, using the selected GPUSegregation table layout. */
export function getGPUSegregationChangeValueCount(
  scope: GPUSegregationChangeScope,
  unitCount: number,
  groupCount: number,
  scaleCount = 1
): number {
  switch (scope) {
    case 'global':
      return scaleCount * getGPUSegregationLayout(groupCount).stride;
    case 'localEntropy':
    case 'localTheil':
      return scaleCount * unitCount;
    case 'localEnvironment':
    case 'localDissimilarity':
      return scaleCount * unitCount * groupCount;
  }
}
