// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'tokenIds',
    label: 'tokenIds',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['red', 'red red']
  },
  {
    id: 'minimumSimilarity',
    label: 'minimumSimilarity',
    min: -0.9,
    max: 0.95,
    step: 0.05,
    default: 0.2
  },
  {id: 'maskLogitThreshold', label: 'maskLogitThreshold', min: 0, max: 1, step: 1, default: 0}
];
