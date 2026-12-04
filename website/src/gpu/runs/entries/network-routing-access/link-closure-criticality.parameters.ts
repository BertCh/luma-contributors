// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'candidates[0].edgeRow',
    label: 'candidates[0].edgeRow',
    min: 0,
    max: 2,
    step: 1,
    default: 0,
    options: ['Parallel link', 'Bridge', 'Irrelevant link']
  },
  {
    id: 'maximumIterations',
    label: 'maximumIterations',
    min: 1,
    max: 8,
    step: 1,
    default: 8
  }
];
