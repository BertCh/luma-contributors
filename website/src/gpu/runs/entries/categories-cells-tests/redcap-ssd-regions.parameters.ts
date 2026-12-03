// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'regionCount', label: 'regionCount', min: 1, max: 4, step: 1, default: 2},
  {
    id: 'linkage',
    label: 'linkage',
    min: 0,
    max: 3,
    step: 1,
    default: 2,
    options: ['single', 'average', 'complete', 'ward']
  }
];
