// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'pointCount', label: 'pointCount', min: 2, max: 12, step: 1, default: 12},
  {
    id: 'mask',
    label: 'mask',
    min: 0,
    max: 1,
    step: 1,
    default: 1,
    options: ['all rows', 'fixture mask']
  }
];
