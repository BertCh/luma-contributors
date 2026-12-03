// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'keys', label: 'keys', min: 64, max: 512, step: 64, default: 256, unit: 'rows'},
  {
    id: 'binCount',
    label: 'binCount',
    min: 0,
    max: 3,
    step: 1,
    default: 1,
    options: ['2', '4', '8', '16']
  }
];
