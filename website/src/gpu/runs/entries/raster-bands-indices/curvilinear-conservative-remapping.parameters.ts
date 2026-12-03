// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'mask',
    label: 'mask',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['Exclude right source cell', 'Include right source cell']
  },
  {
    id: 'slant',
    label: 'Data: source.corners slant',
    min: 0,
    max: 0.9,
    step: 0.05,
    default: 0.5,
    unit: 'cell'
  }
];
