// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'occupancyFormat',
    label: 'occupancy format',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['log odds', 'classes']
  },
  {
    id: 'connectivity',
    label: 'connectivity',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['4', '8']
  },
  {
    id: 'noDataValue',
    label: 'noDataValue',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['9', 'disabled']
  }
];
