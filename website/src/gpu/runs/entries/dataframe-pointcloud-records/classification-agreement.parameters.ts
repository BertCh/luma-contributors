// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'classOrder',
    label: 'classOrder',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['17, 4, 92', '4, 17, 92']
  },
  {id: 'weights', label: 'weights', min: 0, max: 4, step: 0.25, default: 1, unit: '×'}
];
