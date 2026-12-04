// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'objective',
    label: 'objective',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['distance', 'area']
  },
  {id: 'planarBounds', label: 'planarBounds', min: 20, max: 90, step: 5, default: 45, unit: 'km'}
];
