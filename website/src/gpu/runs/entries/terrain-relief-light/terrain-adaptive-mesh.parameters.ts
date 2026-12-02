// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'maxError', label: 'maxError', min: 0, max: 24, step: 0.5, default: 4, unit: ' m'},
  {
    id: 'grid.width',
    label: 'grid.width',
    min: 0,
    max: 2,
    step: 1,
    default: 1,
    options: ['17', '33', '65']
  }
];
