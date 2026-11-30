// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'grid.cellSize', label: 'grid.cellSize', min: 16, max: 64, step: 4, default: 32, unit: 'm'},
  {
    id: 'minimumScale',
    label: 'minimumScale',
    min: 0,
    max: 4,
    step: 1,
    default: 0,
    options: ['0.000001 m', '2 m', '6 m', '16 m', '32 m']
  }
];
