// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'groundClass',
    label: 'groundClass',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['2', '5']
  },
  {id: 'cellSize', label: 'grid.cellSize', min: 1.25, max: 2.75, step: 0.25, default: 2, unit: 'm'}
];
