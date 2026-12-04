// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'cellSize', label: 'grid.cellSize', min: 1, max: 4, step: 1, default: 2, unit: 'm'},
  {
    id: 'groundClass',
    label: 'groundClass',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['2 (ground)', '1 (unclassified)']
  }
];
