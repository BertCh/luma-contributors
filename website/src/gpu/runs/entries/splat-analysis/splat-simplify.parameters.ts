// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'key.voxel.cellSize',
    label: 'key.voxel.cellSize',
    min: 24,
    max: 72,
    step: 4,
    default: 48,
    unit: 'm'
  },
  {
    id: 'maximumMergedScale',
    label: 'maximumMergedScale',
    min: 8,
    max: 64,
    step: 2,
    default: 36,
    unit: 'm'
  },
  {
    id: 'key.semanticClass',
    label: 'key.semanticClass',
    min: 0,
    max: 1,
    step: 1,
    default: 1,
    options: ['false', 'true']
  }
];
