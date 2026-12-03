// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'points.coordinates[0]',
    label: 'points.coordinates[0]',
    min: 0,
    max: 47,
    step: 1,
    default: 19,
    unit: 'px'
  },
  {
    id: 'points.coordinates[1]',
    label: 'points.coordinates[1]',
    min: 0,
    max: 31,
    step: 1,
    default: 13,
    unit: 'px'
  },
  {
    id: 'points.labels',
    label: 'points.labels',
    min: 0,
    max: 1,
    step: 1,
    default: 1,
    options: ['negative', 'positive']
  }
];
