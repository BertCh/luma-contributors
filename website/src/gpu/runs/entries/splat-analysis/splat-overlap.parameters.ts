// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'minimumOverlap', label: 'minimumOverlap', min: 0, max: 1, step: 0.05, default: 0.5},
  {
    id: 'weightedBy',
    label: 'weightedBy',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['none', 'opacity']
  }
];
