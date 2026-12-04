// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'heightThreshold',
    label: 'heightThreshold',
    min: 2,
    max: 22,
    step: 1,
    default: 12,
    unit: 'm'
  },
  {
    id: 'percentileProbabilities',
    label: 'percentileProbabilities',
    min: 0,
    max: 1,
    step: 0.05,
    default: 0.75
  }
];
