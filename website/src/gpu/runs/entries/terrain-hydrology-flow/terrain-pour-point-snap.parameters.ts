// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'searchDistance',
    label: 'searchDistance',
    min: 0,
    max: 200,
    step: 25,
    default: 100,
    unit: 'm'
  },
  {
    id: 'accumulationConverged',
    label: 'accumulationConverged',
    min: 0,
    max: 1,
    step: 1,
    default: 1,
    options: ['false', 'true']
  }
];
