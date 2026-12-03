// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'modelSize',
    label: 'modelSize',
    min: 0,
    max: 2,
    step: 1,
    default: 1,
    options: ['65 × 49', '33 × 25', '17 × 13']
  },
  {
    id: 'method',
    label: 'method',
    min: 0,
    max: 1,
    step: 1,
    default: 1,
    options: ['nearest', 'bilinear']
  }
];
