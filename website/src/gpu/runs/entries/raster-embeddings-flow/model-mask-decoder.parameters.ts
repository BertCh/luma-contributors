// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'confidenceThreshold',
    label: 'confidenceThreshold',
    min: 0.35,
    max: 0.94,
    step: 0.01,
    default: 0.58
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
