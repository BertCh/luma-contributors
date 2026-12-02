// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'rainfallRate',
    label: 'rainfallRate',
    min: 0.01,
    max: 0.15,
    step: 0.01,
    default: 0.07,
    unit: 'm/s'
  },
  {
    id: 'dissolutionRate',
    label: 'dissolutionRate',
    min: 0.1,
    max: 2,
    step: 0.1,
    default: 0.8,
    unit: '1/s'
  }
];
