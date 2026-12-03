// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'rainfallRate',
    label: 'rainfallRate',
    min: 0.16,
    max: 0.32,
    step: 0.01,
    default: 0.25,
    unit: 'm/s'
  },
  {
    id: 'rainfallRateRange',
    label: 'rainfallRateRange',
    min: 0.025,
    max: 0.13,
    step: 0.005,
    default: 0.125,
    unit: 'm/s'
  }
];
