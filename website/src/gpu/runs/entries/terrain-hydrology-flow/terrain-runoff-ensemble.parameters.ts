// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'depthThreshold',
    label: 'depthThreshold',
    min: 0.2,
    max: 0.8,
    step: 0.025,
    default: 0.5,
    unit: 'm'
  },
  {
    id: 'rainfallRate',
    label: 'rainfallRate',
    min: 0,
    max: 6,
    step: 0.25,
    default: 2,
    unit: 'm/s'
  }
];
