// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'timeStep', label: 'timeStep', min: 0.25, max: 1.5, step: 0.05, default: 1, unit: 's'},
  {
    id: 'rainfallRate',
    label: 'rainfallRate',
    min: 0,
    max: 0.0001,
    step: 0.00001,
    default: 0.00006,
    unit: 'm/s'
  }
];
