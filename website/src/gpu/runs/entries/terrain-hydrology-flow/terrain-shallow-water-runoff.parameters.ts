// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'timeStep',
    label: 'timeStep',
    min: 0.025,
    max: 0.105,
    step: 0.005,
    default: 0.075,
    unit: 's'
  },
  {
    id: 'manningRoughness',
    label: 'manningRoughness',
    min: 0,
    max: 0.24,
    step: 0.01,
    default: 0.06,
    unit: 's/m^(1/3)'
  }
];
