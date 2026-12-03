// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'bufferDistance',
    label: 'bufferDistance',
    min: 0.01,
    max: 0.16,
    step: 0.005,
    default: 0.055
  },
  {
    id: 'maximumDirectionAngle',
    label: 'maximumDirectionAngle',
    min: 0.1,
    max: 0.75,
    step: 0.05,
    default: 0.45,
    unit: 'rad'
  },
  {
    id: 'ignoreDirection',
    label: 'ignoreDirection',
    min: 0,
    max: 1,
    step: 1,
    default: 1,
    options: ['false', 'true']
  }
];
