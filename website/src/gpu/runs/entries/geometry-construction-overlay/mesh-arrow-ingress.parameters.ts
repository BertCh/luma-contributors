// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'worldMatrix[12]',
    label: 'worldMatrix[12]',
    min: 5.8,
    max: 8.6,
    step: 0.1,
    default: 7.2,
    unit: 'm'
  },
  {
    id: 'worldMatrix[13]',
    label: 'worldMatrix[13]',
    min: 3.4,
    max: 7.8,
    step: 0.1,
    default: 5.6,
    unit: 'm'
  }
];
