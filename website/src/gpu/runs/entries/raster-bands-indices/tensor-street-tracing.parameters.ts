// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'separationDistance',
    label: 'separationDistance',
    min: 0.5,
    max: 2.5,
    step: 0.25,
    default: 1.25,
    unit: 'cell widths'
  },
  {
    id: 'stepLength',
    label: 'stepLength',
    min: 0.25,
    max: 0.5,
    step: 0.025,
    default: 0.375,
    unit: 'cell widths'
  }
];
