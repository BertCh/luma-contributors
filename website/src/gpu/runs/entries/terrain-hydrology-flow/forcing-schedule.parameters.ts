// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'elapsedTime', label: 'elapsedTime', min: 1, max: 7, step: 0.125, default: 2, unit: 's'},
  {
    id: 'interpolation',
    label: 'interpolation',
    min: 0,
    max: 1,
    step: 1,
    default: 1,
    options: ['hold', 'linear']
  }
];
