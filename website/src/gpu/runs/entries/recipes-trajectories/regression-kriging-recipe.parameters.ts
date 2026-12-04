// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'neighborCount', label: 'neighborCount', min: 1, max: 4, step: 1, default: 1},
  {
    id: 'model',
    label: 'model',
    min: 0,
    max: 2,
    step: 1,
    default: 2,
    options: ['spherical', 'exponential', 'gaussian']
  }
];
