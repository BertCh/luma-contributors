// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'halo', label: 'halo', min: 0, max: 3, step: 1, default: 3, unit: 'px'},
  {
    id: 'blend',
    label: 'blend',
    min: 0,
    max: 3,
    step: 1,
    default: 2,
    options: ['none', 'linear', 'cosine', 'gaussian']
  }
];
