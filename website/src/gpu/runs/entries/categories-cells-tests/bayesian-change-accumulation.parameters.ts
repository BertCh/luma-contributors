// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'priors', label: 'priors', min: 0.05, max: 0.85, step: 0.05, default: 0.35},
  {
    id: 'mask',
    label: 'mask',
    min: 0,
    max: 1,
    step: 1,
    default: 1,
    options: ['observe all', 'occlude one per object']
  }
];
