// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'seed', label: 'seed', min: 0, max: 31, step: 1, default: 0},
  {
    id: 'maximumIterations',
    label: 'maximumIterations',
    min: 4,
    max: 72,
    step: 1,
    default: 72,
    unit: 'sweeps'
  }
];
