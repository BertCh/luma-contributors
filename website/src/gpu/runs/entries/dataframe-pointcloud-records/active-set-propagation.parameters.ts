// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'maximumIterations', label: 'maximumIterations', min: 0, max: 24, step: 2, default: 8},
  {
    id: 'dispatchMode',
    label: 'dispatchMode',
    min: 0,
    max: 2,
    step: 1,
    default: 0,
    options: ['active-set', 'adaptive', 'whole-grid']
  }
];
