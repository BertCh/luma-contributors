// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'selfWeight', label: 'selfWeight', min: 0.5, max: 4.5, step: 0.25, default: 2.5},
  {
    id: 'randomization.model',
    label: 'randomization.model',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['paired-support-label-exchange', 'pooled-row-permutation']
  }
];
