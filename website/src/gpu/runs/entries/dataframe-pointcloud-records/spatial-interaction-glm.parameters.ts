// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'family',
    label: 'family',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['Poisson', 'Negative binomial']
  },
  {id: 'maximumIterations', label: 'maximumIterations', min: 0, max: 48, step: 1, default: 48}
];
