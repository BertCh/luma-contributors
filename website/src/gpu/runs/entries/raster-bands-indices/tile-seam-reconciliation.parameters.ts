// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'connectivity',
    label: 'connectivity',
    min: 0,
    max: 1,
    step: 1,
    default: 1,
    options: ['4', '8']
  },
  {id: 'maximumIterations', label: 'maximumIterations', min: 1, max: 4, step: 1, default: 4}
];
