// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'periodCount', label: 'periodCount', min: 2, max: 4, step: 1, default: 4},
  {
    id: 'missingPanel',
    label: 'missingPanel',
    min: 0,
    max: 1,
    step: 1,
    default: 1,
    options: ['complete-case', 'interpolate']
  }
];
