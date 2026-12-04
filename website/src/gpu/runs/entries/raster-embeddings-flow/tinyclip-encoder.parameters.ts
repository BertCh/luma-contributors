// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'tokenIds',
    label: 'tokenIds',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['red', 'red red']
  },
  {id: 'epsilon', label: 'epsilon', min: 0.01, max: 2.01, step: 0.05, default: 0.26}
];
