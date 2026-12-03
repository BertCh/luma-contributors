// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'streets', label: 'streets', min: 0.25, max: 4, step: 0.25, default: 1},
  {
    id: 'turnPairs',
    label: 'turnPairs',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['left then right', 'right then left']
  }
];
