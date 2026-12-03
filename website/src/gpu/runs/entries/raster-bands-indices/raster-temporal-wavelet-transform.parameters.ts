// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'frameCount', label: 'frameCount', min: 1, max: 5, step: 1, default: 5},
  {
    id: 'direction',
    label: 'direction',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['forward', 'inverse']
  }
];
