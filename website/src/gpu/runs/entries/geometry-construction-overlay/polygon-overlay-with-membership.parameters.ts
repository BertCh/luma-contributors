// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'operation',
    label: 'operation',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['intersection', 'union']
  },
  {id: 'shift', label: 'Data: shift', min: -2, max: 2, step: 0.25, default: 0}
];
