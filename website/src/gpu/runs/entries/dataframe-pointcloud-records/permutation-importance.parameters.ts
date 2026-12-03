// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'blockIds',
    label: 'blockIds',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['All rows', 'Within blocks']
  },
  {id: 'repeatCount', label: 'repeatCount', min: 1, max: 8, step: 1, default: 5}
];
