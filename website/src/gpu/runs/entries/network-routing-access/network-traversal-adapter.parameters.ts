// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'nodeCount', label: 'nodeCount', min: 4, max: 8, step: 1, default: 4},
  {
    id: 'adjacency',
    label: 'adjacency',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['float32 costs', 'uint32 presence']
  }
];
