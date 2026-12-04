// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'window.bands',
    label: 'window.bands',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['[1, 0]', '[0, 1]']
  },
  {
    id: 'window.alphaBand',
    label: 'window.alphaBand',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['auto', 'null']
  }
];
