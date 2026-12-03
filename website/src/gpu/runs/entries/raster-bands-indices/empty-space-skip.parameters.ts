// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'input.grid.width',
    label: 'input.grid.width',
    min: 32,
    max: 96,
    step: 16,
    default: 64,
    unit: 'cells'
  },
  {
    id: 'output.chebyshevDistance',
    label: 'output.chebyshevDistance',
    min: 0,
    max: 1,
    step: 1,
    default: 1,
    options: ['false', 'true']
  }
];
