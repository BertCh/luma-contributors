// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'parameters', label: 'parameters', min: 0, max: 6, step: 1, default: 2, unit: 'ticks'},
  {
    id: 'rightMask',
    label: 'rightMask',
    min: 0,
    max: 2,
    step: 1,
    default: 1,
    options: ['All rows', 'Skip flagged duplicates', 'Keep alternating rows']
  }
];
