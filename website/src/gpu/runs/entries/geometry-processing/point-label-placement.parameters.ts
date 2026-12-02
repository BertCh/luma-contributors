// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'gap', label: 'gap', min: 0, max: 1 / 16, step: 1 / 128, default: 1 / 64},
  {
    id: 'candidatePositions',
    label: 'candidatePositions',
    min: 0,
    max: 2,
    step: 1,
    default: 2,
    options: ['Upper right', 'Four corners', 'Eight positions']
  }
];
