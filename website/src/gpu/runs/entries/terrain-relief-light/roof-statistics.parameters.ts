// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'zFactor', label: 'zFactor', min: 0.25, max: 2, step: 0.05, default: 1},
  {
    id: 'heightProbabilities',
    label: 'heightProbabilities',
    min: 0,
    max: 1,
    step: 0.05,
    default: 0.75
  }
];
