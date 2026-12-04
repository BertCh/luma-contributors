// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'weights.message', label: 'weights.message', min: -1.5, max: 1.5, step: 0.05, default: 0.8},
  {
    id: 'weights.updateBias',
    label: 'weights.updateBias',
    min: -0.5,
    max: 0.5,
    step: 0.05,
    default: 0
  }
];
