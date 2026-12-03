// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'epsilon', label: 'epsilon', min: 0.015, max: 0.24, step: 0.005, default: 0.05},
  {
    id: 'maximumIterations',
    label: 'maximumIterations',
    min: 1,
    max: 32,
    step: 1,
    default: 16
  }
];
