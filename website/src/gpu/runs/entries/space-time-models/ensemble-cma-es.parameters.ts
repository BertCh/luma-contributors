// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'maximumIterations', label: 'maximumIterations', min: 1, max: 32, step: 1, default: 12},
  {id: 'initialStepSize', label: 'initialStepSize', min: 0.05, max: 1.2, step: 0.05, default: 0.6},
  {
    id: 'strategy',
    label: 'strategy',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['cma-es', 'particle-swarm']
  }
];
