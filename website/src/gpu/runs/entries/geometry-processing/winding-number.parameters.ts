// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'threshold', label: 'threshold', min: 0.5, max: 2.5, step: 1, default: 0.5},
  {
    id: 'maximumIterations',
    label: 'Iterations (64 primitives each)',
    min: 1,
    max: 2,
    step: 1,
    default: 2
  }
];
