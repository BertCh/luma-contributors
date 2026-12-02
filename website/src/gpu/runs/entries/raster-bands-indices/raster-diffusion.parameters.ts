// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'timeStep', label: 'timeStep', min: 0.02, max: 0.24, step: 0.02, default: 0.16},
  {
    id: 'uniformDiffusivity',
    label: 'uniformDiffusivity',
    min: 0.1,
    max: 1,
    step: 0.1,
    default: 0.8
  }
];
