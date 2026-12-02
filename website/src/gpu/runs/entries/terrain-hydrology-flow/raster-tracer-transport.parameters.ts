// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'timeStep', label: 'timeStep', min: 2, max: 10, step: 0.25, default: 6, unit: 's'},
  {
    id: 'diffusivity',
    label: 'diffusivity',
    min: 0,
    max: 1.2,
    step: 0.05,
    default: 0.35,
    unit: 'm²/s'
  }
];
