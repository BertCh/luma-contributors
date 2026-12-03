// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'maximumIterations', label: 'maximumIterations', min: 0, max: 48, step: 4, default: 32},
  {
    id: 'velocityJitter',
    label: 'velocityJitter',
    min: 0,
    max: 6,
    step: 0.5,
    default: 2.5,
    unit: 'm/s'
  }
];
