// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'scenario', label: 'scenario', min: 0, max: 142, step: 1, default: 71},
  {
    id: 'observationNoiseFraction',
    label: 'observationNoiseFraction',
    min: 0,
    max: 0.25,
    step: 0.01,
    default: 0.15
  }
];
