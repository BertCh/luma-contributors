// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'origin[2]', label: 'origin[2]', min: -0.4, max: 0.4, step: 0.01, default: 0.22, unit: 'm'},
  {
    id: 'windingTolerance',
    label: 'windingTolerance',
    min: 0,
    max: 0.25,
    step: 0.005,
    default: 0.125
  }
];
