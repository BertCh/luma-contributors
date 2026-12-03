// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'spacingX', label: 'spacingX', min: 0.03, max: 0.15, step: 0.005, default: 0.06, unit: 'm'},
  {id: 'spacingY', label: 'spacingY', min: 0.03, max: 0.15, step: 0.005, default: 0.08, unit: 'm'},
  {
    id: 'boundary',
    label: 'boundary',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['one-sided', 'periodic']
  }
];
