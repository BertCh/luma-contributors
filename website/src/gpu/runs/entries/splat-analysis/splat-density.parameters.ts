// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const DEFAULT_DENSITY_RADIUS = 24;

export const parameters: GpuSceneParameter[] = [
  {
    id: 'radius',
    label: 'radius',
    min: 4,
    max: 24,
    step: 1,
    default: DEFAULT_DENSITY_RADIUS,
    unit: 'm'
  },
  {
    id: 'includeSelf',
    label: 'includeSelf',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['false', 'true']
  }
];
