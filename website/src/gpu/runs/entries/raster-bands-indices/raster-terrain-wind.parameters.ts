// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'upperSurfaceElevation',
    label: 'upperSurfaceElevation',
    min: 14,
    max: 26,
    step: 0.5,
    default: 18,
    unit: 'm'
  },
  {
    id: 'eastWind',
    label: 'Data: east wind',
    min: -4,
    max: 4,
    step: 0.25,
    default: 2,
    unit: 'm/s'
  }
];
