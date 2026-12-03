// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'tileSize', label: 'tileSize', min: 8, max: 24, step: 4, default: 16, unit: 'cells'},
  {
    id: 'spillElevation',
    label: 'Data: spill elevation',
    min: 16,
    max: 36,
    step: 1,
    default: 26,
    unit: 'm'
  }
];
