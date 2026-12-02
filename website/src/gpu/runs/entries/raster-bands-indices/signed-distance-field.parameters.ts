// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'maximumDistance',
    label: 'maximumDistance',
    min: 0.02,
    max: 0.24,
    step: 0.01,
    default: 0.15
  },
  {id: 'grid.width', label: 'grid.width', min: 16, max: 96, step: 4, default: 64, unit: 'cells'}
];
