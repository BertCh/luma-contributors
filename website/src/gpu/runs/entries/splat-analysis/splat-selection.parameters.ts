// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

// Per-frame settings: both horizontal box half sizes, and the inclusive opacity floor.
export const parameters: GpuSceneParameter[] = [
  {
    id: 'halfSizes',
    label: 'halfSizes',
    min: 90,
    max: 340,
    step: 10,
    default: 230,
    unit: 'm east/north'
  },
  {id: 'opacityRange', label: 'opacityRange', min: 0, max: 0.95, step: 0.05, default: 0}
];
