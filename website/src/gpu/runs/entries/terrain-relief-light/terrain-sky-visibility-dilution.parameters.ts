// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'elevationMaskDegrees',
    label: 'elevationMaskDegrees',
    min: 0,
    max: 45,
    step: 1,
    default: 10,
    unit: '°'
  },
  {
    id: 'maximumDistance',
    label: 'maximumDistance',
    min: 10,
    max: 220,
    step: 10,
    default: 160,
    unit: ' m'
  }
];
