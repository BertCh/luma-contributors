// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) Robert Christie
// SPDX-FileCopyrightText: Copyright (c) Rigi contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'altitudeDegrees',
    label: 'altitudeDegrees',
    min: 8,
    max: 42,
    step: 1,
    default: 18,
    unit: '°'
  },
  {
    id: 'maximumDistance',
    label: 'maximumDistance',
    min: 16,
    max: 96,
    step: 4,
    default: 60,
    unit: 'm'
  }
];
