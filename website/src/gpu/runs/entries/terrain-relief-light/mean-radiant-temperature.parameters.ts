// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'azimuthDegrees',
    label: 'azimuthDegrees',
    min: 0,
    max: 360,
    step: 1,
    default: 135,
    unit: '°'
  },
  {
    id: 'altitudeDegrees',
    label: 'altitudeDegrees',
    min: 22,
    max: 72,
    step: 1,
    default: 35,
    unit: '°'
  },
  {
    id: 'wallTemperatureKelvin',
    label: 'wallTemperatureKelvin',
    min: 285,
    max: 345,
    step: 1,
    default: 315,
    unit: 'K'
  }
];
