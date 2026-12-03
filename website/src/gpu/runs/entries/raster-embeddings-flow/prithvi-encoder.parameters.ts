// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'temporalCoordinates.dayOfYear',
    label: 'temporalCoordinates.dayOfYear',
    min: 1,
    max: 365,
    step: 1,
    default: 193
  },
  {
    id: 'locationCoordinates.longitude',
    label: 'locationCoordinates.longitude',
    min: -155,
    max: -65,
    step: 1,
    default: -117,
    unit: '°'
  }
];
