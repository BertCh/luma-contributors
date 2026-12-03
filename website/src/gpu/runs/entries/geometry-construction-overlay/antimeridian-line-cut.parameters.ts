// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'longitude',
    label: 'Data: longitude',
    min: -165,
    max: -15,
    step: 1,
    default: -145,
    unit: '°'
  },
  {id: 'latitude', label: 'Data: latitude', min: -36, max: 36, step: 1, default: 24, unit: '°'}
];
