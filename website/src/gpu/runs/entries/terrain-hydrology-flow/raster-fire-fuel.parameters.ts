// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'fuelBedDepthMeters',
    label: 'fuelBedDepthMeters',
    min: 0.1,
    max: 0.6,
    step: 0.025,
    default: 0.3,
    unit: 'm'
  },
  {
    id: 'moistureOfExtinction',
    label: 'moistureOfExtinction',
    min: 0.1,
    max: 0.4,
    step: 0.01,
    default: 0.25,
    unit: 'kg/kg'
  }
];
