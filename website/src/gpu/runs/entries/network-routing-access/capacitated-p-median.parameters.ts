// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'capacities', label: 'capacities', min: 1, max: 3, step: 1, default: 2, unit: 'quanta'},
  {
    id: 'fixedFacilities',
    label: 'fixedFacilities',
    min: 0,
    max: 1,
    step: 1,
    default: 1,
    options: ['choose two sites', 'fix outer sites']
  }
];
