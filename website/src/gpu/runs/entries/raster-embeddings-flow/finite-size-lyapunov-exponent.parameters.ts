// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'timeBudget', label: 'timeBudget', min: 0.5, max: 3, step: 0.05, default: 1.75, unit: 's'},
  {
    id: 'separationRatio',
    label: 'separationRatio',
    min: 1.1,
    max: 1.65,
    step: 0.05,
    default: 1.25
  }
];
