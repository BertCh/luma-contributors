// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'duration', label: 'duration', min: 0.25, max: 2, step: 0.125, default: 1.5, unit: 's'},
  {
    id: 'minimumLagrangianDeviation',
    label: 'minimumLagrangianDeviation',
    min: 0,
    max: 4,
    step: 0.1,
    default: 1.1
  }
];
