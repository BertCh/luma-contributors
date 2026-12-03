// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'sigmaLevel', label: 'sigmaLevel', min: 0.5, max: 3, step: 0.05, default: 1.25},
  {
    id: 'minimumClearance',
    label: 'minimumClearance',
    min: 0.1,
    max: 0.65,
    step: 0.025,
    default: 0.25,
    unit: 'm'
  }
];
