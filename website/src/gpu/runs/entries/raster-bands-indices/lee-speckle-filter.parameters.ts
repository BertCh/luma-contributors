// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'radius', label: 'radius', min: 0, max: 8, step: 1, default: 2, unit: 'px'},
  {id: 'noiseVariance', label: 'noiseVariance', min: 0, max: 1, step: 0.05, default: 0.25},
  {
    id: 'borderMode',
    label: 'borderMode',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['nodata', 'clamp']
  }
];
