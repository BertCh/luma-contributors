// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'bandwidths', label: 'bandwidths', min: 0.24, max: 0.64, step: 0.02, default: 0.38},
  {
    id: 'kernel',
    label: 'kernel',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['gaussian', 'bisquare']
  }
];
