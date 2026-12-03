// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'method',
    label: 'method',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['mahalanobis', 'nearest-label']
  },
  {id: 'ridgeLambda', label: 'ridgeLambda', min: 0, max: 0.12, step: 0.002, default: 0.02}
];
