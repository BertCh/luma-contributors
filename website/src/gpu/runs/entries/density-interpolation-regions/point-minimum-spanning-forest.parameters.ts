// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'neighborCount', label: 'neighborCount', min: 1, max: 6, step: 1, default: 3},
  {
    id: 'distanceThreshold',
    label: 'distanceThreshold',
    min: 0,
    max: 0.62,
    step: 0.01,
    default: 0.17
  }
];
