// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'weighting',
    label: 'weighting',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['uniform', 'cosine']
  },
  {
    id: 'maximumDistance',
    label: 'maximumDistance',
    min: 40,
    max: 1000,
    step: 10,
    default: 1000,
    unit: 'm'
  }
];
