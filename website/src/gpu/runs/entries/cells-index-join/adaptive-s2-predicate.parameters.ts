// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'predicate',
    label: 'predicate',
    min: 0,
    max: 1,
    step: 1,
    default: 1,
    options: ['orientation', 'crossing']
  },
  {
    id: 'third',
    label: 'third',
    min: 600,
    max: 6000,
    step: 100,
    default: 2200,
    unit: 'µ°'
  }
];
