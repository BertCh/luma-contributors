// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'minimumWeight',
    label: 'minimumWeight',
    min: 0,
    max: 2,
    step: 0.05,
    default: 0.25,
    unit: 'px'
  },
  {
    id: 'minimumMaximumWeight',
    label: 'minimumMaximumWeight',
    min: 0,
    max: 0.5,
    step: 0.01,
    default: 0
  }
];
