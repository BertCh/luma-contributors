// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'inlierThreshold',
    label: 'inlierThreshold',
    min: 3,
    max: 45,
    step: 1,
    default: 15,
    unit: 'px'
  },
  {
    id: 'focalLengthX',
    label: 'focalLengthX',
    min: 490,
    max: 750,
    step: 5,
    default: 620,
    unit: 'px'
  }
];
