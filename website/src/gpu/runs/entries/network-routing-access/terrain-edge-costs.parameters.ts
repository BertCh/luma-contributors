// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'maximumSegmentLength',
    label: 'maximumSegmentLength',
    min: 0.25,
    max: 3,
    step: 0.25,
    default: 0.75,
    unit: 'm'
  },
  {
    id: 'method',
    label: 'method',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['nearest', 'bilinear']
  }
];
