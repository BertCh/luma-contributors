// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'startOffset',
    label: 'startOffset',
    min: 0,
    max: 60,
    step: 2,
    default: 0,
    unit: 'm'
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
