// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'overlapPolicy',
    label: 'source.overlapPolicy',
    min: 0,
    max: 1,
    step: 1,
    default: 1,
    options: ['lowest-feature-row', 'maximum']
  },
  {
    id: 'mask',
    label: 'mask',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['exclude 25 m footprint', 'include 25 m footprint']
  }
];
