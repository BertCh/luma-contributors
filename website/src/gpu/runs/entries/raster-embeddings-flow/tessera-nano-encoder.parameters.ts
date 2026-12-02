// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'sentinel2.observationCount',
    label: 'sentinel2.observationCount',
    min: 1,
    max: 8,
    step: 1,
    default: 8
  },
  {
    id: 'sentinel1Descending.observationCount',
    label: 'sentinel1Descending.observationCount',
    min: 0,
    max: 4,
    step: 1,
    default: 4
  }
];
