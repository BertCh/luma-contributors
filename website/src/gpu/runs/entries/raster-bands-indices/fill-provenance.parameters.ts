// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'method',
    label: 'method',
    min: 0,
    max: 2,
    step: 1,
    default: 1,
    options: ['nearest', 'inverse-distance', 'gdal-four-quadrant']
  },
  {
    id: 'maximumDistance',
    label: 'maximumDistance',
    min: 1,
    max: 8,
    step: 1,
    default: 4,
    unit: 'pixels'
  }
];
