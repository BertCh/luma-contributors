// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'configuration.imageSize',
    label: 'configuration.imageSize',
    min: 32,
    max: 64,
    step: 16,
    default: 32,
    unit: 'px'
  },
  {
    id: 'points.labels',
    label: 'points.labels',
    min: 0,
    max: 1,
    step: 1,
    default: 1,
    options: ['negative', 'positive']
  }
];
