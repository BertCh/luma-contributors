// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'minimumAlpha',
    label: 'minimumAlpha',
    min: 0,
    max: 204,
    step: 1,
    default: 1,
    unit: '/255'
  },
  {
    id: 'minimumOpacity',
    label: 'minimumOpacity',
    min: 0,
    max: 230,
    step: 1,
    default: 1,
    unit: '/255'
  },
  {
    id: 'output',
    label: 'output',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['fieldDensity', 'colors']
  }
];
