// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'threshold', label: 'threshold', min: -0.02, max: 0.04, step: 0.001, default: 0.018},
  {
    id: 'points.label',
    label: 'points.label',
    min: 0,
    max: 1,
    step: 1,
    default: 1,
    options: ['negative', 'positive']
  }
];
