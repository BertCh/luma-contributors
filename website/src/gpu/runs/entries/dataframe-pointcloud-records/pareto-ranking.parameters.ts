// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'maximumIterations', label: 'maximumIterations', min: 0, max: 3, step: 1, default: 3},
  {
    id: 'directions',
    label: 'directions',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['Min cost, max benefit', 'Min cost, min benefit']
  }
];
