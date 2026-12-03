// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'radii', label: 'radii', min: 0.05, max: 0.4, step: 0.01, default: 0.2},
  {
    id: 'standardDeviation',
    label: 'standardDeviation',
    min: 0.01,
    max: 0.25,
    step: 0.01,
    default: 0.07
  }
];
