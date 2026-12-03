// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'temperature', label: 'temperature', min: 0.5, max: 8, step: 0.25, default: 4},
  {
    id: 'noiseStandardDeviation',
    label: 'noiseStandardDeviation',
    min: 0.5,
    max: 2,
    step: 0.05,
    default: 1.25
  }
];
