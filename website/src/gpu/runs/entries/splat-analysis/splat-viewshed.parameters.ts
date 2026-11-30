// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'visibilityThreshold',
    label: 'visibilityThreshold',
    min: 0.1,
    max: 0.9,
    step: 0.05,
    default: 0.5
  },
  {id: 'depthBias', label: 'depthBias', min: -4, max: 8, step: 0.25, default: 5, unit: 'm'}
];
