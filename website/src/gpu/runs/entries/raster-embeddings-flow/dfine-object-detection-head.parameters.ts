// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'scoreThreshold', label: 'scoreThreshold', min: 0.15, max: 0.98, step: 0.01, default: 0.36},
  {
    id: 'outputCapacity',
    label: 'outputCapacity',
    min: 1,
    max: 9,
    step: 1,
    default: 6,
    unit: 'rows'
  }
];
