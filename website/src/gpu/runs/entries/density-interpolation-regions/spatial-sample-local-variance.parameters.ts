// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'values', label: 'values', min: 0.5, max: 2, step: 0.1, default: 1.5},
  {
    id: 'inclusionProbabilities',
    label: 'inclusionProbabilities',
    min: 0.4,
    max: 0.8,
    step: 0.05,
    default: 0.6
  }
];
