// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'minimumClearance',
    label: 'minimumClearance',
    min: 0.12,
    max: 0.48,
    step: 0.01,
    default: 0.32
  },
  {
    id: 'smoothnessWeight',
    label: 'smoothnessWeight',
    min: 0,
    max: 0.075,
    step: 0.005,
    default: 0.015
  }
];
