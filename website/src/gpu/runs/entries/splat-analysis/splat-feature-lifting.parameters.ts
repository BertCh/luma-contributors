// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'minimumMaskVote', label: 'minimumMaskVote', min: 0.2, max: 0.95, step: 0.05, default: 0.5},
  {
    id: 'maskLogitThreshold',
    label: 'maskLogitThreshold',
    min: -0.5,
    max: 0.5,
    step: 0.05,
    default: 0
  }
];
