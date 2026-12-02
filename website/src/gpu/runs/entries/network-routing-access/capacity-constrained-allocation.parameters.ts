// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'stepSize', label: 'stepSize', min: 0.05, max: 1.5, step: 0.05, default: 0.65},
  {
    id: 'relativeTolerance',
    label: 'relativeTolerance',
    min: 0,
    max: 1,
    step: 0.025,
    default: 0.125
  }
];
