// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'pixelInterpretation',
    label: 'pixelInterpretation',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['point', 'area']
  },
  {
    id: 'denominatorTolerance',
    label: 'denominatorTolerance',
    min: 0,
    max: 0.55,
    step: 0.01,
    default: 0
  }
];
