// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'normalGradientTolerance',
    label: 'normalGradientTolerance',
    min: 0.05,
    max: 3,
    step: 0.05,
    default: 1.5
  },
  {id: 'stepLength', label: 'stepLength', min: 0.025, max: 0.095, step: 0.005, default: 0.08}
];
