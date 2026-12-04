// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'regularization',
    label: 'regularization',
    min: 0.025,
    max: 1.5,
    step: 0.025,
    default: 0.125
  },
  {id: 'maximumIterations', label: 'maximumIterations', min: 0, max: 8, step: 1, default: 3}
];
