// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'metric',
    label: 'metric',
    min: 0,
    max: 2,
    step: 1,
    default: 1,
    options: ['additive', 'multiplicative', 'power']
  },
  {id: 'seedWeights', label: 'seedWeights', min: 0.08, max: 0.56, step: 0.01, default: 0.42}
];
