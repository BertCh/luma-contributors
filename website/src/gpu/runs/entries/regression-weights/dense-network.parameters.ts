// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'sineFrequencies', label: 'sineFrequencies', min: 1, max: 8, step: 0.25, default: 4},
  {
    id: 'layerNormEpsilons',
    label: 'layerNormEpsilons',
    min: 0.01,
    max: 1.01,
    step: 0.05,
    default: 0.16
  }
];
