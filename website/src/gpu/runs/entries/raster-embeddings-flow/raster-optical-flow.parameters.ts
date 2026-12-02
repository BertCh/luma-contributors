// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'maximumIterations', label: 'maximumIterations', min: 1, max: 4, step: 1, default: 2},
  {
    id: 'normalization',
    label: 'normalization',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['zero-to-one', 'minus-one-to-one']
  }
];
