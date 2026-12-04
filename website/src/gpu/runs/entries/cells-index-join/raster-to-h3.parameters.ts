// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'centerSampling.mask',
    label: 'centerSampling.mask',
    min: 0,
    max: 2,
    step: 1,
    default: 1,
    options: ['Fractional only', 'Sample fine cells', 'Sample all centers']
  },
  {id: 'input.scale', label: 'input.scale', min: 0.5, max: 1.5, step: 0.1, default: 1}
];
