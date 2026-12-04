// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'mask',
    label: 'mask',
    min: 0,
    max: 2,
    step: 1,
    default: 0,
    options: ['Zero target', 'Dim target', 'Bright target']
  },
  {
    id: 'haze',
    label: 'Data: injected haze',
    min: 0,
    max: 0.2,
    step: 0.01,
    default: 0.08
  }
];
