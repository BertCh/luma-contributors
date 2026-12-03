// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'method',
    label: 'method',
    min: 0,
    max: 2,
    step: 1,
    default: 0,
    options: ['composition', 'dual-composition', 'share']
  },
  {id: 'final', label: 'Data: final focal count', min: 0, max: 8, step: 1, default: 0}
];
