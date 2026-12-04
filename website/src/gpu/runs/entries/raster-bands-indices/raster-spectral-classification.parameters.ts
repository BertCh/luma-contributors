// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'method',
    label: 'method',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['minimum-distance', 'spectral-angle']
  },
  {id: 'classCount', label: 'classCount', min: 2, max: 3, step: 1, default: 3}
];
