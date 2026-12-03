// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'geometryColumn',
    label: 'geometryColumn',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['observed', 'aligned']
  },
  {id: 'rowCount', label: 'rowCount', min: 16, max: 64, step: 8, default: 40}
];
