// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'output.ids.length', label: 'output.ids.length', min: 32, max: 192, step: 16, default: 112},
  {
    id: 'workgroupSize',
    label: 'workgroupSize',
    min: 0,
    max: 3,
    step: 1,
    default: 3,
    options: ['8', '16', '32', '64']
  }
];
