// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'input.status.count', label: 'Data: live faces', min: 3, max: 8, step: 1, default: 8},
  {
    id: 'input.status.vertexCount',
    label: 'Data: live vertices',
    min: 4,
    max: 9,
    step: 1,
    default: 9
  }
];
