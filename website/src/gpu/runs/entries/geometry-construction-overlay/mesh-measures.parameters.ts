// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'mesh.status.count', label: 'Data: live faces', min: 1, max: 4, step: 1, default: 4},
  {
    id: 'mesh.triangles',
    label: 'Data: winding',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['outward', 'reversed']
  }
];
