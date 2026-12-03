// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'voxelSize', label: 'voxelSize', min: 0.06, max: 0.26, step: 0.02, default: 0.14, unit: 'm'},
  {id: 'origin', label: 'origin', min: -0.22, max: 0.04, step: 0.02, default: -0.08, unit: 'm'}
];
