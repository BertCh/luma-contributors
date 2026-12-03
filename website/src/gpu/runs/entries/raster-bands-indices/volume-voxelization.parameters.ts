// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'voxelSize', label: 'voxelSize', min: 0.27, max: 0.39, step: 0.02, default: 0.33, unit: 'm'},
  {
    id: 'input.heightRanges',
    label: 'input.heightRanges',
    min: 2,
    max: 4.25,
    step: 0.25,
    default: 3.75,
    unit: 'm'
  }
];
