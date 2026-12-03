// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

// Bound to getGPUTerrainSummitsParameterValues({radius, minimumDrop}) and GPUTerrainSummits({incompleteNeighborhood}).
export const parameters: GpuSceneParameter[] = [
  {id: 'radius', label: 'radius', min: 180, max: 1200, step: 60, default: 420, unit: ' m'},
  {id: 'minimumDrop', label: 'minimumDrop', min: 0, max: 120, step: 5, default: 10, unit: ' m'},
  {id: 'noise', label: 'Data: noise', min: 0, max: 80, step: 2, default: 20, unit: ' m'},
  {
    id: 'incompleteNeighborhood',
    label: 'incompleteNeighborhood',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['reject', 'ignore']
  }
];
