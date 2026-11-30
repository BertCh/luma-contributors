// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

// Absolute linking distance and noise cutoff are both per-frame GPUSplatClustering settings.
export const parameters: GpuSceneParameter[] = [
  {id: 'linkDistance', label: 'linkDistance', min: 6, max: 24, step: 1, default: 16, unit: 'm'},
  {
    id: 'minimumClusterSize',
    label: 'minimumClusterSize',
    min: 1,
    max: 81,
    step: 1,
    default: 5
  }
];
