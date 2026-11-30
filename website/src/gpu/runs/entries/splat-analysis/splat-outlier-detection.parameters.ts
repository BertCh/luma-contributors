// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

// GPUSplatOutlierDetection thresholds, packed into the per-frame parameter view.
export const parameters: GpuSceneParameter[] = [
  {id: 'minimumNeighbors', label: 'minimumNeighbors', min: 0, max: 4, step: 1, default: 1},
  {id: 'maximumScale', label: 'maximumScale', min: 8, max: 30, step: 1, default: 14, unit: 'm'},
  {id: 'minimumOpacity', label: 'minimumOpacity', min: 0, max: 0.55, step: 0.01, default: 0.05}
];
