// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'truncationPixels',
    label: 'truncationPixels',
    min: 2,
    max: 14,
    step: 0.5,
    default: 4,
    unit: ' px'
  },
  {id: 'minimumOverlap', label: 'minimumOverlap', min: 0.2, max: 1, step: 0.05, default: 0.55}
];
