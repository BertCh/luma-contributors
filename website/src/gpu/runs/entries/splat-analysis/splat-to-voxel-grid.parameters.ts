// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'output',
    label: 'output',
    min: 0,
    max: 2,
    step: 1,
    default: 0,
    options: ['count', 'density', 'occupancy']
  },
  {id: 'supportSigma', label: 'supportSigma', min: 1, max: 4, step: 0.25, default: 3, unit: 'σ'},
  {
    id: 'minimumAlpha',
    label: 'minimumAlpha',
    min: 1 / 255,
    max: 1 / 255 + 0.6,
    step: 0.005,
    default: 1 / 255
  }
];
