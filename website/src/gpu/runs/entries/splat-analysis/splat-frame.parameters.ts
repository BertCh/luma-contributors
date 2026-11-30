// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

// Bound to GPUSplatFrame: `supportSigma` and `lowPassVariance` are per-frame settings (the
// `parameters` view), `tileSize` is compile-time.
export const parameters: GpuSceneParameter[] = [
  {id: 'supportSigma', label: 'supportSigma', min: 1, max: 4, step: 0.25, default: 3},
  {
    id: 'lowPassVariance',
    label: 'lowPassVariance',
    min: 0,
    max: 4,
    step: 0.1,
    default: 0.3,
    unit: 'px²'
  },
  {
    id: 'tileSize',
    label: 'tileSize',
    min: 0,
    max: 2,
    step: 1,
    default: 0,
    options: ['8', '16', '32'],
    unit: 'px'
  }
];
