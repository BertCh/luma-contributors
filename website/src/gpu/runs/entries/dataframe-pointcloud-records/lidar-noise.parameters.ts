// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'beamHalfAngleRadians',
    label: 'beamHalfAngleRadians',
    min: 0,
    max: 0.1,
    step: 0.002,
    default: 0.04,
    unit: 'rad'
  },
  {
    id: 'rangeSigmaIntercept',
    label: 'rangeSigmaIntercept',
    min: 0,
    max: 0.055,
    step: 0.001,
    default: 0.012
  },
  {
    id: 'reflectanceDropout',
    label: 'reflectanceDropout',
    min: 0,
    max: 1,
    step: 0.05,
    default: 0.35
  }
];
