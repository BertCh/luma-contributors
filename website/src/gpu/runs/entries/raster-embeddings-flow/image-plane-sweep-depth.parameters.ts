// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'display',
    label: 'display',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['axial depth', 'ambiguity']
  },
  {id: 'maximumDepth', label: 'maximumDepth', min: 3.5, max: 8.5, step: 0.25, default: 7},
  {
    id: 'maximumPhotometricError',
    label: 'maximumPhotometricError',
    min: 0.005,
    max: 0.145,
    step: 0.005,
    default: 0.045
  }
];
