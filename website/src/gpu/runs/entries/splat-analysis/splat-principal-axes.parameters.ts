// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const DEGENERACY_TOLERANCES = [1e-5, 0.03, 0.15, 0.36] as const;

export const parameters: GpuSceneParameter[] = [
  {
    id: 'output',
    label: 'output',
    min: 0,
    max: 2,
    step: 1,
    default: 0,
    options: ['majorAxes', 'middleAxes', 'minorAxes']
  },
  {
    id: 'degeneracyTolerance',
    label: 'degeneracyTolerance',
    min: 0,
    max: DEGENERACY_TOLERANCES.length - 1,
    step: 1,
    default: 0,
    options: ['1e-5', '0.03', '0.15', '0.36']
  }
];
