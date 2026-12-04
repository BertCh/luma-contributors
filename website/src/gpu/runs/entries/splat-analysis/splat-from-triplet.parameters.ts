// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'triplets.positions.2.x',
    label: 'Second X',
    min: -1,
    max: 1,
    step: 0.05,
    default: 0.4,
    unit: 'm'
  },
  {
    id: 'triplets.positions.2.y',
    label: 'Second Y',
    min: -1,
    max: 1,
    step: 0.05,
    default: 0.65,
    unit: 'm'
  }
];
