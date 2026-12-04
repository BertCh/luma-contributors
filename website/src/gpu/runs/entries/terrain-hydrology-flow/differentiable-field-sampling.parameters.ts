// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'positions.x',
    label: 'positions.x',
    min: 10.25,
    max: 15.75,
    step: 0.125,
    default: 12,
    unit: 'm'
  },
  {
    id: 'positions.y',
    label: 'positions.y',
    min: 12.25,
    max: 19.75,
    step: 0.125,
    default: 17,
    unit: 'm'
  }
];
