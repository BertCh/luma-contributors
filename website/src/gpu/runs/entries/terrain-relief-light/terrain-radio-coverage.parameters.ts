// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'receiverHeight',
    label: 'receiverHeight',
    min: 1.5,
    max: 65,
    step: 0.5,
    default: 1.5,
    unit: ' m'
  },
  {
    id: 'diffractionMethod',
    label: 'diffractionMethod',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['deygout', 'single-knife-edge']
  }
];
