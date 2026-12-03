// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'preservedNodes',
    label: 'preservedNodes',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['contract west bend', 'keep west bend']
  },
  {
    id: 'weights',
    label: 'directional weights',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['two-way east link', 'one-way east link']
  }
];
