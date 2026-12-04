// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'encoding',
    label: 'encoding',
    min: 0,
    max: 1,
    step: 1,
    default: 1,
    options: ['intensity', 'decibels']
  },
  {id: 'inputComplete', label: 'inputComplete', min: 0, max: 1, step: 1, default: 1}
];
