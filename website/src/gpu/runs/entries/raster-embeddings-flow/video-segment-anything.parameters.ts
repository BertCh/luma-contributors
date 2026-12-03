// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'stage',
    label: 'stage',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['initialize', 'track']
  },
  {id: 'maskPrompt', label: 'maskPrompt', min: 3, max: 12, step: 1, default: 7, unit: 'px'}
];
