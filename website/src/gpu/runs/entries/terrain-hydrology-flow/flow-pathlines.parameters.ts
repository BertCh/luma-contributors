// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'mode',
    label: 'mode',
    min: 0,
    max: 2,
    step: 1,
    default: 0,
    options: ['pathline', 'streakline', 'ribbon']
  },
  {id: 'startTime', label: 'startTime', min: 0, max: 0.8, step: 0.1, default: 0, unit: 's'},
  {id: 'endTime', label: 'endTime', min: 1.2, max: 3, step: 0.1, default: 2.7, unit: 's'}
];
