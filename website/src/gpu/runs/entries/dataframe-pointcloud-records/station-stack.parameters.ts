// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'duplicateObservations',
    label: 'duplicateObservations',
    min: 0,
    max: 2,
    step: 1,
    default: 0,
    options: ['mean', 'first', 'last']
  },
  {id: 'windowLength', label: 'windowLength', min: 1, max: 5, step: 1, default: 2, unit: 'periods'}
];
