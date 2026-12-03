// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'model',
    label: 'model',
    min: 0,
    max: 2,
    step: 1,
    default: 0,
    options: ['SLX', 'Durbin', 'SDEM']
  },
  {
    id: 'laggedPredictorColumns',
    label: 'laggedPredictorColumns',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['[0]', '[1]']
  }
];
