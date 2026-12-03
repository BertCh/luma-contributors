// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'model.classCount', label: 'model.classCount', min: 2, max: 3, step: 1, default: 3},
  {
    id: 'model.hiddenWidths',
    label: 'model.hiddenWidths',
    min: 0,
    max: 1,
    step: 1,
    default: 1,
    options: ['[] (linear)', '[4] (ReLU)']
  }
];
