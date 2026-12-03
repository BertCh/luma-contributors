// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'model.kind',
    label: 'model.kind',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['weights', 'cosine-otsu']
  },
  {
    id: 'afterMask',
    label: 'afterMask',
    min: 0,
    max: 1,
    step: 1,
    default: 1,
    options: ['false', 'true']
  }
];
