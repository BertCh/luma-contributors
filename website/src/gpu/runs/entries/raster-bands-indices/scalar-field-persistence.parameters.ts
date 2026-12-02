// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'persistenceThreshold',
    label: 'persistenceThreshold',
    min: 0,
    max: 0.5,
    step: 0.01,
    default: 0.14
  },
  {
    id: 'filtration',
    label: 'filtration',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['sublevel', 'superlevel']
  }
];
