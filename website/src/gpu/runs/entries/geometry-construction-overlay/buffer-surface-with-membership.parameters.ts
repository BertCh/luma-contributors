// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'distances', label: 'distances', min: -1.5, max: 2.5, step: 0.25, default: 1, unit: 'units'},
  {
    id: 'dissolve',
    label: 'dissolve',
    min: 0,
    max: 1,
    step: 1,
    default: 1,
    options: ['false', 'true']
  }
];
