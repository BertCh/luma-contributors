// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'minimumPersonCount',
    label: 'minimumPersonCount',
    min: 1,
    max: 4,
    step: 1,
    default: 2,
    unit: 'people'
  },
  {
    id: 'aggregateValidity',
    label: 'aggregateValidity',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['false', 'true']
  }
];
