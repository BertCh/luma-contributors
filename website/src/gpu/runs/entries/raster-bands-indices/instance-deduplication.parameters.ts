// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'intersectionOverUnionThreshold',
    label: 'intersectionOverUnionThreshold',
    min: 0.1,
    max: 0.9,
    step: 0.01,
    default: 0.4
  },
  {
    id: 'classAgnostic',
    label: 'classAgnostic',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['false', 'true']
  }
];
