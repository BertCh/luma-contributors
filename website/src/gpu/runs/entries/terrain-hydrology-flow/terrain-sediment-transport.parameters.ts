// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'sedimentCapacity',
    label: 'sedimentCapacity',
    min: 0.2,
    max: 2.6,
    step: 0.1,
    default: 1.4,
    unit: 's/m'
  },
  {
    id: 'depositionRate',
    label: 'depositionRate',
    min: 0.2,
    max: 2.2,
    step: 0.1,
    default: 1.2,
    unit: '1/s'
  }
];
