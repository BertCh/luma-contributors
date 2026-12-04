// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'maximumCoreWidth',
    label: 'maximumCoreWidth',
    min: 4,
    max: 10,
    step: 1,
    default: 6,
    unit: 'px'
  },
  {
    id: 'maximumCoreHeight',
    label: 'maximumCoreHeight',
    min: 3,
    max: 7,
    step: 1,
    default: 4,
    unit: 'px'
  }
];
