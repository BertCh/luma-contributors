// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'maximumStepHeight',
    label: 'maximumStepHeight',
    min: 0,
    max: 0.75,
    step: 0.05,
    default: 0.25,
    unit: 'm'
  },
  {
    id: 'minimumHeadroom',
    label: 'minimumHeadroom',
    min: 0.25,
    max: 1,
    step: 0.05,
    default: 0.65,
    unit: 'm'
  }
];
