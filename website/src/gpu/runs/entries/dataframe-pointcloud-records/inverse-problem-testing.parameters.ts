// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'maximumStepSize', label: 'maximumStepSize', min: 0.125, max: 1, step: 0.125, default: 0.5},
  {
    id: 'minimumStepSize',
    label: 'minimumStepSize',
    min: 0.00390625,
    max: 0.0625,
    step: 0.00390625,
    default: 0.03125
  }
];
