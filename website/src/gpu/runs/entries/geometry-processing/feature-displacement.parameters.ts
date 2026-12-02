// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'minimumSeparation',
    label: 'minimumSeparation',
    min: 0.085,
    max: 0.195,
    step: 0.005,
    default: 0.155
  },
  {
    id: 'maximumDisplacement',
    label: 'maximumDisplacement',
    min: 0,
    max: 0.06,
    step: 0.005,
    default: 0.05
  }
];
