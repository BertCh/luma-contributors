// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'minimumParallax',
    label: 'minimumParallax',
    min: 0,
    max: 25,
    step: 1,
    default: 8,
    unit: '°'
  },
  {
    id: 'maximumReprojectionResidual',
    label: 'maximumReprojectionResidual',
    min: 0,
    max: 5,
    step: 0.25,
    default: 2,
    unit: 'px'
  }
];
