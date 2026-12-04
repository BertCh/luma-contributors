// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'angleTolerance',
    label: 'angleTolerance',
    min: 0,
    max: 0.35,
    step: 0.01,
    default: 0.18,
    unit: 'rad'
  },
  {
    id: 'maximumDisplacement',
    label: 'maximumDisplacement',
    min: 0,
    max: 0.1,
    step: 0.002,
    default: 0.06,
    unit: 'units'
  }
];
