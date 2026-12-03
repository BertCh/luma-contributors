// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'preTreatmentPeriodCount',
    label: 'preTreatmentPeriodCount',
    min: 1,
    max: 3,
    step: 1,
    default: 2
  },
  {
    id: 'spatialWeights.weights',
    label: 'spatialWeights.weights',
    min: 0,
    max: 1,
    step: 0.1,
    default: 1
  }
];
