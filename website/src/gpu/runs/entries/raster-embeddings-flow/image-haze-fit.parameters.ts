// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'minimumTransmission',
    label: 'minimumTransmission',
    min: 0.02,
    max: 0.6,
    step: 0.02,
    default: 0.08
  },
  {
    id: 'maximumExtinction',
    label: 'maximumExtinction',
    min: 0.0001,
    max: 0.00032,
    step: 0.00001,
    default: 0.00032,
    unit: 'm⁻¹'
  }
];
