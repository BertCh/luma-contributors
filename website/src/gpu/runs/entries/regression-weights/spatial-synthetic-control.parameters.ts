// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'preTreatmentPeriodCount',
    label: 'preTreatmentPeriodCount',
    min: 2,
    max: 6,
    step: 1,
    default: 4
  },
  {id: 'maximumIterations', label: 'maximumIterations', min: 0, max: 24, step: 1, default: 16}
];
