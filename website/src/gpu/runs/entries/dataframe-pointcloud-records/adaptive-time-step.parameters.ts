// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'maximumTimeStep',
    label: 'maximumTimeStep',
    min: 0.025,
    max: 0.125,
    step: 0.005,
    default: 0.1,
    unit: 's'
  },
  {id: 'errorTolerance', label: 'errorTolerance', min: 0.01, max: 0.15, step: 0.005, default: 0.045}
];
