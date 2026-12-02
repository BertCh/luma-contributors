// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'gradient.smoothingRadius',
    label: 'gradient.smoothingRadius',
    min: 0,
    max: 4,
    step: 1,
    default: 3,
    unit: 'cells'
  },
  {id: 'maximumIterations', label: 'maximumIterations', min: 0, max: 1, step: 1, default: 1}
];
