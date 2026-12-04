// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'maximumIterations', label: 'maximumIterations', min: 0, max: 6, step: 1, default: 4},
  {
    id: 'maximumReprojectionResidual',
    label: 'maximumReprojectionResidual',
    min: 0.0001,
    max: 0.01,
    step: 0.0001,
    default: 0.002,
    unit: 'px'
  }
];
