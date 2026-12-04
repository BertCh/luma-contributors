// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'weldTolerance',
    label: 'weldTolerance',
    min: 0.025,
    max: 0.8,
    step: 0.025,
    default: 0.2,
    unit: 'm'
  },
  {id: 'input.status.count', label: 'Data: live faces', min: 3, max: 8, step: 1, default: 8}
];
