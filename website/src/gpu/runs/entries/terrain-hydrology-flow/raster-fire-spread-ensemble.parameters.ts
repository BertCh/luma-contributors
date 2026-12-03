// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'arrivalDeadline',
    label: 'arrivalDeadline',
    min: 20,
    max: 300,
    step: 5,
    default: 135,
    unit: 's'
  },
  {
    id: 'headDirectionRadians',
    label: 'headDirectionRadians',
    min: -3,
    max: 3,
    step: 0.1,
    default: 0.4,
    unit: 'rad'
  }
];
