// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'lengthToBreadth', label: 'lengthToBreadth', min: 1, max: 2, step: 0.05, default: 1.5},
  {
    id: 'headDirectionRadians',
    label: 'headDirectionRadians',
    min: -3.1,
    max: 3.1,
    step: 0.1,
    default: 0.5,
    unit: 'rad'
  }
];
