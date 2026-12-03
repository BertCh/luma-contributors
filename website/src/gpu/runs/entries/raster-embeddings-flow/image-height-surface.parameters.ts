// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'calibration.scale', label: 'calibration.scale', min: 0.5, max: 1.5, step: 0.05, default: 1},
  {
    id: 'calibration.offset',
    label: 'calibration.offset',
    min: -4,
    max: 4,
    step: 0.25,
    default: 0,
    unit: 'm'
  }
];
