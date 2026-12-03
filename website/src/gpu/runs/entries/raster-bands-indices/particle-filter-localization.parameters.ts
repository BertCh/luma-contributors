// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'forward', label: 'forward', min: -2, max: 2, step: 0.25, default: 0.75, unit: 'm'},
  {
    id: 'standardDeviation',
    label: 'standardDeviation',
    min: 0.25,
    max: 2.5,
    step: 0.25,
    default: 0.75,
    unit: 'm'
  }
];
