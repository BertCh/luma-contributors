// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';
import type {RunLegendItem} from '../../legend';

export const parameters: GpuSceneParameter[] = [
  {id: 'threshold', label: 'threshold', min: 0.02, max: 0.72, step: 0.01, default: 0.15, unit: 'm'},
  {
    id: 'gravityStep',
    label: 'gravityStep',
    min: 0.025,
    max: 0.325,
    step: 0.025,
    default: 0.1,
    unit: 'm'
  }
];

export const legend: RunLegendItem[] = [
  {label: 'Ground return', color: '#ef9f43'},
  {label: 'Other return', color: '#5499d6'}
];
