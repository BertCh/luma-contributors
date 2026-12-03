// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';
import type {RunLegendItem} from '../../legend';

export const TOLERANCE_CHOICES = ['1e-10', '4', '1024'] as const;

export const parameters: GpuSceneParameter[] = [
  {id: 'maximumIterations', label: 'maximumIterations', min: 1, max: 8, step: 1, default: 8},
  {
    id: 'toleranceSquared',
    label: 'toleranceSquared',
    min: 0,
    max: TOLERANCE_CHOICES.length - 1,
    step: 1,
    default: 0,
    options: TOLERANCE_CHOICES
  }
];

export const legend: RunLegendItem[] = [
  {label: 'Gradient', color: '#0d9d92'},
  {label: 'Residual', color: '#d17929'}
];
