// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';
import type {RunLegendItem} from '../../legend';

export const parameters: GpuSceneParameter[] = [
  {id: 'yearCount', label: 'yearCount', min: 0, max: 24, step: 1, default: 12, unit: 'yr'},
  {
    id: 'crowdingMortalityRate',
    label: 'crowdingMortalityRate',
    min: 0,
    max: 1,
    step: 0.05,
    default: 0.25
  }
];

export const legend: RunLegendItem[] = [
  {label: 'Valley species', color: '#45d59e'},
  {label: 'Upland species', color: '#f8bb57'}
];
