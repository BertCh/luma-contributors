// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';
import type {RunLegendItem} from '../../legend';

export const parameters: GpuSceneParameter[] = [
  {id: 'stepCount', label: 'stepCount', min: 0, max: 32, step: 1, default: 12},
  {id: 'seed', label: 'seed', min: 0, max: 15, step: 1, default: 7}
];

export const legend: RunLegendItem[] = [
  {label: 'Empty ground', color: '#bcb29b'},
  {label: 'Trees', color: '#267052'},
  {label: 'Fire', color: '#e05d27'}
];
