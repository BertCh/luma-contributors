// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {GpuSceneParameter} from '../../../types';
import type {RunLegendItem} from '../../legend';

export const parameters: GpuSceneParameter[] = [
  {id: 'tileWidth', label: 'tileWidth', min: 32, max: 48, step: 8, default: 32, unit: 'px'},
  {id: 'halo', label: 'halo', min: 4, max: 12, step: 4, default: 8, unit: 'px'}
];

export const legend: RunLegendItem[] = [
  {label: 'Clear', color: '#467c64'},
  {label: 'Thick cloud', color: '#f5f0dd'},
  {label: 'Thin cloud', color: '#77bce1'},
  {label: 'Cloud shadow', color: '#625185'}
];
