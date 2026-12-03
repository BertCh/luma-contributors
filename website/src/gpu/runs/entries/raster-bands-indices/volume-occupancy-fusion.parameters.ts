// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';
import type {RunLegendItem} from '../../legend';

export const parameters: GpuSceneParameter[] = [
  {id: 'freeLogOdds', label: 'freeLogOdds', min: -0.5, max: -0.0625, step: 0.0625, default: -0.25},
  {id: 'occupiedLogOdds', label: 'occupiedLogOdds', min: 0.25, max: 1, step: 0.125, default: 1}
];

export const legend: RunLegendItem[] = [
  {label: 'Free', color: '#3fc3d3'},
  {label: 'Occupied', color: '#f5a328'},
  {label: 'Unobserved', color: 'transparent'}
];
