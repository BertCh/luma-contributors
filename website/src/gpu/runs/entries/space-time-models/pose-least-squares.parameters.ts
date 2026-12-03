// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';
import type {RunLegendItem} from '../../legend';

export const parameters: GpuSceneParameter[] = [
  {id: 'damping', label: 'damping', min: 0, max: 0.5, step: 0.005, default: 0.01},
  {id: 'huberScale', label: 'huberScale', min: 0.01, max: 0.35, step: 0.01, default: 0.06}
];

export const legend: readonly RunLegendItem[] = [
  {label: 'Initial projections', color: '#8594a8'},
  {label: 'Observations', color: '#d48a24'},
  {label: 'Retained projections', color: '#2e9ece'}
];
