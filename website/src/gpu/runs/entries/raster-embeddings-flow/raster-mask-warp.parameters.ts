// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';
import type {RunLegendItem} from '../../legend';

export const parameters: GpuSceneParameter[] = [
  {id: 'flow.u', label: 'flow.u', min: -14, max: 4, step: 1, default: -5, unit: 'px'},
  {id: 'flow.v', label: 'flow.v', min: -10, max: 4, step: 1, default: -3, unit: 'px'}
];

export const legend: RunLegendItem[] = [
  {label: 'Covered background', color: '#263646'},
  {label: 'Instance 1', color: '#47bca4'},
  {label: 'Instance 2', color: '#f2bf56'},
  {label: 'Uncovered', color: '#68788b'},
  {label: 'Occluded', color: '#b975a2'}
];
