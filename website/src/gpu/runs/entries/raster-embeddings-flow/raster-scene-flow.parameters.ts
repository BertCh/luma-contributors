// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';
import type {RunLegendItem} from '../../legend';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'maximumDepthDifference',
    label: 'maximumDepthDifference',
    min: 0,
    max: 2,
    step: 0.25,
    default: 1,
    unit: 'm'
  },
  {
    id: 'secondCamera.far',
    label: 'secondCamera.far',
    min: 4,
    max: 9,
    step: 0.25,
    default: 8.5,
    unit: 'm'
  }
];

export const legend: RunLegendItem[] = [
  {label: 'Stationary', color: '#3c5165'},
  {label: 'Moving', color: '#d98c33'},
  {label: 'Unknown', color: '#8c54aa'}
];
