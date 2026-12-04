// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';
import type {RunLegendItem} from '../../legend';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'minimumBuildingPlanarity',
    label: 'minimumBuildingPlanarity',
    min: 0.35,
    max: 0.95,
    step: 0.025,
    default: 0.5
  },
  {
    id: 'maximumVegetationPlanarity',
    label: 'maximumVegetationPlanarity',
    min: 0.1,
    max: 0.7,
    step: 0.025,
    default: 0.5
  }
];

export const legend: RunLegendItem[] = [
  {label: 'Ground', color: '#aa8264'},
  {label: 'Building', color: '#5499d6'},
  {label: 'Vegetation', color: '#4fa872'},
  {label: 'Unknown', color: '#e7a33d'}
];
