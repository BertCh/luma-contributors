// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {RunLegendItem} from '../../legend';
import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'freeSpeed',
    label: 'freeSpeed',
    min: 0.01,
    max: 0.03,
    step: 0.0025,
    default: 0.0275,
    unit: 'units/s'
  },
  {
    id: 'jamDensity',
    label: 'jamDensity',
    min: 256,
    max: 2048,
    step: 256,
    default: 1024,
    unit: 'agents/unit²'
  }
];

export const AGENT_COLORS = [
  [196 / 255, 107 / 255, 35 / 255],
  [26 / 255, 142 / 255, 141 / 255]
] as const;

export const legend: RunLegendItem[] = [
  {label: 'Still en route', color: '#c46b23'},
  {label: 'Arrived', color: '#1a8e8d'}
];
