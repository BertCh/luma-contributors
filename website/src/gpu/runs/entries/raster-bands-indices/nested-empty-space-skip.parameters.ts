// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';
import type {RunLegendItem} from '../../legend';

export const parameters: GpuSceneParameter[] = [
  {id: 'maximumIterations', label: 'maximumIterations', min: 0, max: 8, step: 1, default: 6},
  {
    id: 'input.brickCells',
    label: 'input.brickCells',
    min: 0,
    max: 1,
    step: 1,
    default: 1,
    options: ['omitted', 'present']
  }
];

export const resultColors = [
  [0.26, 0.86, 0.66, 1],
  [0.42, 0.66, 1, 1],
  [1, 0.66, 0.28, 1],
  [0.96, 0.4, 0.63, 1]
] as const;

export const legend: RunLegendItem[] = [
  'First hit',
  'Certified miss',
  'Unknown',
  'Visit limit'
].map((label, index) => ({
  label,
  color: `rgb(${resultColors[index]
    .slice(0, 3)
    .map(value => Math.round(value * 255))
    .join(', ')})`
}));
