// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';
import type {RunLegendItem} from '../../legend';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'maximumUnshiftedDistance',
    label: 'maximumUnshiftedDistance',
    min: 0,
    max: 2,
    step: 0.05,
    default: 0.5,
    unit: 'm'
  },
  {
    id: 'maximumUnreshapedDistance',
    label: 'maximumUnreshapedDistance',
    min: 0,
    max: 2,
    step: 0.05,
    default: 0.5,
    unit: 'm'
  }
];

export const legend = [
  {label: 'Unchanged', color: '#8490a3'},
  {label: 'Missing', color: '#d45175'},
  {label: 'Extra', color: '#259b80'},
  {label: 'Shifted', color: '#357dcc'},
  {label: 'Reshaped', color: '#bd6927'},
  {label: 'Shifted and reshaped', color: '#9863c6'}
] satisfies RunLegendItem[];
