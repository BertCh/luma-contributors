// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'cameraPosition[0]',
    label: 'cameraPosition[0]',
    min: -1100,
    max: 1100,
    step: 25,
    default: -350,
    unit: 'm'
  },
  {
    id: 'cameraPosition[1]',
    label: 'cameraPosition[1]',
    min: -1100,
    max: 1100,
    step: 25,
    default: -450,
    unit: 'm'
  }
];
