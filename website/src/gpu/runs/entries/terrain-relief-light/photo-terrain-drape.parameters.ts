// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'depthBias', label: 'depthBias', min: 0, max: 2.4, step: 0.05, default: 0.6, unit: 'm'},
  {
    id: 'minimumVisibility',
    label: 'minimumVisibility',
    min: 0.15,
    max: 0.95,
    step: 0.05,
    default: 0.5
  },
  {
    id: 'gainRegularization',
    label: 'gainRegularization',
    min: 0,
    max: 1,
    step: 0.05,
    default: 0.1
  }
];
