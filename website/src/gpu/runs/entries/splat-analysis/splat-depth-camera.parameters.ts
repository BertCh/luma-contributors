// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'maximumRange',
    label: 'maximumRange',
    min: 3.5,
    max: 11.5,
    step: 0.1,
    default: 9,
    unit: 'm'
  },
  {
    id: 'rangeSigmaIntercept',
    label: 'rangeSigmaIntercept',
    min: 0,
    max: 1.25,
    step: 0.05,
    default: 0.35,
    unit: 'm'
  }
];
