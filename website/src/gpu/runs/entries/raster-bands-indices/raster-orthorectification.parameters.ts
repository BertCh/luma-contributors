// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'method',
    label: 'method',
    min: 0,
    max: 2,
    step: 1,
    default: 1,
    options: ['nearest', 'bilinear', 'cubic']
  },
  {
    id: 'elevationVerticalDatum',
    label: 'elevationVerticalDatum',
    min: 0,
    max: 1,
    step: 1,
    default: 1,
    options: ['ellipsoidal', 'orthometric (+12 m)']
  }
];
