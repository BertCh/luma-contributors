// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'timeStep', label: 'timeStep', min: 300, max: 2400, step: 60, default: 1200, unit: 's'},
  {
    id: 'wettingFrontSuctionHead',
    label: 'wettingFrontSuctionHead',
    min: 0.02,
    max: 0.26,
    step: 0.01,
    default: 0.12,
    unit: 'm'
  }
];
