// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'segmentLengths', label: 'Data: segmentLengths', min: 1, max: 1.8, step: 0.1, default: 1},
  {
    id: 'segmentEndpointDistances',
    label: 'Data: segmentEndpointDistances',
    min: 0.7,
    max: 1,
    step: 0.05,
    default: 1
  }
];
