// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'detectionThreshold',
    label: 'detectionThreshold',
    min: 0.034,
    max: 0.048,
    step: 0.002,
    default: 0.038
  },
  {
    id: 'cosineThreshold',
    label: 'cosineThreshold',
    min: 0.978,
    max: 0.998,
    step: 0.002,
    default: 0.986
  }
];
