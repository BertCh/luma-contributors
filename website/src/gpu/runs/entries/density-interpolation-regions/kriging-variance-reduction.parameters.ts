// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'covariance.range',
    label: 'covariance.range',
    min: 0.18,
    max: 0.6,
    step: 0.01,
    default: 0.32
  },
  {
    id: 'measurementErrorVariance',
    label: 'measurementErrorVariance',
    min: 0,
    max: 0.7,
    step: 0.05,
    default: 0.1
  },
  {id: 'maximumIterations', label: 'maximumIterations', min: 1, max: 5, step: 1, default: 3}
];
