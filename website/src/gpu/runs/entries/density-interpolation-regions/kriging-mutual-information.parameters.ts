// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'covariance.range',
    label: 'covariance.range',
    min: 0.16,
    max: 0.64,
    step: 0.01,
    default: 0.34
  },
  {
    id: 'measurementErrorVariance',
    label: 'measurementErrorVariance',
    min: 0.05,
    max: 0.75,
    step: 0.05,
    default: 0.15
  },
  {id: 'maximumIterations', label: 'maximumIterations', min: 1, max: 5, step: 1, default: 3}
];
