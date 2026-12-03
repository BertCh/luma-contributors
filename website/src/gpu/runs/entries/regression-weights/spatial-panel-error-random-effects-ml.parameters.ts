// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'maximumScaledLambda',
    label: 'maximumScaledLambda',
    min: 0,
    max: 0.8,
    step: 0.05,
    default: 0.4
  },
  {id: 'maximumVarianceRatio', label: 'maximumVarianceRatio', min: 0, max: 2, step: 0.1, default: 1}
];
