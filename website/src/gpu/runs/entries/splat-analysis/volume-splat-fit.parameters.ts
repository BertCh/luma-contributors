// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'initialSigma',
    label: 'initialSigma',
    min: 0.75,
    max: 3.25,
    step: 0.25,
    default: 1.75,
    unit: 'voxels'
  },
  {id: 'learningRate', label: 'learningRate', min: 0.01, max: 0.15, step: 0.005, default: 0.055}
];
