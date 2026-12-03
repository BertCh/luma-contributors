// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'cameraParameters',
    label: 'cameraParameters',
    min: -6,
    max: 6,
    step: 1,
    default: 2,
    unit: 'm'
  },
  {id: 'pixelWeights', label: 'pixelWeights', min: 0.25, max: 4, step: 0.25, default: 1.5}
];
