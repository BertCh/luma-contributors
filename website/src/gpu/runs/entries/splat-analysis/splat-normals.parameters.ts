// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

// Both routes apply minimumOpacity to the samples they accept from the frame. The depth route
// applies it when producing the input depth raster.
export const parameters: GpuSceneParameter[] = [
  {
    id: 'method',
    label: 'method',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['covariance', 'depth']
  },
  {
    id: 'minimumOpacity',
    label: 'minimumOpacity',
    min: 1 / 255,
    max: 1 / 255 + 0.98,
    step: 0.005,
    default: 1 / 255
  }
];
