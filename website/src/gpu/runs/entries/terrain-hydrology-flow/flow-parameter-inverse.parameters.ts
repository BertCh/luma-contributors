// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'initialParameter',
    label: 'initialParameter',
    min: 0.0625,
    max: 0.3125,
    step: 0.0625,
    default: 0.125
  },
  {
    id: 'maximumParameter',
    label: 'maximumParameter',
    min: 0.375,
    max: 0.875,
    step: 0.0625,
    default: 0.875
  }
];
