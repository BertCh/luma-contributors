// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'timeStepSeconds',
    label: 'timeStepSeconds',
    min: 0.5,
    max: 2.5,
    step: 0.25,
    default: 1.5,
    unit: 's'
  },
  {
    id: 'durationDepthThreshold',
    label: 'durationDepthThreshold',
    min: 0.1,
    max: 1.3,
    step: 0.05,
    default: 0.5,
    unit: 'm'
  }
];
