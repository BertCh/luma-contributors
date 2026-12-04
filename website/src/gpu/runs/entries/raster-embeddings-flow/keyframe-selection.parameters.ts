// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'minimumOverlap', label: 'minimumOverlap', min: 0, max: 1, step: 0.05, default: 0.55},
  {
    id: 'minimumParallax',
    label: 'minimumParallax',
    min: 0,
    max: 0.4,
    step: 0.01,
    default: 0.1,
    unit: 'rad'
  },
  {
    id: 'minimumTrackSurvival',
    label: 'minimumTrackSurvival',
    min: 0,
    max: 1,
    step: 0.05,
    default: 0.75
  }
];
