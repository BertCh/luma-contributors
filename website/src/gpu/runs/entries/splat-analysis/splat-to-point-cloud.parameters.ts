// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const OPACITY_THRESHOLDS = [0, 0.25, 0.3, 0.35, 0.4] as const;

export const parameters: GpuSceneParameter[] = [
  {id: 'samplesPerSplat', label: 'samplesPerSplat', min: 1, max: 3, step: 1, default: 2},
  {id: 'maximumSigma', label: 'maximumSigma', min: 0, max: 4, step: 0.5, default: 3, unit: 'σ'},
  {
    id: 'minimumOpacity',
    label: 'minimumOpacity',
    min: 0,
    max: OPACITY_THRESHOLDS.length - 1,
    step: 1,
    default: 0,
    options: OPACITY_THRESHOLDS.map(String)
  },
  {id: 'seed', label: 'seed', min: 0, max: 16, step: 1, default: 0}
];
