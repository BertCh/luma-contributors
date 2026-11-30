// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const MINIMUM_OPACITY_STOPS = [1 / 255, 0.95, 0.98, 0.99, 0.995, 0.998] as const;

// Both thresholds are per-frame settings of GPUSplatOrthomosaic.
export const parameters: GpuSceneParameter[] = [
  {
    id: 'minimumAlpha',
    label: 'minimumAlpha',
    min: 1 / 255,
    max: 0.8,
    step: 0.005,
    default: 1 / 255
  },
  {
    id: 'minimumOpacity',
    label: 'minimumOpacity',
    min: 0,
    max: MINIMUM_OPACITY_STOPS.length - 1,
    step: 1,
    default: 0,
    options: ['1/255', ...MINIMUM_OPACITY_STOPS.slice(1).map(String)]
  }
];
