// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

// Both GPU products are requested together. Only the thresholds change the operation settings.
export const parameters: GpuSceneParameter[] = [
  {
    id: 'output',
    label: 'output',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['values', 'dominantSemanticIds']
  },
  {
    id: 'minimumAlpha',
    label: 'minimumAlpha',
    min: 1 / 255,
    max: 1 / 255 + 0.6,
    step: 0.005,
    default: 1 / 255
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
