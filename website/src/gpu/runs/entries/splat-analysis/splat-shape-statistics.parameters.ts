// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const OPACITY_THRESHOLDS = [1 / 255, 0.28, 0.33, 0.39] as const;

export const parameters: GpuSceneParameter[] = [
  {
    id: 'output',
    label: 'output',
    min: 0,
    max: 2,
    step: 1,
    default: 1,
    options: ['linearity', 'planarity', 'sphericity']
  },
  {
    id: 'nearTransparentThreshold',
    label: 'nearTransparentThreshold',
    min: 0,
    max: OPACITY_THRESHOLDS.length - 1,
    step: 1,
    default: 0,
    options: ['1/255', '0.28', '0.33', '0.39']
  }
];
