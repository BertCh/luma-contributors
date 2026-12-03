// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  // Bracket this fixture's keypoint scores below ALIKED's no-detections fallback.
  {
    id: 'detectionThreshold',
    label: 'detectionThreshold',
    min: 0.49796,
    max: 0.49858,
    step: 0.00002,
    default: 0.498
  },
  {
    id: 'matchThreshold',
    label: 'matchThreshold',
    min: 0,
    max: 0.012,
    step: 0.0001,
    default: 0.0025
  }
];
