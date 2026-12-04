// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'intersectionOverUnionThreshold',
    label: 'intersectionOverUnionThreshold',
    min: 0,
    max: 1,
    step: 0.01,
    default: 0.5
  },
  {id: 'predictionCount', label: 'predictionCount', min: 0, max: 6, step: 1, default: 6}
];
