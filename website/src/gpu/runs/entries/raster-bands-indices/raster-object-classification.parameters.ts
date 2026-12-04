// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'bandMeanThreshold', label: 'Band mean split', min: 3, max: 12, step: 1, default: 10},
  {
    id: 'faceCountThreshold',
    label: 'Exposed face split',
    min: 6,
    max: 18,
    step: 1,
    default: 10,
    unit: 'faces'
  }
];
