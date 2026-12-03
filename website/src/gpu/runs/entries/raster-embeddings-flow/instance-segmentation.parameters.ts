// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'maskLogitThreshold',
    label: 'maskLogitThreshold',
    min: 0,
    max: 1,
    step: 1,
    default: 0
  },
  {
    id: 'intersectionOverUnionThreshold',
    label: 'intersectionOverUnionThreshold',
    min: 0.5,
    max: 1,
    step: 0.5,
    default: 0.5
  }
];
