// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'vertexTolerance',
    label: 'vertexTolerance',
    min: 0,
    max: 2,
    step: 1,
    default: 0,
    options: ['1/16', '1/2', '2']
  },
  {
    id: 'featureIdIsStable',
    label: 'featureIdIsStable',
    min: 0,
    max: 1,
    step: 1,
    default: 1,
    options: ['false', 'true']
  }
];
