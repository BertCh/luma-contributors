// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'sigmaLevel', label: 'sigmaLevel', min: 1, max: 4, step: 0.25, default: 3},
  {
    id: 'maximumCollisionCount',
    label: 'maximumCollisionCount',
    min: 1,
    max: 3,
    step: 1,
    default: 3
  }
];
