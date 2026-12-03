// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'profile',
    label: 'profile',
    min: 0,
    max: 3,
    step: 1,
    default: 0,
    options: ['pedestrian', 'wheelchair', 'vehicle', 'robot']
  },
  {id: 'classMultipliers', label: 'classMultipliers', min: 1, max: 3, step: 0.25, default: 2}
];
