// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const patchSizes = [3, 4, 6, 8] as const;

export const parameters: GpuSceneParameter[] = [
  {
    id: 'patchSize',
    label: 'patchSize',
    min: 0,
    max: patchSizes.length - 1,
    step: 1,
    default: 1,
    options: patchSizes.map(size => `${size} px`)
  },
  {id: 'timeCount', label: 'timeCount', min: 1, max: 3, step: 1, default: 2}
];
