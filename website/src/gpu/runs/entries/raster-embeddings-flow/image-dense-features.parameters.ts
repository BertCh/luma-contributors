// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'model.patchSize',
    label: 'model.patchSize',
    min: 2,
    max: 4,
    step: 2,
    default: 4,
    unit: 'px'
  },
  {id: 'model.blockCount', label: 'model.blockCount', min: 1, max: 3, step: 1, default: 2}
];
