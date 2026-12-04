// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'maximumLevels', label: 'maximumLevels', min: 0, max: 2, step: 1, default: 1},
  {
    id: 'maximumCoreWidth',
    label: 'maximumCoreWidth',
    min: 2,
    max: 4,
    step: 1,
    default: 3,
    unit: 'px'
  }
];
