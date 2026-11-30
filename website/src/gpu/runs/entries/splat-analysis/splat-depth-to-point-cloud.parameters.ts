// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'stride', label: 'stride', min: 1, max: 4, step: 1, default: 1, unit: 'px'},
  {
    id: 'firstSurfaceOpacity',
    label: 'Data: firstSurfaceOpacity',
    min: 0.1,
    max: 0.95,
    step: 0.05,
    default: 0.5
  }
];
