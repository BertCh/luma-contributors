// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'radius', label: 'radius', min: 0, max: 8, step: 1, default: 4, unit: 'px'},
  {
    id: 'secondaryImaginary.offset',
    label: 'secondaryImaginary.offset',
    min: -2,
    max: 2,
    step: 0.1,
    default: 0
  }
];
