// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'inlierRadius',
    label: 'inlierRadius',
    min: 0.15,
    max: 1.15,
    step: 0.01,
    default: 0.28,
    unit: 'm'
  },
  {
    id: 'second.focalLengthX',
    label: 'second.focalLengthX',
    min: 34,
    max: 54,
    step: 0.25,
    default: 44,
    unit: 'px'
  }
];
