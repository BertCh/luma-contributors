// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'levelOfDetection',
    label: 'levelOfDetection',
    min: 0,
    max: 3,
    step: 0.1,
    default: 0.6,
    unit: 'm'
  },
  {
    id: 'coverage',
    label: 'Data: footprint width',
    min: 5.5,
    max: 23.5,
    step: 1,
    default: 17.5,
    unit: 'm'
  }
];
