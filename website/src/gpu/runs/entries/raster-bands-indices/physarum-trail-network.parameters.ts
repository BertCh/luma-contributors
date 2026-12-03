// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'threshold', label: 'threshold', min: 0.2, max: 0.88, step: 0.02, default: 0.36},
  {
    id: 'minimumSpurLength',
    label: 'minimumSpurLength',
    min: 0,
    max: 7,
    step: 0.5,
    default: 0,
    unit: 'cell widths'
  }
];
