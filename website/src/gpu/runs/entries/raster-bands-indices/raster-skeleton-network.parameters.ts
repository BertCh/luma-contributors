// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'minimumSpurLength',
    label: 'minimumSpurLength',
    min: 0,
    max: 8,
    step: 0.5,
    default: 5.5,
    unit: 'cell widths'
  },
  {id: 'maximumIterations', label: 'maximumIterations', min: 0, max: 2, step: 1, default: 1}
];
