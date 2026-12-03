// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'minimumSpurLength',
    label: 'minimumSpurLength',
    min: 0,
    max: 5,
    step: 1,
    default: 3,
    unit: 'cell widths'
  },
  {id: 'maximumIterations', label: 'maximumIterations', min: 0, max: 4, step: 1, default: 2}
];
