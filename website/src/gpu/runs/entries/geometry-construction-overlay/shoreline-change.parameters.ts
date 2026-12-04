// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'landwardDistance',
    label: 'landwardDistance',
    min: 0.08,
    max: 0.4,
    step: 0.01,
    default: 0.29
  },
  {id: 'seawardDistance', label: 'seawardDistance', min: 0.08, max: 0.4, step: 0.01, default: 0.29}
];
