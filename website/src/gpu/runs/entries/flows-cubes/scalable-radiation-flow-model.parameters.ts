// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'normalization',
    label: 'normalization',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['none', 'finite-size']
  },
  {id: 'outflows', label: 'Data: outflow multiplier', min: 0.5, max: 2, step: 0.25, default: 1}
];
