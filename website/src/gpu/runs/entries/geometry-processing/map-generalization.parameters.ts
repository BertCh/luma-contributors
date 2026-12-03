// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'mode',
    label: 'mode',
    options: ['Typification', 'Aggregation', 'Collapse'],
    min: 0,
    max: 2,
    step: 1,
    default: 2
  },
  {id: 'targetScale', label: 'targetScale', min: 100, max: 500, step: 10, default: 300}
];
