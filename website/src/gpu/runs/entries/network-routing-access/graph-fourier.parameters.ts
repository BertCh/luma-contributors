// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'signal', label: 'Data: signal value', min: -6, max: 6, step: 0.25, default: 3},
  {
    id: 'basis.vectors',
    label: 'Data: basis rotation',
    min: 0,
    max: 90,
    step: 1,
    default: 0,
    unit: '°'
  }
];
