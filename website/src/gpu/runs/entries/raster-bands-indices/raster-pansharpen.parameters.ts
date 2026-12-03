// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'method',
    label: 'method',
    min: 0,
    max: 3,
    step: 1,
    default: 3,
    options: ['brovey', 'fast-ihs', 'gram-schmidt', 'hpf']
  },
  {id: 'boxFilterSize', label: 'boxFilterSize', min: 1, max: 17, step: 2, default: 9, unit: 'px'},
  {id: 'injectionGain', label: 'injectionGain', min: 0, max: 2, step: 0.1, default: 1}
];
