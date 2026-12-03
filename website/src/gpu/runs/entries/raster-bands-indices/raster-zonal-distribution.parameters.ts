// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'histogramEdges', label: 'histogramEdges', min: 0.5, max: 2.5, step: 0.5, default: 1.5},
  {
    id: 'parameters',
    label: 'parameters',
    min: 0,
    max: 3,
    step: 1,
    default: 3,
    options: ['Zone 0', 'Zone 1', 'Zone 2', 'None']
  }
];
