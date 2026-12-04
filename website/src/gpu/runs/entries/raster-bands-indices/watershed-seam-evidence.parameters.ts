// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'globalMarkerIds[0]',
    label: 'globalMarkerIds[0] · upper right',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['202', '101']
  },
  {
    id: 'globalMarkerIds[1]',
    label: 'globalMarkerIds[1] · lower right',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['0', 'unknown']
  }
];
