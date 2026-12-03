// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'probabilityThreshold',
    label: 'probabilityThreshold',
    min: 0.4375,
    max: 0.75,
    step: 0.0625,
    default: 0.5
  },
  {
    id: 'persistenceThreshold',
    label: 'persistenceThreshold',
    min: 0,
    max: 0.5,
    step: 0.0625,
    default: 0.375
  }
];
