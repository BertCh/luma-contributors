// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'probabilityThreshold',
    label: 'probabilityThreshold',
    min: 0.375,
    max: 0.85,
    step: 0.025,
    default: 0.5
  },
  {
    id: 'persistenceThreshold',
    label: 'persistenceThreshold',
    min: 0,
    max: 0.65,
    step: 0.025,
    default: 0.425
  }
];
