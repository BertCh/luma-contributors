// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'minimumGlobalConfidence',
    label: 'minimumGlobalConfidence',
    min: 0.12,
    max: 1,
    step: 0.01,
    default: 0.12
  },
  {
    id: 'minimumTileConfidence',
    label: 'minimumTileConfidence',
    min: 0.2,
    max: 1,
    step: 0.01,
    default: 0.2
  }
];
