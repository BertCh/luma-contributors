// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'output.sourceFeatureRows.length',
    label: 'output.sourceFeatureRows.length',
    min: 1,
    max: 3,
    step: 1,
    default: 3
  },
  {
    id: 'output.geometry.positions.length',
    label: 'output.geometry.positions.length',
    min: 4,
    max: 12,
    step: 4,
    default: 12
  }
];
