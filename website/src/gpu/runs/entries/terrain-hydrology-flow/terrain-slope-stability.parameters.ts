// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'waterTableFraction',
    label: 'waterTableFraction',
    min: 0,
    max: 1,
    step: 0.05,
    default: 0.5
  },
  {id: 'soilDepth', label: 'soilDepth', min: 0.5, max: 4, step: 0.25, default: 2, unit: 'm'}
];
