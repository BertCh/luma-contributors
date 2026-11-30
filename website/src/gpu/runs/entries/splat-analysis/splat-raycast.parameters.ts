// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'firstSurfaceOpacity',
    label: 'firstSurfaceOpacity',
    min: 0.1,
    max: 1,
    step: 0.05,
    default: 0.5
  },
  {id: 'tMax', label: 'tMax', min: 180, max: 760, step: 20, default: 580, unit: 'm'}
];
