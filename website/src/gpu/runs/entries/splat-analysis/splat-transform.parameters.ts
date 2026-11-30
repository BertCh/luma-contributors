// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

// Per-frame similarity fields. The rotation is about up; translation is east only.
export const parameters: GpuSceneParameter[] = [
  {id: 'rotation', label: 'rotation', min: 0, max: 360, step: 1, default: 25, unit: '° about up'},
  {id: 'scale', label: 'scale', min: 0.45, max: 1, step: 0.01, default: 0.6, unit: '×'},
  {
    id: 'translation',
    label: 'translation',
    min: -180,
    max: 180,
    step: 5,
    default: 85,
    unit: 'm east'
  }
];
