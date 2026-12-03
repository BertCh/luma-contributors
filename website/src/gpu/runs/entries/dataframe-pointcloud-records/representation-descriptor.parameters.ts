// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'descriptor.fields.positions.byteStride',
    label: 'descriptor.fields.positions.byteStride',
    min: 12,
    max: 16,
    step: 4,
    default: 12,
    unit: ' B'
  },
  {
    id: 'views.positions.rowByteLength',
    label: 'views.positions.rowByteLength',
    min: 4,
    max: 12,
    step: 4,
    default: 12,
    unit: ' B'
  }
];
