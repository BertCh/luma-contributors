// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'mask', label: 'mask', min: 1, max: 9, step: 1, default: 9, unit: 'enabled rows'},
  {id: 'values', label: 'values', min: 0.5, max: 1.5, step: 0.1, default: 1, unit: '×'}
];
