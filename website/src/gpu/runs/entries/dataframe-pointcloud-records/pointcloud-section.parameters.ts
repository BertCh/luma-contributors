// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'halfWidth', label: 'halfWidth', min: 0.2, max: 1.8, step: 0.05, default: 1, unit: 'm'},
  {id: 'mask', label: 'mask', min: 0, max: 1, step: 1, default: 0, options: ['off', 'on']}
];
