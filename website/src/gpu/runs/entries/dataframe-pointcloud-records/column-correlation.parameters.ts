// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'columnCount', label: 'columnCount', min: 2, max: 4, step: 1, default: 4},
  {id: 'mask', label: 'mask', min: 0, max: 1, step: 1, default: 1, options: ['off', 'on']}
];
