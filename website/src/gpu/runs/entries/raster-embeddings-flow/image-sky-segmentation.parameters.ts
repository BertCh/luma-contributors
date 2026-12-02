// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'radius', label: 'radius', min: 0, max: 8, step: 1, default: 3, unit: 'px'},
  {id: 'epsilon', label: 'epsilon', min: 0.002, max: 0.15, step: 0.002, default: 0.002}
];
