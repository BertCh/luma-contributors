// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'radius', label: 'radius', min: 0, max: 8, step: 1, default: 3, unit: 'cells'},
  {id: 'grid.width', label: 'grid.width', min: 31, max: 79, step: 8, default: 55, unit: 'cells'}
];
