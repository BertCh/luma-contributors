// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'grid.width', label: 'grid.width', min: 47, max: 79, step: 8, default: 63, unit: 'cells'},
  {id: 'noDataValue', label: 'noDataValue', min: 2, max: 6, step: 2, default: 4}
];
