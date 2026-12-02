// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'grid.width', label: 'grid.width', min: 25, max: 67, step: 14, default: 39, unit: 'px'},
  {id: 'model.blockCount', label: 'model.blockCount', min: 1, max: 4, step: 1, default: 2}
];
