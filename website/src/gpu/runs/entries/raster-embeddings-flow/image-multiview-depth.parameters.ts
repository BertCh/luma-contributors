// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'grid.width', label: 'grid.width', min: 14, max: 42, step: 14, default: 28, unit: 'px'},
  {id: 'viewCount', label: 'viewCount', min: 1, max: 3, step: 1, default: 3}
];
