// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'grid.width', label: 'grid.width', min: 8, max: 64, step: 8, default: 32},
  {id: 'grid.height', label: 'grid.height', min: 8, max: 48, step: 8, default: 24}
];
