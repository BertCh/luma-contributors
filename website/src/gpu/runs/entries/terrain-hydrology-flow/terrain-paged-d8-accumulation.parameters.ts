// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'tileSize', label: 'tileSize', min: 2, max: 5, step: 1, default: 4, unit: 'cells'}
];
