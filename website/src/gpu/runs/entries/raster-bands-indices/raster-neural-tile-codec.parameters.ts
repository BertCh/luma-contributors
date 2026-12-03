// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'tileSize', label: 'tileSize', min: 8, max: 16, step: 4, default: 12, unit: 'cells'},
  {id: 'maximumIterations', label: 'maximumIterations', min: 2, max: 8, step: 2, default: 6}
];
