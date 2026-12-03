// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'tileSize', label: 'tileSize', min: 1, max: 3, step: 1, default: 2, unit: 'cells'},
  {id: 'maximumIterations', label: 'maximumIterations', min: 1, max: 5, step: 1, default: 3}
];
