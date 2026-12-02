// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'radius', label: 'radius', min: 0.05, max: 0.15, step: 0.01, default: 0.08},
  {id: 'seed', label: 'seed', min: 1, max: 100, step: 1, default: 79}
];
