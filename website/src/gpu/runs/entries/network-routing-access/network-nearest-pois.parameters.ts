// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'neighborCount', label: 'neighborCount', min: 1, max: 4, step: 1, default: 3},
  {id: 'activeIterations', label: 'activeIterations', min: 0, max: 5, step: 1, default: 5}
];
