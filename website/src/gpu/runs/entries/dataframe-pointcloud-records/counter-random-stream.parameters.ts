// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'seed', label: 'seed', min: 0, max: 63, step: 1, default: 42},
  {id: 'scenario', label: 'scenario', min: 0, max: 15, step: 1, default: 5}
];
