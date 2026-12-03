// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'permutationCount', label: 'permutationCount', min: 15, max: 127, step: 16, default: 31},
  {id: 'seed', label: 'seed', min: 820, max: 840, step: 1, default: 831}
];
