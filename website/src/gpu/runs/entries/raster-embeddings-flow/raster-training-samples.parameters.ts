// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'samplesPerClass', label: 'samplesPerClass', min: 1, max: 12, step: 1, default: 5},
  {id: 'seed', label: 'seed', min: 0, max: 31, step: 1, default: 17}
];
