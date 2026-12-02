// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'stepCount', label: 'stepCount', min: 0, max: 24, step: 1, default: 16},
  {id: 'updateProbability', label: 'updateProbability', min: 0, max: 1, step: 0.05, default: 0.7}
];
