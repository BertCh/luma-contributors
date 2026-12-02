// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'tokenBudget', label: 'tokenBudget', min: 2, max: 11, step: 3, default: 2},
  {id: 'maximumIterations', label: 'maximumIterations', min: 0, max: 28, step: 4, default: 28}
];
