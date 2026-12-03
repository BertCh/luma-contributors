// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'delta', label: 'delta', min: 0.25, max: 2, step: 0.25, default: 2, unit: 'cost'},
  {id: 'maximumIterations', label: 'maximumIterations', min: 1, max: 16, step: 1, default: 16}
];
