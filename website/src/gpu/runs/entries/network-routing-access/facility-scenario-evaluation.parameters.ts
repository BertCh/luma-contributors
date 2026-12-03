// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'alpha', label: 'alpha', min: 0, max: 0.75, step: 0.025, default: 0.625},
  {id: 'demand', label: 'Data: scenario 1 demand at site 0', min: 0, max: 16, step: 1, default: 0}
];
