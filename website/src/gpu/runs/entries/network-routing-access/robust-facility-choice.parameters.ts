// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'alpha', label: 'alpha', min: 0, max: 0.875, step: 0.025, default: 0.625},
  {id: 'costs', label: 'Data: disruption cost', min: 6, max: 26, step: 1, default: 18}
];
