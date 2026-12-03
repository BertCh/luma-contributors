// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'maximumSiteCount', label: 'maximumSiteCount', min: 2, max: 5, step: 1, default: 3},
  {id: 'costBudget', label: 'costBudget', min: 0, max: 12, step: 1, default: 7}
];
