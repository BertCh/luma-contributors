// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'regionCount', label: 'regionCount', min: 2, max: 3, step: 1, default: 3},
  {id: 'minimumRegionSize', label: 'minimumRegionSize', min: 1, max: 3, step: 1, default: 2}
];
