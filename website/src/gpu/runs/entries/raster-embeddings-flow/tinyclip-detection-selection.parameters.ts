// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'minimumSimilarity', label: 'minimumSimilarity', min: -1, max: 1, step: 0.05, default: 0.15},
  {id: 'count', label: 'count', min: 0, max: 6, step: 1, default: 4}
];
