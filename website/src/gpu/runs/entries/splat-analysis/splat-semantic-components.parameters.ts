// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'minimumSimilarity', label: 'minimumSimilarity', min: -1, max: 1, step: 0.05, default: 0.5},
  {id: 'maximumIterations', label: 'maximumIterations', min: 0, max: 8, step: 1, default: 8}
];
